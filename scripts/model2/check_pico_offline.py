#!/usr/bin/env python3
"""Learned Model2 outputs → coordinator → native simulated Pico, never serial.

Recorded frames cannot react to these actions. All transport, effect calibration
and board clocks are synthetic; actual inference CPU duration is reported and
also charged to the logical admission deadline. This is not a landing evaluation.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import time

import cv2
import torch

from trueskate_ai.control.pico_transport import HostSession
from trueskate_ai.model2.execution_trace import Calibration, Observation
from trueskate_ai.model2.pico_adapter import SessionTiming
from trueskate_ai.model2.pico_coordinator import PicoCoordinator
from trueskate_ai.model2.pico_planner import ReceiptPlanner
from trueskate_ai.model2.plan_policy import load


class NativeRun:
    def __init__(self, binary, *, delay_us, uncertainty_us, chunk, max_chunks):
        self.process = subprocess.Popen([str(binary)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE,text=True,bufsize=1)
        self.host = HostSession(nonce=99)
        self.coordinator = None
        self.now = 1_000_000
        self.inputs = None
        self.updates, self.received = [], []
        self.operate('service', self.now)
        self.send(self.host.hello(),1_000_100)
        cal=Calibration('SYNTHETIC-offline-native','explicit-fixture-1',delay_us,0,
                        uncertainty_us,0,10_000_000_000)
        self.timing=SessionTiming(self.host.session,1_000_000_000,cal,(0,0))
        self.send(self.host.arm(origin_board_us=self.timing.origin_board_us,
                                now_host_us=1_000_500),1_000_600)
        self.operate('service',1_000_800)
        self.coordinator=PicoCoordinator(self.host,self.timing,history_frames=chunk,
            max_callback_age_us=10_000,ingress_guard_us=500,reply_timeout_us=20_000,
            max_decisions=max_chunks)

    def operate(self, operation, at, data=''):
        if at < self.now:
            raise ValueError('logical clock regressed; previous inference exceeded next decision')
        self.now=at
        self.process.stdin.write(f'{operation} {at} {data}\n');self.process.stdin.flush()
        outgoing=[]
        for _ in range(1000):
            row=self.process.stdout.readline().strip()
            if row.startswith('state '):break
            if not row.startswith('wire '):raise RuntimeError('native receiver exited unexpectedly')
            raw=bytes.fromhex(row.split()[1])[:-1]
            self.received.append(dict(at_us=at,packet=raw.hex()))
            if self.coordinator is None:
                response=self.host.receive(raw,received_at_host_us=at)
                if response:outgoing.append(response)
            else:
                update=self.coordinator.receive(raw,now_ns=at*1000)
                self.record(update)
                if update.wire:outgoing.append(update.wire)
        else:raise RuntimeError('native output exceeded bounded operation')
        for wire in outgoing:self.send(wire,self.now+100)

    def record(self, update):
        if update.inputs:self.inputs=update.inputs
        if update.wire or update.reason or update.admitted or update.inputs:
            self.updates.append(dict(at_us=self.now,admitted=update.admitted,reason=update.reason,
                wire=update.wire.hex() if update.wire else None,inputs_ready=bool(update.inputs)))

    def send(self, wire, at):self.operate('feed',at,wire.hex())

    def apply(self, update):
        self.record(update)
        if update.wire:self.send(update.wire,self.now)

    def advance(self, at):
        if at < self.now:raise ValueError('inference ran beyond next observation')
        for tick in range((self.now//2000+1)*2000,at+1,2000):
            self.operate('service',tick)
            if self.coordinator:self.apply(self.coordinator.poll(now_ns=self.now*1000))
        # Preserve non-grid logical wall time too.
        if self.now < at:self.operate('service',at)

    def warmup(self):
        for at in (1_001_000,1_050_000,1_100_000,1_150_000,1_200_000,1_250_000):
            self.advance(at)
            tick=((at-self.timing.origin_board_us+20_000)*60+999_999)//1_000_000
            self.apply(self.coordinator.warmup(start_tick=tick,now_ns=at*1000))
            if self.coordinator.phase!='idle':raise RuntimeError('neutral warmup not admitted')

    def close(self):
        self.process.stdin.close()
        if self.process.wait(timeout=5):raise RuntimeError(self.process.stderr.read())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--input-provenance',required=True,choices=['historical-live-smoke'])
    p.add_argument('--runtime',type=Path,required=True,help='compiled tests/fixtures/pico_policy_loop.cpp')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--decisions',type=int,default=6,choices=range(1,61))
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--effect-delay-us',type=int,required=True)
    p.add_argument('--effect-uncertainty-us',type=int,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    model,meta=load(args.checkpoint,map_location='cpu')
    if meta.get('lag')!=10 or model.cfg.chunk!=3:
        raise ValueError('this smoke requires the current lag10/chunk3 planning checkpoint')
    limit=int(meta['max_chunks'])
    capture=cv2.VideoCapture(str(args.video));frames=[]
    for _ in range(18+(args.decisions-1)*3+1):
        ok,bgr=capture.read()
        if not ok:raise ValueError('recorded video too short')
        frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    capture.release()
    # Prime CPU kernels once before creating the test session, with dummy inputs.
    # This is explicitly excluded from charged per-decision time, as in startup.
    with torch.inference_mode():
        h,w=model.cfg.image_hw
        token=model.condition(model.tokens(torch.zeros(1,1,3,3,h,w),torch.zeros(1,1,3,7)))[0,0]
        context=model.readout_step(token,[])
        model.generate(context,torch.zeros(7),torch.zeros(10,7),max_steps=12,
                       sample=torch.Generator().manual_seed(args.seed))
    native=NativeRun(args.runtime,delay_us=args.effect_delay_us,
                     uncertainty_us=args.effect_uncertainty_us,chunk=3,max_chunks=limit)
    result=dict(synthetic_transport_and_clock=True,closed_loop=False,phone_actions=False,
        provenance=args.input_provenance,review_video_geometry=list(frames[0].shape),
        checkpoint=args.checkpoint.name,checkpoint_epoch=meta.get('epoch'),
        continuity='existing shifted-noise default; one startup kernel priming pass',
        effect_delay_us=args.effect_delay_us,effect_uncertainty_us=args.effect_uncertainty_us,
        decisions=[],status='failed')
    try:
        native.warmup()
        planner=ReceiptPlanner(model,native.coordinator,max_chunks=limit,seed=args.seed)
        for index in range(18,18+args.decisions*3,3):
            observations=[]
            for i in range(index-2,index+1):
                tick=native.timing.policy_epoch_ns+i*1_000_000_000//60
                observations.append(Observation('recorded-review-synthetic-clock',i,tick-1_000_000,
                    i,tick,tick+1_000_000,source_pts_ns=i*1_000_000_000//60,
                    source_clock='synthetic-nominal60Hz'))
            at=(observations[-1].consumed_at_ns+999)//1000
            native.advance(at);native.inputs=None
            native.apply(native.coordinator.begin(observations,now_ns=at*1000))
            if native.inputs is None:raise RuntimeError(native.coordinator.reason or 'no reserved model input')
            inputs=native.inputs
            began=time.perf_counter_ns()
            prediction=planner.predict(inputs,frames[index-2:index+1])
            elapsed_us=(time.perf_counter_ns()-began+999)//1000
            native.advance(inputs.started_ns//1000+elapsed_us)
            native.apply(native.coordinator.finish(inputs,prediction.states,now_ns=native.now*1000))
            result['decisions'].append(dict(index=index,inference_us=elapsed_us,
                own_states=inputs.own_states,committed_prefix=inputs.committed_prefix,
                prediction=asdict(prediction),phase=native.coordinator.phase,
                reason=native.coordinator.reason))
            if native.coordinator.phase!='idle':break
        result['status']='passed' if len(result['decisions'])==args.decisions and native.coordinator.phase=='idle' else 'stopped'
    except Exception as exc:
        result['error']=type(exc).__name__+': '+str(exc)
    finally:
        native.apply(native.coordinator.stop('offline smoke ended',now_ns=native.now*1000))
        native.advance(native.now+4000)
        result.update(host_phase=native.host.phase,host_failed=native.host.failed,
                      receipt_count=len(native.host.ledger.events),updates=native.updates,
                      received=native.received)
        native.close()
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        (args.output/'INDEX.md').write_text('Offline learned-policy compatibility smoke. Recorded review frames cannot react to generated actions. result.json retains CPU time, decoded outputs, coordinator decisions and native receipt packets. No phone/serial activity.\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('decisions','received','updates')}))
    print(json.dumps([dict(index=d['index'],inference_us=d['inference_us'],phase=d['phase'],reason=d['reason'])
                      for d in result['decisions']]))
    return 0 if result['status']=='passed' and not result['host_failed'] else 1


if __name__=='__main__':raise SystemExit(main())
