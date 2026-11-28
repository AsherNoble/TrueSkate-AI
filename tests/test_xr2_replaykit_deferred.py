"""Exercise the real handoff/controller without opening a TCP tunnel, WDA or USB device."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from xr2_timed_paths.replaykit import deferred


class Rig:
    def __init__(self,folder,patch,scenario):
        self.args=SimpleNamespace(out=folder, rsd=None, in_app_picker=True, operator_wait=1800,
            marker_helper='com.trueskate.research.touchtimeline',phone_ip='test-phone',config='private',
            pause_file=folder/'PAUSE')
        self.scenario=scenario
        self.now=3000.
        self.active=None
        self.trace=[]
        self.foreground=deferred.GAME
        self.release=threading.Event()
        self.tap=threading.Event()
        self.terminated=threading.Event()
        self.exit_code=None
        self.flush_until=None
        self.received_at=None
        self.action_time=None
        self.source=dict(kind='start',stream='source',uptime=300)
        patch.setattr(deferred,'time',SimpleNamespace(monotonic=lambda:self.now,sleep=self.sleep))
        patch.setattr(deferred,'connection',self.connection)
        patch.setattr(deferred,'http',self.http)
        patch.setattr(deferred,'wait_for_broadcast',self.wait_start)
        patch.setattr(deferred.subprocess,'Popen',self.popen)

    def sleep(self,seconds):
        if self.scenario in ('no-ack','lost-picker'): self.now+=seconds
        time.sleep(.001)

    def popen(self,cmd,stdout,stderr):
        assert cmd[-2:]==['--wait-seconds','1800']
        assert not self.trace and stdout.name.endswith('broadcast-receiver.log')
        self.trace.append('receiver starts')
        (self.args.out/'broadcast').mkdir()
        (self.args.out/'broadcast/samples.jsonl').touch()
        return self

    def poll(self): return self.exit_code

    def terminate(self):
        self.trace.append('receiver terminated')
        self.exit_code=-1
        self.terminated.set()

    def wait(self,timeout):
        if self.exit_code is not None: return self.exit_code
        assert self.received_at is not None
        self.now+=timeout
        assert self.now<=self.received_at+65.001
        if self.scenario=='pause-flush' and self.now>=self.received_at+47:
            self.args.pause_file.touch()
        if self.flush_until is not None and self.now<self.flush_until:
            raise subprocess.TimeoutExpired('receiver',timeout)
        self.trace.append('source flushed')
        with (self.args.out/'broadcast/samples.jsonl').open('a') as out:
            out.write('{"kind":"end"}\n')
        self.exit_code=0
        return 0

    def wait_start(self,folder,receiver,pause,deadline):
        assert receiver is self and deadline==4800
        ready=self.tap if self.scenario=='immediate' else self.release
        while not ready.wait(.001):
            if self.terminated.is_set(): raise RuntimeError('receiver ended')
            if time.monotonic()-self.real_start>5: raise AssertionError('setup did not release control')
        if self.scenario=='timeout':
            self.now=deadline
            raise TimeoutError('no operator-started XR2 broadcast received')
        if self.scenario=='pause':
            pause.touch()
            raise RuntimeError('operator paused')
        if self.scenario in ('wrong-session','lost-picker'): raise RuntimeError('no start')
        if self.scenario!='immediate':
            assert self.active is None
            self.now=4200.  # The operator taps after the old 900 s tunnel lifetime.
        self.received_at=self.now
        (folder/'samples.jsonl').write_text(json.dumps(self.source)+'\n')
        self.trace.append('source started')
        return self.source

    @contextmanager
    def connection(self,args,folder):
        stage=folder.name
        assert folder.is_dir() and args.rsd is None and self.active is None
        assert self.trace[0]=='receiver starts'
        self.active=stage
        self.trace.append('enter '+stage)
        try:
            if stage=='capture-control':
                assert self.received_at is not None
                self.now+=45 if self.scenario in ('lost-control','unclosed-stream','pause-flush') else 2
                if self.scenario in ('lost-control','unclosed-stream','pause-flush'):
                    self.flush_until=self.received_at+(60 if self.scenario=='lost-control' else 90)
                    raise RuntimeError('fresh RSD control could not start')
            yield ('separate-address-'+stage,222)
        finally:
            self.active=None
            self.trace.append('leave '+stage)
            if stage=='picker-control':
                assert not (args.out/'picker-session.json').exists()
                self.release.set()

    def http(self,url,body=None,timeout=None):
        assert self.active=='picker-control'
        if url.endswith('/wda/locked'): return {'value':self.scenario=='lost-picker' and self.now>3000}
        if url.endswith('/wda/video'): return {'value':None}
        if url.endswith('/wda/activeAppInfo'): return {'value':{'bundleId':self.foreground}}
        if url.endswith('/session'):
            assert self.trace.count('picker wda session')==0
            self.trace.append('picker wda session')
            return {'value':{'sessionId':'first-session'}}
        assert '/session/first-session/' in url and body['bundleId']==self.args.marker_helper
        if url.endswith('/launch'):
            flag,self.nonce,metal=body['arguments']
            assert flag=='--picker-nonce' and metal=='--timeline-metal' and len(bytes.fromhex(self.nonce))==24
            self.foreground=body['bundleId']
        else:
            assert url.endswith('/terminate')
        return {'value':None}

    def event(self,name,**details):
        self.trace.append(name)
        if name=='waiting-for-operator-broadcast':
            assert details['consent_deadline_host_s']==4800
            owner=json.loads((self.args.out/'picker-session.json').read_text())
            assert owner['session_id']=='first-session' and self.active=='picker-control'
            if self.scenario=='immediate':
                self.tap.set()
            elif self.scenario not in ('no-ack','lost-picker'):
                receipt={'schema':'xr2-picker-shown-v1','session_id':
                         'wrong' if self.scenario=='wrong-session' else owner['session_id']}
                tmp=self.args.out/'ack.tmp'
                tmp.write_text(json.dumps(receipt))
                tmp.replace(self.args.out/'picker-shown.json')

    def paired(self,args,rsd,event,*,active_broadcast,picker_nonce):
        assert self.active=='capture-control' and rsd==('separate-address-capture-control',222)
        receiver,start,deadline=active_broadcast
        assert receiver is self and start==self.source and deadline==self.received_at+65
        assert not (args.out/'picker-session.json').exists()
        assert picker_nonce==self.nonce
        self.trace.append('paired capture')
        self.action_time=self.now
        return 'paired result'

    def run(self):
        self.real_start=time.monotonic()
        return deferred.deferred_capture(self.args,self.event,self.paired)


@pytest.mark.parametrize('scenario',['late','immediate','no-ack'])
def test_tap_uses_two_disjoint_leases_and_its_original_receiver(tmp_path,monkeypatch,scenario):
    rig=Rig(tmp_path,monkeypatch,scenario)
    assert rig.run()=='paired result'
    assert rig.trace.index('leave picker-control')<rig.trace.index('enter capture-control')<rig.trace.index('paired capture')
    if scenario in ('late','no-ack'):
        if scenario=='no-ack':
            assert 'waiting-on-visible-helper-picker' in rig.trace and not (tmp_path/'picker-shown.json').exists()
        assert rig.received_at-3000>900
        assert rig.trace.index('leave picker-control')<rig.trace.index('source started')
    else:
        assert rig.trace.index('source started')<rig.trace.index('leave picker-control')
        assert not (tmp_path/'picker-shown.json').exists()
    assert rig.trace[-1]=='source flushed'


@pytest.mark.parametrize('scenario,reason',[('timeout','no operator'),('pause','operator paused'),
                                            ('wrong-session','different control'),('lost-picker','no longer visible')])
def test_no_setup_ack_or_consent_never_opens_acquisition(tmp_path,monkeypatch,scenario,reason):
    rig=Rig(tmp_path,monkeypatch,scenario)
    with pytest.raises((ValueError,RuntimeError,TimeoutError),match=reason): rig.run()
    assert not (tmp_path/'capture-control').exists()
    assert 'paired capture' not in rig.trace and rig.terminated.is_set()


@pytest.mark.parametrize('scenario',['lost-control','unclosed-stream','pause-flush'])
def test_control_failure_retains_raw_samples_only_within_original_budget(tmp_path,monkeypatch,scenario):
    rig=Rig(tmp_path,monkeypatch,scenario)
    with pytest.raises(RuntimeError,match='fresh RSD') as exc: rig.run()
    raw=(tmp_path/'broadcast/samples.jsonl').read_text()
    assert 'paired capture' not in rig.trace and '"kind": "start"' in raw
    if scenario=='lost-control':
        assert rig.trace[-1]=='source flushed' and '"kind":"end"' in raw
        assert rig.now-rig.received_at==60.
    else:
        assert rig.trace[-1]=='receiver terminated'
        assert rig.now-rig.received_at==(47. if scenario=='pause-flush' else 65.)
        assert 'original budget' in exc.value.__notes__[0]


def test_deferred_refuses_an_old_rsd_before_starting_receiver(tmp_path,monkeypatch):
    rig=Rig(tmp_path,monkeypatch,'late')
    rig.args.rsd=('old-address',123)
    with pytest.raises(ValueError,match='newly opened'): rig.run()
    assert not rig.trace
