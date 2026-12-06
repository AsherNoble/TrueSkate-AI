"""Production coordinator through actual native Runtime; no physical I/O."""
from dataclasses import replace

import pytest

from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.policy.execution_trace import Fault, NEUTRAL, Observation
from trueskate_ai.policy.pico_coordinator import PicoCoordinator
from test_pico_policy_loop import NativeLoop, planned_rows, policy_loop_binary  # noqa: F401


class CoordinatedLoop(NativeLoop):
    def __init__(self, binary, *, uncertainty_us=0, delay_us=80_000):
        self.coordinator = None
        self.updates = []
        super().__init__(binary, uncertainty_us=uncertainty_us, delay_us=delay_us)
        self.coordinator = PicoCoordinator(self.host, self.context,
            max_callback_age_us=10_000, ingress_guard_us=500, reply_timeout_us=20_000)

    def consume(self, packet, at):
        if self.coordinator is None:
            return super().consume(packet, at)
        update = self.coordinator.receive(packet, now_ns=at*1000)
        self.updates.append(update)
        return update.wire

    def apply(self, update, at):
        self.updates.append(update)
        if update.wire:
            self.send(update.wire, at)

    def warmup(self):
        for at in (1_001_000,1_050_000,1_100_000,1_150_000,1_200_000,1_250_000):
            self.advance(at)
            tick=((at-self.context.origin_board_us+20_000)*60+999_999)//1_000_000
            self.apply(self.coordinator.warmup(start_tick=tick,now_ns=at*1000), at)
            assert self.coordinator.phase == 'idle'

    def chunk(self, index):
        return tuple(self.observation(i) for i in range(index-2,index+1))

    def begin(self, index):
        chunk=self.chunk(index);at=(chunk[-1].consumed_at_ns+999)//1000
        self.advance(at)
        self.apply(self.coordinator.begin(chunk,now_ns=at*1000),at)
        return next((u.inputs for u in reversed(self.updates) if u.inputs), None)

    def finish(self, inputs, rows, *, duration_us=35_000):
        at=inputs.started_ns//1000+duration_us
        self.advance(at)
        update=self.coordinator.finish(inputs, rows,now_ns=at*1000)
        self.apply(update,at)
        return update


@pytest.fixture
def coordinated(policy_loop_binary, request):
    parameter=getattr(request,'param',0)
    loop=CoordinatedLoop(policy_loop_binary,**(parameter if isinstance(parameter,dict) else dict(uncertainty_us=parameter)))
    try:yield loop
    finally:loop.close()


def test_six_replans_use_actual_history_and_immutable_ack_prefix(coordinated):
    loop=coordinated;loop.warmup();prefixes=[]
    for variant,index in enumerate((18,21,24,27,30,33)):
        before=dict(loop.coordinator.admitted_future)
        inputs=loop.begin(index)
        assert inputs is not None and len(inputs.own_states)==3
        assert len(inputs.committed_prefix)==10
        assert loop.coordinator.phase=='planning'
        if index==21:
            assert inputs.own_states[-1]==(0.,)*7
            assert inputs.committed_prefix[-1][0]==1
        frozen={tick:state for tick,state in before.items() if index+1<=tick<index+11}
        assert not loop.finish(inputs,planned_rows(index+11,variant)).reason
        assert loop.coordinator.phase=='idle'
        after=dict(loop.coordinator.admitted_future)
        assert all(after[tick]==state for tick,state in frozen.items())
        prefixes.append(frozen)
        assert len(after)<=24
    assert loop.host.armed and not loop.host.failed
    assert sum(u.admitted for u in loop.updates)==12  # six explicit warmups + six learned-shaped plans


def test_nonconsecutive_frame_chunk_stops(coordinated):
    loop=coordinated;loop.warmup()
    rows=list(loop.chunk(18));rows[0]=loop.observation(15)
    result=loop.coordinator.begin(rows,now_ns=rows[-1].consumed_at_ns)
    assert result.reason and loop.coordinator.phase=='stopped'


def test_history_missing_after_valid_reservation_stops_and_cancels(coordinated):
    loop=coordinated
    # First valid decision before any neutral report evidence exists.
    chunk=loop.chunk(2);at=(chunk[-1].consumed_at_ns+999)//1000
    loop.advance(at)
    loop.apply(loop.coordinator.begin(chunk,now_ns=at*1000),at)
    assert loop.coordinator.phase=='stopped'
    assert 'history' in loop.coordinator.reason
    assert loop.host.phase=='cancelled' and not loop.host.armed
    loop.operation('service',at+2000)
    assert not loop.host.failed


@pytest.mark.parametrize('mode',['late','unsafe','fractional_down','stale_result'])
def test_bad_or_late_inference_cancels_without_installing(coordinated,mode):
    loop=coordinated;loop.warmup();inputs=loop.begin(18)
    before=loop.coordinator.admitted_future
    rows=planned_rows(29,0)
    if mode=='unsafe':rows[0]=(1,.1,.1,0,0,0,0)
    if mode=='fractional_down':rows[0]=(.3,.4,.5,0,0,0,0)
    if mode=='stale_result':inputs=replace(inputs)
    result=loop.finish(inputs,rows,duration_us=110_000 if mode=='late' else 35_000)
    assert result.reason and loop.coordinator.phase=='stopped'
    assert loop.coordinator.admitted_future==before
    assert not loop.host.armed
    assert not loop.coordinator.finish(inputs,rows,now_ns=loop.board_us*1000).wire


def test_unsafe_last_learned_knot_cannot_install_an_earlier_neutral_prefix(coordinated):
    loop=coordinated;loop.warmup();inputs=loop.begin(18)
    before=loop.coordinator.admitted_future
    # Shape seen in the retained plan-08 smoke: eleven neutral states, then a
    # decoded Down near the protected top edge. No partial admission/clipping.
    rows=[(0,)*7]*11+[(1,.946919322,.019739360,0,0,0,0)]
    result=loop.finish(inputs,rows)
    assert 'usable region' in result.reason
    assert loop.coordinator.admitted_future==before
    assert loop.host.phase=='cancelled' and not loop.host.failed


def test_poll_stops_inference_before_deadline_without_waiting_for_result(coordinated):
    loop=coordinated;loop.warmup();inputs=loop.begin(18)
    at=inputs.started_ns//1000+76_000
    result=loop.coordinator.poll(now_ns=at*1000)
    assert result.wire and result.reason
    assert motion.decode(result.wire[:-1]).kind==motion.Type.CANCEL


def test_pending_reservation_timeout_drains_old_ack_and_cancel(coordinated):
    loop=coordinated;loop.warmup()
    chunk=loop.chunk(18);at=chunk[-1].consumed_at_ns//1000;loop.advance(at)
    pending=loop.coordinator.begin(chunk,now_ns=at*1000)
    # Command was queued for sending, but its reply has not yet arrived.
    stopped=loop.coordinator.poll(now_ns=(at+20_001)*1000)
    assert stopped.wire and 'timed out' in stopped.reason
    # Deliver original first; its exact reply drains without installing a plan.
    loop.send(pending.wire,at+20_001)
    loop.send(stopped.wire,at+20_002)
    loop.operation('service',at+22_000)
    assert loop.host.phase=='cancelled' and not loop.host.failed
    assert loop.coordinator.phase=='stopped'


@pytest.mark.parametrize('field',['committed_until','stored_until','queue_revision','flags'])
def test_forged_matching_ack_never_updates_mirror(coordinated,field):
    loop=coordinated;loop.warmup();inputs=loop.begin(18)
    at=inputs.started_ns//1000+35_000;loop.advance(at)
    before=loop.coordinator.admitted_future
    outgoing=loop.coordinator.finish(inputs,planned_rows(29,0),now_ns=at*1000)
    command=motion.decode(outgoing.wire[:-1])
    reply=motion.Command(motion.Type.ACK,loop.host.session,command.seq,
        queue_revision=command.expected_revision+1,credit=1,committed_until=29,stored_until=41)
    reply=replace(reply,**{field:getattr(reply,field)+1})
    result=loop.coordinator.receive(motion.encode(reply)[:-1],now_ns=at*1000)
    assert result.reason and loop.coordinator.phase=='stopped'
    assert loop.coordinator.admitted_future==before


@pytest.mark.parametrize('coordinated',[100],indirect=True)
def test_uncertain_history_never_falls_back_to_future_forecast(coordinated):
    loop=coordinated;loop.warmup()
    first=loop.begin(18);loop.finish(first,[(1,.3,.5,0,0,0,0)]*12)
    # The effect interval around a recorded transition is genuinely uncertain.
    # Existing ledger tests exercise the exact transition; coordinator must honor it.
    loop.host.ledger.append(Fault(loop.host.session,0,'synthetic missing receipt'),
                            received_at_host_ns=loop.board_us*1000)
    before=loop.coordinator.admitted_future
    loop.begin(21)
    assert loop.coordinator.phase=='stopped' and loop.coordinator.admitted_future==before


def test_constructor_requires_matching_actual_arm(coordinated):
    loop=coordinated
    with pytest.raises(ValueError,match='freshly bound'):
        PicoCoordinator(loop.host,replace(loop.context,policy_epoch_ns=1_000_001_000),
            max_callback_age_us=10_000,ingress_guard_us=500,reply_timeout_us=20_000)


@pytest.mark.parametrize('index',[19,24])
def test_overlapping_or_skipped_chunks_do_not_enter_model_cache(coordinated,index):
    loop=coordinated;loop.warmup();inputs=loop.begin(18)
    loop.finish(inputs,planned_rows(29,0))
    # Coordinator call only: skip delivery because an overlapping chunk's time is past.
    rows=loop.chunk(index)
    result=loop.coordinator.begin(rows,now_ns=max(loop.board_us*1000,rows[-1].consumed_at_ns))
    assert result.reason and 'consecutive chunks' in result.reason


@pytest.mark.parametrize('mode',['regression','conflicting_repeat','stream'])
def test_source_contract_checks_across_chunk_boundary(coordinated,mode):
    loop=coordinated;loop.warmup();inputs=loop.begin(18);loop.finish(inputs,planned_rows(29,0))
    rows=list(loop.chunk(21))
    if mode=='regression':rows[0]=replace(rows[0],source_index=17)
    if mode=='conflicting_repeat':rows[0]=replace(rows[0],source_index=18)
    if mode=='stream':rows=[replace(row,stream_id='new-stream') for row in rows]
    result=loop.coordinator.begin(rows,now_ns=rows[-1].consumed_at_ns)
    assert result.reason and loop.coordinator.phase=='stopped'


def test_device_four_ms_admission_guard_is_budgeted_locally(coordinated):
    loop=coordinated;loop.warmup();inputs=loop.begin(18)
    from trueskate_ai.policy.execution_trace import receiver_slot_us
    slot=receiver_slot_us(loop.context.origin_board_us,29)
    # <4ms device headroom but source age still <75ms; choose zero effect delay
    # for this narrow pure-adapter test so the lease is not the limiting factor.
    from trueskate_ai.policy.pico_adapter import prepare_plan,SessionTiming,LatePlan
    cal=replace(loop.cal,delay_us=0)
    timing=SessionTiming(loop.host.session,loop.context.policy_epoch_ns,cal,(0,0))
    obs=inputs.observations[-1]
    slot=receiver_slot_us(timing.origin_board_us,29)
    late_start=slot*1000-10_000_000
    args=dict(observation=obs,states=[(0,)*7],retained_predecessor=NEUTRAL,calibration=cal,
        started_ns=late_start,finished_ns=slot*1000-2_000_000,session=loop.host.session,
        seq=100,expected_revision=1,session_timing=timing,max_callback_age_us=300_000)
    assert prepare_plan(**args,admission_guard_us=0).timing.feasible  # prior omitted-device-margin behavior
    with pytest.raises(LatePlan):prepare_plan(**args)


@pytest.mark.parametrize('coordinated',[dict(delay_us=160_000)],indirect=True)
def test_tight_effect_delay_locally_cancels_late_inference(coordinated):
    loop=coordinated;loop.warmup();inputs=loop.begin(18)
    assert inputs is not None
    before=loop.coordinator.admitted_future
    result=loop.finish(inputs,planned_rows(29,0),duration_us=25_000)
    assert result.reason and 'deadline' in result.reason
    assert loop.coordinator.admitted_future==before
    assert loop.host.phase=='cancelled' and not loop.host.failed


def test_full_receipt_ledger_cannot_prevent_cancel(coordinated):
    loop=coordinated;loop.warmup()
    loop.host.ledger.capacity=len(loop.host.ledger.events)
    # Next actual receipt exceeds finite storage. The extra coordinator Fault
    # cannot fit either, but emergency cancellation must still be returned.
    loop.advance(1_260_000)
    assert loop.coordinator.phase=='stopped'
    assert not loop.host.armed
    assert any(u.wire and motion.decode(u.wire[:-1]).kind==motion.Type.CANCEL
               for u in loop.updates if u.reason)


def test_learned_planner_receives_receipt_states_and_committed_prefix(coordinated,monkeypatch):
    import numpy as np
    import torch
    from trueskate_ai.policy.plan_policy import PlanConfig,PlanPolicy
    from trueskate_ai.policy.pico_planner import ReceiptPlanner
    loop=coordinated;loop.warmup();inputs=loop.begin(18)
    model=PlanPolicy(PlanConfig(width=32,layers=1,heads=2,dropout=0.,image_hw=(64,32),
        chunk=3,flow=12,flow_steps=2)).eval()
    seen={}
    original=model.tokens
    def tokens(frames,states):
        seen['frames']=frames.clone();seen['states']=states.clone()
        return original(frames,states)
    monkeypatch.setattr(model,'tokens',tokens)
    original_flow=model._flow_generate
    def generate(context,given,*args,**kwargs):
        seen['given']=given.clone()
        return original_flow(context,given,*args,**kwargs)
    monkeypatch.setattr(model,'_flow_generate',generate)
    planner=ReceiptPlanner(model,loop.coordinator,max_chunks=166,seed=0)
    prediction=planner.predict(inputs,[np.full((80,40,3),127,np.uint8)]*3)
    assert len(prediction.states)==12
    assert torch.equal(seen['states'][0,0],torch.tensor(inputs.own_states))
    assert torch.equal(seen['given'][0,1:],torch.tensor(inputs.committed_prefix))
    assert seen['frames'].shape==(1,1,3,3,64,32)
    with pytest.raises(ValueError,match='unused'):planner.predict(inputs,[np.zeros((80,40,3),np.uint8)]*3)
