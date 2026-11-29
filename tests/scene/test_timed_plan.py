import json
import numpy as np
import pytest
import torch
from test_data import corpus
from trueskate_ai.model2.scene.plan import Plan,compile_plan
from trueskate_ai.model2.scene.sequence import Sequence,Gesture
from trueskate_ai.sim.timed_waypoints import TimedWaypoints
from trueskate_ai.model2.scene.policy import (Config,Policy,encode,initialize_from_sequences,
    component_log_prob,joint_loss,decode_candidate,sample,save_checkpoint,load_checkpoint)
from trueskate_ai.model2.scene.execution import execute_plan
from trueskate_ai.model2.scene.session import Controller
from trueskate_ai.model2.scene.timed_data import select_target
from trueskate_ai.model2.scene.data import build_dataset,EpisodeDataset,write_json,validate_dataset


def sequence(x=.5):
    return Sequence((Gesture(0,TimedWaypoints(((x,.5),(x,.5),(.6,.6)),(0,70,150))),
                     Gesture(50,TimedWaypoints(((.6,.6),(.5,.5)),(0,100)))))


def cfg():return Config(3,3,width=64,layers=1,timed_plan=True)


def test_plan_roundtrip_holds_overlap_cap_and_zero():
    for p in (Plan(150,sequence()),Plan(500)):
        assert Plan.from_dict(json.loads(json.dumps(p.to_dict())))==p
    assert compile_plan(Plan(500))==[]
    assert compile_plan(Plan(150,sequence()))[0]['gestures'][0]['waypoints'][1]['duration_ms']==70
    long=Sequence((Gesture(0,TimedWaypoints(((.5,.5),(.6,.6)),(0,19800))),))
    with pytest.raises(ValueError,match='20 second'):compile_plan(Plan(500,long))
    for bad in (-1,501,.5,True):
        with pytest.raises(ValueError):Plan(bad,sequence())
    with pytest.raises(ValueError):Plan(200)


def test_joint_count_delay_padding_masks_and_reload(tmp_path):
    c=cfg();m=Policy(c).eval()
    plans=[Plan(500),Plan(100,sequence()),Plan(300,sequence(.4))]
    selected=initialize_from_sequences(m,plans)
    assert selected[0]==0 and all(i in (1,2) for i in selected[1:])
    frames=torch.zeros(3,6,3,448,207)
    pred=m(frames)
    assert 'act_logit' not in pred and pred['count'].shape==(3,8,4)
    targets={k:torch.stack([encode(p,c)[k] for p in plans]) for k in encode(plans[0],c)}
    before=component_log_prob(pred,targets,c)
    changed={k:v.clone() for k,v in pred.items()}
    for k in ('coordinates','duration','gaps','segments','moving','delay'):changed[k][0]+=10
    torch.testing.assert_close(component_log_prob(changed,targets,c)[0],before[0])
    changed['delay'][1]+=1
    assert (component_log_prob(changed,targets,c)[1] < before[1]).all()
    joint_loss(pred,targets,c).backward()
    assert m.count.bias.grad.abs().sum()>0
    assert decode_candidate(pred,c,0)==Plan(500)
    decoded=decode_candidate(pred,c,1).sequence
    for a,b in zip(decoded.gestures,plans[selected[1]].sequence.gestures):
        assert a.onset_ms==b.onset_ms and a.path.times_ms==b.path.times_ms
        np.testing.assert_allclose(a.path.points,b.path.points,atol=1e-6)
    save_checkpoint(tmp_path/'m.pt',m,epoch=1,validation=1.,provenance={})
    loaded,checkpoint=load_checkpoint(tmp_path/'m.pt')
    assert checkpoint['schema']=='scene_policy_v4' and loaded.action_gate is None
    torch.testing.assert_close(loaded(frames)['delay'],pred['delay'])
    # Padded slots do not affect a complete plan's likelihood.
    changed={k:v.clone() for k,v in pred.items()}
    for k in ('coordinates','duration','segments','moving'):changed[k][:,:,2]+=100
    changed['gaps'][:,:,1]+=100
    torch.testing.assert_close(component_log_prob(changed,targets,c),before)


def test_sampler_keeps_delay_and_complete_candidate_together():
    c=cfg();m=Policy(c).eval()
    initialize_from_sequences(m,[Plan(500),Plan(25,sequence(.4)),Plan(450,sequence(.7))])
    pred=m(torch.zeros(1,6,3,448,207))
    pred['mixture'].fill_(-100);pred['mixture'][0,2]=100
    k,_,plan=sample(pred,c)
    assert k==2 and plan.delay_ms==450
    for a,b in zip(plan.sequence.gestures,sequence(.7).gestures):
        assert a.onset_ms==b.onset_ms and a.path.times_ms==b.path.times_ms
        np.testing.assert_allclose(a.path.points,b.path.points,atol=1e-6)


def test_target_never_skips_invalid_or_ongoing_proposals():
    proposals=[dict(id='bad',onset_s=1.,end_s=1.5),dict(id='good',onset_s=2.,end_s=2.15)]
    eligible={'good':dict(onset_s=2.,sequence=sequence().to_dict())}
    assert select_target(.7,proposals,eligible,3.) is None
    assert select_target(1.2,proposals,eligible,3.) is None
    assert select_target(.49,proposals,eligible,3.)[0]==Plan(500)
    assert select_target(.5,proposals,eligible,3.) is None
    assert select_target(1.7,proposals,eligible,3.)[0]==Plan(300,sequence())
    assert select_target(2.7,proposals,eligible,3.) is None


class Clock:
    def __init__(self,t=10.):self.t=t
    def now(self):return self.t
    def sleep(self,s):self.t+=s


@pytest.mark.parametrize('inference,delay,first',[(.2,500,10.5),(.2,50,10.2),(.1,100,10.1)])
def test_deliberate_delay_consumes_inference_and_serializes(inference,delay,first):
    c=Clock(10+inference);calls=[];timing={}
    def submit(p,timeout):calls.append(c.t);c.t+=.4;return {'value':None}
    execute_plan(Plan(delay,sequence()),submit=submit,frame_received_s=10,stream_error=lambda:None,
        guard=lambda:None,clock=c.now,sleep=c.sleep,timing=timing)
    assert calls==pytest.approx([first,first+.4])
    assert timing['input_age_at_acceptance_s']==pytest.approx(inference)
    assert timing['intentional_delay_s']==delay/1000
    assert timing['input_age_at_first_submission_s']==pytest.approx(first-10)


@pytest.mark.parametrize('mode',['stale','late','stream','deadline','unsafe','overrun'])
def test_plan_failures_stop_without_retry(mode):
    c=Clock(10.3 if mode=='stale' else 10.1);calls=[];events=[];guards=[]
    def guard():
        guards.append(1)
        if mode=='late' and len(guards)==2:c.t+=.3
    def error():return 'stale live frames' if mode=='stream' and c.t>10.3 else None
    def submit(*a):calls.append(c.t);c.t+=21 if mode=='overrun' else .1;return {'value':None}
    seq=sequence() if mode!='unsafe' else Sequence((Gesture(0,TimedWaypoints(((.1,.1),(.2,.2)),(0,100))),))
    with pytest.raises((ValueError,RuntimeError,TimeoutError)):
        execute_plan(Plan(500,seq),submit=submit,frame_received_s=10,stream_error=error,guard=guard,
            clock=c.now,sleep=c.sleep,deadline_s=10.4 if mode=='deadline' else None,events=events)
    assert len(calls)==(1 if mode=='overrun' else 0)


def test_pause_only_no_touch_and_new_observation_after_horizon(tmp_path):
    from trueskate_ai.model2.scene.session import Controller
    c=Clock(0);choices=[];calls=[]
    def choose(d):
        received=c.t;choices.append(received);c.t+=.2
        return Plan(500),received,dict(plan=Plan(500).to_dict())
    controller=Controller(choose,lambda *a:calls.append(a),lambda:None,lambda *a:None,lambda:None,clock=c.now,sleep=c.sleep)
    controller.play_window(tmp_path,6.2,[])
    assert calls==[] and choices[:3]==pytest.approx([0,.5,1.])
    assert all(r['status']=='wait' and 'timing' in r for r in controller.decisions)


def test_v3_dataset_actual_frame_anchor_horizon_bad_proposals_and_training(corpus,tmp_path):
    from trueskate_ai.model2.scene.training import fit
    _,raw_path,review_path=corpus
    review=json.loads(review_path.read_text())
    review['gameplay_ranges']=[dict(recording=str(i),start_s=0.,end_s=2.9,reviewer_provenance='agent') for i in range(3)]
    write_json(review_path,review)
    out=tmp_path/'timed'
    manifest=build_dataset(raw_path,review_path,out,timed_plans=True)
    assert manifest['schema']=='scene_dataset_v3'
    assert all(v['pause'] and v['gesture'] for v in manifest['plan_counts'].values())
    for row in manifest['episodes']:
        assert row['anchor_s']==row['observation_times'][-1]<row['decision_s']
        if row['kind']=='pause':assert row['anchor_s']+.5<1 or row['anchor_s']>=1.8
        else:assert row['plan']['delay_ms']==round((1-row['anchor_s'])*1000)
    ds=EpisodeDataset(out/'dataset.json','train')
    assert all(ds[i]['count']==(1 if r['kind']=='gesture' else 0) for i,r in enumerate(ds.rows))
    history,report=fit(out/'dataset.json',tmp_path/'trained',epochs=1,max_seconds=60)
    model,checkpoint=load_checkpoint(tmp_path/'trained/best.pt')
    assert checkpoint['schema']=='scene_policy_v4' and model.cfg.width==64
    assert set(report['by_kind'])=={'pause','gesture'}
    assert 'validation_pause_joint_nll' in history[0]
    assert checkpoint['validation']==history[0]['validation_joint_nll']
    # Future horizons and initial timing cannot be moved by editing the manifest.
    pause=next(r for r in manifest['episodes'] if r['kind']=='pause')
    pause['gameplay_range_s'][1]=pause['anchor_s']+.49
    with pytest.raises(ValueError,match='observed clean'):validate_dataset(manifest,out)


def test_no_clean_ranges_fails_before_training(corpus,tmp_path):
    _,raw,review=corpus
    with pytest.raises(ValueError,match='both splits'):build_dataset(raw,review,tmp_path/'no-ranges',timed_plans=True)


def test_continuous_optimizer_includes_initial_delay():
    from trueskate_ai.model2.scene.training import _optimizer
    model=Policy(cfg())
    optimizer=_optimizer(model,3e-5)
    continuous={id(p) for group in optimizer.param_groups if group['lr']==3e-5 for p in group['params']}
    assert all(id(p) in continuous for p in model.delay.parameters())
    assert all(id(p) in continuous for p in model.coordinates.parameters())
    assert all(id(p) not in continuous for p in model.count.parameters())


def test_stream_health_distinguishes_fresh_stream_from_old_model_input(monkeypatch):
    from trueskate_ai.model2.scene.stream import Stream
    import trueskate_ai.model2.scene.stream as module
    monkeypatch.setattr(module.time,'monotonic',lambda:10.)
    stream=Stream()
    stream.begin_plan(9.9)
    stream.frames.append((9.9,None))
    assert stream.health_error() is None
    monkeypatch.setattr(module.time,'monotonic',lambda:10.2)
    assert 'stale' in stream.health_error()
    stream.frames.append((10.2,None))
    assert 'interrupted' in stream.health_error()
    stream.frames.clear();stream.frames.append((10.2,None))
    stream.freshness_error='live stream interrupted'
    assert 'interrupted' in stream.health_error()


def test_explicitly_rejected_recording_cannot_supply_pause_labels(corpus,tmp_path):
    _,raw_path,review_path=corpus
    raw=json.loads(raw_path.read_text());review=json.loads(review_path.read_text())
    source=next(r for r in raw['recordings'] if r['split']=='train')
    rejected=next(e for e in raw['episodes'] if e['recording']==source['id'])
    next(r for r in review['episodes'] if r['id']==rejected['id'])['verdict']='incorrect'
    review['gameplay_ranges']=[dict(recording=str(i),start_s=0.,end_s=2.9,reviewer_provenance='agent') for i in range(3)]
    write_json(review_path,review)
    manifest=build_dataset(raw_path,review_path,tmp_path/'rejected',timed_plans=True)
    assert not any(r['source_video']==source['video'] for r in manifest['episodes'])
    record=next(r for r in manifest['coverage'] if r['id']==rejected['id'])
    assert not record['included'] and record['verdict']=='incorrect'


def test_joint_likelihood_cannot_borrow_delay_from_another_trajectory_head():
    c=cfg();model=Policy(c).eval()
    initialize_from_sequences(model,[Plan(500),Plan(25,sequence(.4)),Plan(450,sequence(.7))])
    pred=model(torch.zeros(1,6,3,448,207))
    pred['mixture'].fill_(-100);pred['mixture'][0,1:3]=0
    def loss(plan):return joint_loss(pred,{k:v[None] for k,v in encode(plan,c).items()},c)
    assert loss(Plan(25,sequence(.7))) > loss(Plan(450,sequence(.7)))+20


@pytest.mark.parametrize('overrun',[False,True])
def test_inference_does_not_shorten_legacy_twenty_second_touch_budget(overrun):
    c=Clock(10.2);calls=[]
    long=Sequence((Gesture(0,TimedWaypoints(((.5,.5),(.6,.6)),(0,20000))),))
    def submit(payload,timeout):
        calls.append((c.t,timeout));c.t+=20.001 if overrun else 20.
        return {'value':None}
    kwargs=dict(submit=submit,frame_received_s=10.,stream_error=lambda:None,
                guard=lambda:None,clock=c.now,sleep=c.sleep)
    if overrun:
        with pytest.raises(TimeoutError):execute_plan(Plan(0,long),**kwargs)
    else:execute_plan(Plan(0,long),**kwargs)
    assert len(calls)==1 and calls[0]==pytest.approx((10.2,20.))


@pytest.mark.parametrize('delay,guards',[(0,0),(500,1)])
def test_input_guarded_plan_skips_only_the_acceptance_guard(delay,guards):
    c=Clock(10.1);calls=[];seen=[];timing={}
    def submit(p,timeout):calls.append(c.t);c.t+=.1;return {'value':None}
    plan=Plan(delay,sequence())
    execute_plan(plan,submit=submit,frame_received_s=10,stream_error=lambda:None,guard=lambda:seen.append(c.t),
        clock=c.now,sleep=c.sleep,timing=timing,payloads=compile_plan(plan),input_guarded=True)
    assert len(seen)==guards and len(calls)==2 and timing['input_guarded'] is True


def test_session_compiles_each_plan_once(tmp_path,monkeypatch):
    from trueskate_ai.model2.scene import session,execution
    count=[]
    def counted(*a,**k):count.append(1);return compile_plan(*a,**k)
    for module in (session,execution):monkeypatch.setattr(module,'compile_plan',counted,raising=False)
    monkeypatch.setattr('trueskate_ai.model2.scene.plan.compile_plan',counted)
    c=Clock(0);guards=[]
    def choose(d):
        received=c.t;c.t+=.1
        return Plan(0,sequence()),received,dict(plan=Plan(0,sequence()).to_dict())
    def submit(p,t):c.t+=.1;return {'value':None}
    controller=Controller(choose,submit,lambda:guards.append(1),lambda *a:None,lambda:None,
                          clock=c.now,sleep=c.sleep,input_guarded=True)
    controller.since_reset=2
    controller.play_window(tmp_path,30,[])
    executed=[r for r in controller.decisions if r['status']=='executed']
    assert executed and len(count)==len(executed) and guards==[]


def test_each_plan_starts_from_a_reset_after_its_outcome_settles(tmp_path):
    c=Clock(0);log=[]
    def choose(d):
        received=c.t;c.t+=.1;log.append(('choose',c.t))
        return Plan(0,sequence()),received,dict(plan=Plan(0,sequence()).to_dict())
    def submit(p,t):c.t+=.1;log.append(('touch',c.t));return {'value':None}
    def reset(d,row):log.append(('reset',c.t));c.t+=3
    controller=Controller(choose,submit,lambda:None,reset,lambda:None,clock=c.now,sleep=c.sleep,
                          input_guarded=True,plans_per_reset=1,settle_s=4.)
    controller.since_reset=1  # the window opens after an executed plan
    controller.play_window(tmp_path,40,[])
    kinds=[k for k,_ in log if k!='touch']
    assert kinds[:4]==['reset','choose','reset','choose'] and kinds.count('reset')==kinds.count('choose')
    touches=[t for k,t in log if k=='touch'];resets=[t for k,t in log if k=='reset']
    assert resets[1]-touches[1]>=4-1e-9
    assert {r['reason'] for r in controller.resets}=={'after_each_plan'}
