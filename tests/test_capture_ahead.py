from pathlib import Path
from types import SimpleNamespace
import sys
import time

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import run_timed_pico_capture_ahead as ahead
import supervise_recursive_bulk as supervisor
from collect_timed_pico_capture import file_hash,load,save
from trueskate_ai.collection.skateboards import PARKS


@pytest.fixture
def setup(tmp_path,monkeypatch):
    root=tmp_path/'runs';root.mkdir();control=tmp_path/'control';control.mkdir();receiver=tmp_path/'receiver';receiver.mkdir()
    save(receiver/'plan.json',dict(trajectory_version='timed-vertices-midpoint-nearest-v2'))
    manifest=tmp_path/'manifest.json';rows=[dict(id=n,park=PARKS[0],skateboard=0) for n in ('r0','r1','r2')]
    save(manifest,dict(recordings=rows,quotas=[dict(park=PARKS[0],skateboard=0,clips=2)]))
    monkeypatch.setattr(ahead,'smoke_ready',lambda *a:{(PARKS[0],0):2})
    monkeypatch.setattr(supervisor,'campaign_progress',lambda *a:dict(complete=True,clips=2))
    worker_calls=[]
    class Worker:
        def __init__(self,cmd,**kwargs):
            worker_calls.append(cmd)
            token=cmd[cmd.index('--worker-token')+1]
            save(control/'worker-status.json',dict(status='running',worker_token=token))
        def poll(self):return None
        def wait(self,timeout):return 0
        def terminate(self):pytest.fail('offline worker should end cleanly in fixture')
    monkeypatch.setattr(ahead.subprocess,'Popen',Worker)
    args=SimpleNamespace(out=root,manifest=manifest,state_dir=control,receiver=[receiver],campaign_args=['--','--touch-anchors'],
                         minutes=100,max_new_captures=2,max_invocations=10,nice=15)
    return args,rows,worker_calls


def ledger(args,*,recordings,pending=(),faults=None):
    save(args.out/'campaign.json',dict(manifest_sha256=file_hash(args.manifest),recordings=recordings,
          pending_exports=[dict(id=x,park=PARKS[0],skateboard=0,reserved_clips=1) for x in pending],capture_failures=faults or {}))


def captured(args,rid):
    folder=args.out/rid;folder.mkdir();save(folder/'capture.json',dict(status='captured'))
    save(folder/'plan.json',dict(trajectory_version='timed-vertices-midpoint-nearest-v2'))
    return folder


def proof(folder):
    save(folder/'labels.json',{});save(folder/'clock-evidence.json',dict(status='passed'))


def test_capture_ahead_two_ordered_pending_then_offline_admission_at_attempt_cap(setup,monkeypatch):
    args,rows,worker=setup;calls=[]
    def execute(cmd,**kwargs):
        calls.append(cmd)
        assert '--receiver' not in cmd and cmd[cmd.index('--pending-exports')+1]=='2' and cmd[cmd.index('--max-captures')+1]=='1'
        if len(calls)==1:
            captured(args,'r0');ledger(args,recordings={'r0':'awaiting ordered independent admission'},pending=['r0'])
        elif len(calls)==2:
            assert not ahead.ready(args.out/'r0')  # actual overlap, first worker still processing
            captured(args,'r1');ledger(args,recordings={'r0':'awaiting ordered independent admission','r1':'awaiting ordered independent admission'},pending=['r0','r1'])
        else:
            assert '--admission-only' in cmd
            for rid in ('r0','r1'):
                save(args.out/rid/'admission.json',dict(episodes=[[0,120]]))
            ledger(args,recordings={'r0':'admitted','r1':'admitted'})
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ahead.subprocess,'run',execute)
    def wait(_):
        for rid in ('r0','r1'):proof(args.out/rid)
    monkeypatch.setattr(ahead.time,'sleep',wait)
    result=ahead.supervise(args)
    assert result['status']=='complete' and result['attempts']==2 and len(calls)==3
    assert len(worker)==1 and '--offline-worker' in worker[0] and worker[0][worker[0].index('--nice')+1]=='15'
    assert (args.state_dir/'STOP').exists()


def test_capture_ahead_stops_after_first_physical_fault_without_new_attempt(setup,monkeypatch):
    args,rows,worker=setup;calls=[]
    def execute(cmd,**kwargs):
        calls.append(cmd);captured(args,'r0')
        ledger(args,recordings={'r0':'failed capture'},faults={'r0':{'proof':True}})
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ahead.subprocess,'run',execute)
    result=ahead.supervise(args)
    assert result['status']=='blocked' and 'hardware fault' in result['reason'] and len(calls)==1


def test_capture_ahead_no_progress_does_not_spin(setup,monkeypatch):
    args,rows,worker=setup;calls=[]
    monkeypatch.setattr(ahead.subprocess,'run',lambda cmd,**kwargs:calls.append(cmd) or SimpleNamespace(returncode=0))
    result=ahead.supervise(args)
    assert result['status']=='blocked' and 'no actual' in result['reason'] and len(calls)==1


def test_offline_worker_only_publishes_named_completed_raw(setup,monkeypatch):
    args,rows,_=setup
    captured(args,'r0');(args.out/'r1').mkdir();captured(args,'unknown')
    from xr2_timed_paths import export_game_labels
    calls=[];niceness=[]
    def publish(folder,receiver,max_time,max_xy,other):
        calls.append(folder.name);proof(folder);(args.state_dir/'STOP').touch()
        return {'status':'passed'}
    monkeypatch.setattr(export_game_labels,'publish',publish)
    monkeypatch.setattr(ahead.os,'nice',lambda n:niceness.append(n))
    ahead.offline_worker(args.manifest,args.out,args.state_dir,args.receiver,time.time()+30,15,'new-token')
    assert calls==['r0'] and niceness==[15] and ahead.ready(args.out/'r0')
    assert not (args.out/'unknown'/'clock-evidence.json').exists() and not (args.out/'r1'/'clock-evidence.json').exists()


def test_capture_ahead_refuses_unreconciled_partial_recorder_before_motion(setup,monkeypatch):
    args,rows,worker=setup
    (args.out/'r0').mkdir();save(args.out/'r0'/'start-intent.json',{})
    monkeypatch.setattr(ahead.subprocess,'run',lambda *a,**kw:pytest.fail('ambiguous raw allowed a new physical run'))
    with pytest.raises(RuntimeError,match='unreconciled partial'):
        ahead.supervise(args)


def test_background_worker_cap_is_not_inherited_by_physical_callback(setup,monkeypatch):
    import os
    args,rows,_=setup;args.worker_threads=1;args.nice=19
    launches=[];physical=[]
    class Worker:
        def __init__(self,cmd,**kwargs):
            launches.append((cmd,kwargs['env']))
            token=cmd[cmd.index('--worker-token')+1]
            save(args.state_dir/'worker-status.json',dict(status='running',worker_token=token))
        def poll(self):return None
        def wait(self,timeout):return 0
    monkeypatch.setattr(ahead.subprocess,'Popen',Worker)
    monkeypatch.setattr(ahead.subprocess,'run',lambda cmd,**kwargs:physical.append(kwargs) or SimpleNamespace(returncode=0))
    old=os.environ.get('TRUESKATE_NATIVE_DECODE_THREADS')
    result=ahead.supervise(args)
    assert result['status']=='blocked'
    assert launches[0][0][launches[0][0].index('--nice')+1]=='19'
    for key in ('TRUESKATE_NATIVE_DECODE_THREADS','TRUESKATE_SWSCALE_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        assert launches[0][1][key]=='1'
    assert 'env' not in physical[0] and os.environ.get('TRUESKATE_NATIVE_DECODE_THREADS')==old


def test_single_offline_worker_publishes_then_packs_only_named_reserved_raw(setup,monkeypatch):
    args,rows,_=setup
    folder=captured(args,'r0');ledger(args,recordings={'r0':'awaiting ordered independent admission'},pending=['r0'])
    from xr2_timed_paths import export_game_labels
    import campaign_worker_registration as registration
    calls=[]
    monkeypatch.setattr(ahead.os,'nice',lambda *_:None)
    def publish(raw,*a):
        calls.append(('publish',raw.name));proof(raw);return {'status':'passed'}
    def pack(manifest,root,entry,state,reservation):
        calls.append(('pack',entry['id']));assert reservation['id']==entry['id']
        save(root/entry['id']/registration.RECEIPT,dict(status='admitted'))
        (args.state_dir/'STOP').touch();return {'status':'admitted'}
    monkeypatch.setattr(export_game_labels,'publish',publish)
    monkeypatch.setattr(registration,'pack_reserved',pack)
    ahead.offline_worker(args.manifest,args.out,args.state_dir,args.receiver,time.time()+60,15,'test',pack_pending=True)
    assert calls==[('publish','r0'),('pack','r0')]
    assert load(args.out/'campaign.json')['recordings']['r0']=='awaiting ordered independent admission'


def test_deferred_native_snapshot_accepts_only_explicit_known_acquisition(setup,monkeypatch):
    args,rows,_=setup;folder=args.out/'r0';folder.mkdir()
    save(folder/'raw-acquisition.json',dict(status='stopped'))
    import collect_timed_pico_capture as collector
    monkeypatch.setattr(collector,'validate_raw_acquisition',lambda raw:load(raw/'raw-acquisition.json'),raising=False)
    ledger(args,recordings={'r0':'awaiting ordered independent admission'},pending=['r0'])
    with pytest.raises(ValueError,match='deferred raw'):
        ahead.snapshot(args.manifest,args.out,rows)
    snap=ahead.snapshot(args.manifest,args.out,rows,allow_deferred=True)
    assert snap['folders']=={'r0'} and not snap['head_ready'] and snap['clips']==0


def test_single_idle_predispatch_fault_requires_exact_recovery_and_retains_cap(setup,monkeypatch):
    args,rows,worker=setup;calls=[]
    def execute(cmd,**kwargs):
        calls.append(cmd)
        rid=f'r{len(calls)-1}';folder=args.out/rid;folder.mkdir()
        events=folder/'events.jsonl';events.write_text('{"event":"stopped"}\n')
        recovery=folder/'retry-recovery';recovery.mkdir()
        proof_path=recovery/'proof.json';save(proof_path,dict(status='clean-failed-capture',recording_uuid=None,events_sha256=file_hash(events)))
        current=load(args.out/'campaign.json') if (args.out/'campaign.json').exists() else dict(recordings={},capture_failures={})
        current['recordings'][rid]='failed capture; recovered clean; permanently withheld'
        current['capture_failures'][rid]=dict(proof_sha256=file_hash(proof_path))
        current.update(manifest_sha256=file_hash(args.manifest),pending_exports=[],retry_clean_faults=2)
        save(args.out/'campaign.json',current)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ahead.subprocess,'run',execute)
    result=ahead.supervise(args)
    assert len(calls)==2 and result['reason']=='consecutive hardware fault cap'


def test_worker_prioritizes_deferred_native_before_label_and_pack(setup,monkeypatch):
    import types,sys
    import collect_timed_pico_capture as collector
    from xr2_timed_paths import export_game_labels
    args,rows,_=setup
    folder=args.out/'r0';folder.mkdir();save(folder/'raw-acquisition.json',dict(recording_uuid='known',status='raw-acquired'))
    save(folder/'plan.json',dict(trajectory_version='timed-vertices-midpoint-nearest-v2'))
    ledger(args,recordings={'r0':'awaiting ordered independent admission'},pending=['r0'])
    monkeypatch.setattr(collector,'validate_raw_acquisition',lambda f:load(f/'raw-acquisition.json'),raising=False)
    monkeypatch.setattr(ahead.os,'nice',lambda *_:None)
    calls=[]
    def finalize(raw,config):
        calls.append('native');save(raw/'capture.json',dict(status='captured'));return dict(status='captured')
    monkeypatch.setitem(sys.modules,'finalize_deferred_native',types.SimpleNamespace(finalize=finalize))
    def publish(raw,*_):
        calls.append('label');proof(raw);(args.state_dir/'STOP').touch();return dict(status='passed')
    monkeypatch.setattr(export_game_labels,'publish',publish)
    ahead.offline_worker(args.manifest,args.out,args.state_dir,args.receiver,time.time()+60,15,'test',native_config={'rsd':['a','b']})
    assert calls==['native','label']
    assert load(args.out/'campaign.json')['recordings']['r0']=='awaiting ordered independent admission'


def test_split_native_and_persistent_label_backlog_advances_without_head_proof(setup,monkeypatch):
    import collect_timed_pico_capture as collector
    args,rows,worker=setup
    args.max_new_captures=3;args.worker_pack=True;args.defer_native_export=True;args.proof_backlog=24
    args.label_worker_control=args.out.parent/'persistent-label';args.label_worker_control.mkdir()
    args.label_worker_token='stable-label-token';args.native_drain_seconds=120
    save(args.label_worker_control/'worker-status.json',dict(status='running',worker_token=args.label_worker_token,
         manifest_sha256=file_hash(args.manifest),active_id='r0',proof_backlog=24))
    args.campaign_args=['--','--touch-anchors','--phone-ip','phone','--tunnel-python','python',
        '--rig-owner','owner','--attachment-directory','Attachments','--rsd','address','port','--pending-cross-cell']
    monkeypatch.setattr(collector,'validate_raw_acquisition',lambda f:load(f/'raw-acquisition.json'),raising=False)
    calls=[]
    def execute(cmd,**kwargs):
        index=len(calls);rid=f'r{index}';calls.append(cmd)
        assert cmd[cmd.index('--pending-exports')+1]=='24' and '--defer-native-export' in cmd and '--pending-worker-pack' in cmd
        folder=args.out/rid;folder.mkdir();save(folder/'raw-acquisition.json',dict(recording_uuid=rid))
        if index:
            save(args.out/f'r{index-1}'/'capture.json',dict(status='captured'))
        ledger(args,recordings={f'r{i}':'awaiting ordered independent admission' for i in range(index+1)},
               pending=[f'r{i}' for i in range(index+1)])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ahead.subprocess,'run',execute)
    def sleep(_):
        if len(calls)==3:save(args.out/'r2'/'capture.json',dict(status='captured'))
    monkeypatch.setattr(ahead.time,'sleep',sleep)
    result=ahead.supervise(args)
    assert result['reason']=='physical attempt cap; native attachments drained' and len(calls)==3
    assert len(worker)==1 and '--native-only' in worker[0] and '--worker-pack' not in worker[0]
    assert not (args.label_worker_control/'STOP').exists()
    snap=ahead.snapshot(args.manifest,args.out,rows,require_pack=True,allow_deferred=True,max_pending=24)
    assert len(snap['pending'])==3 and not snap['native_pending'] and not snap['head_ready']


def test_per_cell_ready_heads_do_not_wait_for_unrelated_earlier_proof(setup):
    args,rows,_=setup
    for rid in ('r0','r1','r2'):captured(args,rid)
    for rid in ('r1','r2'):proof(args.out/rid)
    rows[-1]['skateboard']=1
    ledger(args,recordings={rid:'awaiting ordered independent admission' for rid in ('r0','r1','r2')},pending=['r0','r1','r2'])
    state=load(args.out/'campaign.json')
    state['pending_exports'][-1]['skateboard']=1;save(args.out/'campaign.json',state)
    old=ahead.snapshot(args.manifest,args.out,rows,max_pending=24)
    new=ahead.snapshot(args.manifest,args.out,rows,max_pending=24,per_cell_order=True)
    assert not old['head_ready'] and new['ready_heads']=={'r2'}


def test_physical_cutoff_stops_new_takes_but_keeps_native_drain(setup,monkeypatch):
    import collect_timed_pico_capture as collector
    args,rows,worker=setup
    args.max_new_captures=3;args.worker_pack=True;args.defer_native_export=True;args.proof_backlog=24
    args.label_worker_control=args.out.parent/'persistent-label';args.label_worker_control.mkdir()
    args.label_worker_token='stable-label-token';args.native_drain_seconds=120;args.physical_cutoff_minutes=10
    save(args.label_worker_control/'worker-status.json',dict(status='running',worker_token=args.label_worker_token,
         manifest_sha256=file_hash(args.manifest),active_id=None,proof_backlog=24))
    args.campaign_args=['--','--touch-anchors','--phone-ip','phone','--tunnel-python','python',
        '--rig-owner','owner','--attachment-directory','Attachments','--rsd','address','port','--pending-cross-cell']
    monkeypatch.setattr(collector,'validate_raw_acquisition',lambda f:load(f/'raw-acquisition.json'),raising=False)
    clock=[1000.]
    monkeypatch.setattr(ahead.time,'time',lambda:clock[0])
    calls=[]
    def execute(cmd,**kwargs):
        calls.append(cmd)
        # Retry grace: the campaign may start a clean-fault retry until 85 s after the cutoff.
        assert float(cmd[cmd.index('--minutes')+1])==pytest.approx((600+ahead.RETRY_GRACE_S)/60)
        folder=args.out/'r0';folder.mkdir();save(folder/'raw-acquisition.json',dict(recording_uuid='r0'))
        ledger(args,recordings={'r0':'awaiting ordered independent admission'},pending=['r0'])
        clock[0]+=601  # the take ends after the cutoff
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ahead.subprocess,'run',execute)
    def sleep(_):
        save(args.out/'r0'/'capture.json',dict(status='captured'))
    monkeypatch.setattr(ahead.time,'sleep',sleep)
    result=ahead.supervise(args)
    assert result['reason']=='physical attempt cap; native attachments drained' and len(calls)==1
    assert result['config']['physical_cutoff_minutes']==10


def test_physical_cutoff_must_precede_deadline(setup):
    args,rows,worker=setup
    args.physical_cutoff_minutes=200
    with pytest.raises(ValueError,match='physical cutoff'):
        ahead.supervise(args)


def test_native_handoff_ends_batch_once_movie_is_saved_not_decoded(setup,monkeypatch):
    import collect_timed_pico_capture as collector
    args,rows,worker=setup
    args.max_new_captures=3;args.worker_pack=True;args.defer_native_export=True;args.proof_backlog=24
    args.label_worker_control=args.out.parent/'persistent-label';args.label_worker_control.mkdir()
    args.label_worker_token='stable-label-token';args.native_drain_seconds=120;args.physical_cutoff_minutes=10
    args.native_handoff=True
    save(args.label_worker_control/'worker-status.json',dict(status='running',worker_token=args.label_worker_token,
         manifest_sha256=file_hash(args.manifest),active_id=None,proof_backlog=24))
    args.campaign_args=['--','--touch-anchors','--phone-ip','phone','--tunnel-python','python',
        '--rig-owner','owner','--attachment-directory','Attachments','--rsd','address','port','--pending-cross-cell']
    monkeypatch.setattr(collector,'validate_raw_acquisition',lambda f:load(f/'raw-acquisition.json'),raising=False)
    clock=[1000.]
    monkeypatch.setattr(ahead.time,'time',lambda:clock[0])
    calls=[];sleeps=[]
    def execute(cmd,**kwargs):
        calls.append(cmd)
        folder=args.out/'r0';folder.mkdir();save(folder/'raw-acquisition.json',dict(recording_uuid='R0'))
        ledger(args,recordings={'r0':'awaiting ordered independent admission'},pending=['r0'])
        clock[0]+=601
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ahead.subprocess,'run',execute)
    def sleep(_):
        sleeps.append(1);folder=args.out/'r0'
        if len(sleeps)==1:return  # still pulling: no export proof yet
        if len(sleeps)==2:
            # cleanup already started: wait for the exact drain instead
            (folder/'native.mp4').write_bytes(b'movie');save(folder/'export.json',dict(uuid='R0',bytes=5))
            save(folder/'cleanup-intent.json',{});return
        (folder/'cleanup-intent.json').unlink(missing_ok=True)
    monkeypatch.setattr(ahead.time,'sleep',sleep)
    result=ahead.supervise(args)
    assert result['reason']==ahead.HANDOFF and len(calls)==1 and len(sleeps)==3
    assert result['config']['native_handoff'] is True
    assert not (args.out/'r0'/'capture.json').exists()


def test_native_handoff_needs_cutoff(setup):
    args,rows,worker=setup
    args.max_new_captures=3;args.worker_pack=True;args.defer_native_export=True;args.proof_backlog=24
    args.label_worker_control=args.out.parent/'persistent-label';args.label_worker_control.mkdir()
    args.label_worker_token='stable-label-token';args.native_handoff=True
    save(args.label_worker_control/'worker-status.json',dict(status='running',worker_token=args.label_worker_token,
         manifest_sha256=file_hash(args.manifest),active_id=None,proof_backlog=24))
    args.campaign_args=['--','--touch-anchors','--phone-ip','phone','--tunnel-python','python',
        '--rig-owner','owner','--attachment-directory','Attachments','--rsd','address','port','--pending-cross-cell']
    with pytest.raises(ValueError,match='native handoff'):
        ahead.supervise(args)


def test_native_capacity_wait_passes_the_physical_cutoff_to_take_callbacks(setup,monkeypatch):
    import collect_timed_pico_capture as collector
    args,rows,worker=setup
    args.max_new_captures=3;args.worker_pack=True;args.defer_native_export=True;args.proof_backlog=24
    args.label_worker_control=args.out.parent/'persistent-label';args.label_worker_control.mkdir()
    args.label_worker_token='stable-label-token';args.native_drain_seconds=120;args.physical_cutoff_minutes=10
    args.native_capacity_wait=True
    save(args.label_worker_control/'worker-status.json',dict(status='running',worker_token=args.label_worker_token,
         manifest_sha256=file_hash(args.manifest),active_id=None,proof_backlog=24))
    args.campaign_args=['--','--touch-anchors','--phone-ip','phone','--tunnel-python','python',
        '--rig-owner','owner','--attachment-directory','Attachments','--rsd','address','port','--pending-cross-cell']
    monkeypatch.setattr(collector,'validate_raw_acquisition',lambda f:load(f/'raw-acquisition.json'),raising=False)
    clock=[1000.]
    monkeypatch.setattr(ahead.time,'time',lambda:clock[0])
    calls=[]
    def execute(cmd,**kwargs):
        calls.append(cmd)
        folder=args.out/'r0';folder.mkdir();save(folder/'raw-acquisition.json',dict(recording_uuid='r0'))
        ledger(args,recordings={'r0':'awaiting ordered independent admission'},pending=['r0'])
        clock[0]+=601
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ahead.subprocess,'run',execute)
    monkeypatch.setattr(ahead.time,'sleep',lambda _:save(args.out/'r0'/'capture.json',dict(status='captured')))
    result=ahead.supervise(args)
    assert len(calls)==1 and float(calls[0][calls[0].index('--native-capacity-wait-until')+1])==pytest.approx(1600)
    assert result['config']['native_capacity_wait'] is True


def test_native_capacity_wait_needs_cutoff(setup):
    args,rows,worker=setup
    args.defer_native_export=True;args.native_capacity_wait=True
    args.campaign_args=['--','--touch-anchors','--phone-ip','phone','--tunnel-python','python',
        '--rig-owner','owner','--attachment-directory','Attachments','--rsd','address','port']
    with pytest.raises(ValueError,match='native capacity wait'):
        ahead.supervise(args)
