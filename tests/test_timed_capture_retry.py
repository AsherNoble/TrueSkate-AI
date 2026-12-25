import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import collect_timed_pico_capture as capture
import fixed_scene_selector
import recover_timed_capture_retry as recovery
import run_timed_pico_campaign as campaign

PARK='Skatepark: Inbound'


def test_clean_failed_capture_requires_known_owned_export(tmp_path,monkeypatch):
    folder=tmp_path/'failed'; folder.mkdir()
    profile=tmp_path/'profile'; profile.write_text('profile')
    qualification=tmp_path/'qualified'; qualification.write_text('qualified')
    monkeypatch.setattr(recovery,'profile_digest',lambda _: 'known-profile')
    monkeypatch.setattr(recovery,'verify_selection',lambda *args:dict(profile_sha256='known-profile',qualification_sha256=capture.file_hash(qualification)))
    for name in ('before.png','park-reference.png'):
        (folder/name).write_text(name)
    capture.save(folder/'scene.json',dict(park=dict(park=PARK,screenshot_sha256=capture.file_hash(folder/'before.png'),reference_sha256=capture.file_hash(folder/'park-reference.png'))))
    events=[dict(event='stopped',error='failed')]
    def log():
        (folder/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    log()
    def evidence():
        return recovery.failed_capture_evidence(folder,PARK,0,profile,qualification)
    assert evidence()['recording_uuid'] is None  # never started
    capture.save(folder/'start-intent.json',{})
    with pytest.raises(FileNotFoundError):
        evidence()  # ambiguous start; live idle alone must not rescue it
    uid=str(uuid.uuid4()).upper()
    capture.save(folder/'recording.json',dict(uuid=uid))
    (folder/'native.mp4').write_bytes(b'kept recording')
    capture.save(folder/'export.json',dict(uuid=uid,bytes=14,sha256=capture.file_hash(folder/'native.mp4')))
    capture.save(folder/'attachments-before.json',dict(remaining_uuids=[]))
    capture.save(folder/'cleanup.json',dict(remaining_uuids=[uid]))
    capture.save(folder/'native-clock.json',{})
    capture.save(folder/'native_pts.json',[])
    with pytest.raises(ValueError,match='cleanup not proven'):
        evidence()
    capture.save(folder/'cleanup.json',dict(remaining_uuids=[]))
    events.insert(0,dict(event='verified-export',uuid=uid)); log()
    assert evidence()['recording_uuid']==uid
    # A separate --recover invocation appends its export event after the original stop.
    events.reverse()
    events[-1]['frames']=61
    log()
    with pytest.raises(ValueError,match='no completed exception'):
        evidence()
    pts=[i/60 for i in range(61)]
    capture.save(folder/'native_pts.json',pts)
    capture.save(folder/'native-clock.json',dict(pts=list(range(61)),time_base='1/60',width=100,height=200))
    capture.save(folder/'start-intent.json',dict(attachment_directory='tmp/Attachments'))
    capture.save(folder/'stop.json',dict(uuid=uid,confirmed=True))
    capture.save(folder/'cleanup-intent.json',dict(uuid=uid,directory='tmp/Attachments',sha256=capture.file_hash(folder/'native.mp4')))
    capture.save(folder/'recovery.json',capture.validate_duration(pts,0))
    assert evidence()['recording_uuid']==uid
    events[-1]['uuid']=str(uuid.uuid4()).upper()
    log()
    with pytest.raises(ValueError,match='does not match'):
        evidence()
    events[-1]['uuid']=uid
    events.reverse()
    log()
    (folder/'native.mp4').write_bytes(b'other contents')
    with pytest.raises(ValueError,match='cleanup not proven'):
        evidence()


def test_failed_campaign_smoke_and_cap_survive_resume(tmp_path,monkeypatch):
    out=tmp_path/'campaign'; out.mkdir()
    manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=9)]))
    rows=[dict(id=f'r{i}',park=PARK,skateboard=0,plan=f'{i}.json',park_reference='park.png') for i in range(6)]
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:None)
    monkeypatch.setattr(campaign,'export_pending',lambda *a:True)
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    attempted=[]; recovered=[]; admitted=[]
    def execute(cmd,check):
        if 'recover_timed_capture_retry.py' in cmd[1]:
            folder=Path(cmd[cmd.index('--folder')+1]); recovered.append(folder.name)
            proof=folder/'retry-recovery'; proof.mkdir()
            capture.save(proof/'proof.json',dict(status='clean-failed-capture'))
            return
        folder=Path(cmd[cmd.index('--out')+1]); folder.mkdir(); attempted.append(folder.name)
        if folder.name!='r1':
            for name in ('scene.json','scene-selection.json'):
                capture.save(folder/name,{})
            raise subprocess.CalledProcessError(1,cmd)
        capture.save(folder/'capture.json',dict(status='captured'))
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    def register(folder,entry,*,smoke,remaining):
        admitted.append((entry['id'],smoke))
        return dict(status='admitted',episodes=[1,2,3])
    monkeypatch.setattr(campaign,'register',register)
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=10,admission_only=False,
        retry_clean_faults=2,receiver=['local'],phone_ip='phone',port='serial',tunnel_python='device-python',
        selector_profile='profile',selector_qualification='report',selector_state='state',rig_owner='owner',
        rsd=None,touch_anchors=False,frame_witnesses=False,marker_helper=None,
        runner=None,cleanup_python=None,attachment_directory=None)
    campaign.run(args)
    assert attempted==['r0','r1','r2','r3']
    assert recovered==['r0','r2','r3'] and admitted==[('r1',True)]
    state=capture.load(out/'campaign.json')
    assert state['quota_progress'][0]['clips']==3
    assert state['capture_failures']['r0']['status']=='permanently withheld'
    assert not (out/'r0'/'capture.json').exists()
    # Restarting the finite process cannot bypass the consecutive fault cap.
    campaign.run(args)
    assert attempted==['r0','r1','r2','r3']
    assert admitted==[('r1',True),('r1',True)]


def test_retry_recovery_fresh_idle_and_exact_scene_before_state_restore(tmp_path,monkeypatch):
    out=tmp_path/'recovery'; out.mkdir()
    folder=tmp_path/'failed'; folder.mkdir()
    lease=tmp_path/'lease'; lease.write_text('owner')
    state=tmp_path/'state'
    before=dict(schema='xr2-fixed-state-v1',profile_sha256='profile',ready=False,park=PARK,skateboard=0)
    capture.save(state,before)
    args=SimpleNamespace(out=out,phone_ip='phone',rig_owner='owner',pause_file=tmp_path/'PAUSE',
        selector_profile='profile',selector_state=state,park=PARK,skateboard=0)
    monkeypatch.setattr(recovery,'LEASE',lease)
    monkeypatch.setattr(recovery,'profile_digest',lambda _:'profile')
    monkeypatch.setattr(recovery,'board_probe',lambda *a:None)
    monkeypatch.setattr(recovery,'verify_gameplay',lambda *a:True)
    checks={'active':None,'attachments':[],'scene':False}
    def http(url,*a,**kw):
        vals={'locked':False,'video':checks['active'],'activeAppInfo':{'bundleId':recovery.GAME},'screenshot':'cG5n'}
        return dict(value=vals[url.rsplit('/',1)[-1]])
    monkeypatch.setattr(recovery,'http',http)
    def validate(*args,**kw):
        if not checks['scene']:
            raise ValueError('not exact')
        return dict(park=PARK,slot=0)
    monkeypatch.setattr(recovery,'validate_scene',validate)
    service=lambda *a:dict(remaining_uuids=checks['attachments'])
    checks['active']={'uuid':'other'}
    with pytest.raises(ValueError,match='idle'):
        recovery.prove_and_restore(args,folder,service,{})
    checks['active']=None; checks['attachments']=['other']
    with pytest.raises(ValueError,match='attachments not empty'):
        recovery.prove_and_restore(args,folder,service,{})
    checks['attachments']=[]; checks['scene']=True
    assert capture.load(state)==before
    assert recovery.prove_and_restore(args,folder,service,{})['status']=='clean-failed-capture'
    assert capture.load(state)==dict(before,ready=True)


def test_optional_four_episodes_preserve_smoke_quota_and_fallback(monkeypatch):
    from trueskate_ai.idm import timed_dataset
    called=[]
    def select(pts,labels,quota):
        called.append(quota)
        if sum(quota.values())==4:
            raise ValueError('cannot supply all requested lengths')
        return [(0,l) for l in quota]
    monkeypatch.setattr(timed_dataset,'select_episodes',select)
    assert len(campaign.choose_episodes([],{},smoke=True,clips_per_recording=4))==3
    assert called==[{600:1,300:1,120:1}]
    called.clear()
    assert len(campaign.choose_episodes([],{},smoke=False,remaining=5,clips_per_recording=4))==3
    assert called==[{600:1,300:1,120:2},{600:1,300:1,120:1}]
    called.clear()
    assert len(campaign.choose_episodes([],{},smoke=False,remaining=2,clips_per_recording=4))==2
    assert called==[{600:1,300:1}]


def test_four_clip_pending_reserves_only_remaining_after_three_clip_smoke(tmp_path,monkeypatch):
    out=tmp_path/'campaign'; (out/'r0').mkdir(parents=True)
    manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=8)]))
    rows=[dict(id=f'r{i}',park=PARK,skateboard=0,plan=f'{i}.json',park_reference='park.png') for i in range(4)]
    capture.save(out/'r0'/'capture.json',dict(status='captured'))
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:None)
    monkeypatch.setattr(campaign,'export_pending',lambda folder,*a:True if folder.name=='r0' else None)
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    attempted=[]
    def execute(cmd,check):
        folder=Path(cmd[cmd.index('--out')+1]); folder.mkdir()
        attempted.append(folder.name)
        capture.save(folder/'capture.json',dict(status='captured'))
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    def register(folder,entry,*,smoke,remaining,clips_per_recording):
        assert smoke and remaining==8 and clips_per_recording==4
        return dict(status='admitted',episodes=[1,2,3])
    monkeypatch.setattr(campaign,'register',register)
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=10,admission_only=False,
        clips_per_recording=4,pending_exports=4,phone_ip='phone',port='serial',tunnel_python='device-python',
        selector_profile='profile',selector_qualification='report',selector_state='state',rig_owner='owner',
        rsd=None,touch_anchors=False,frame_witnesses=False,marker_helper=None,
        runner=None,cleanup_python=None,attachment_directory=None)
    campaign.run(args)
    state=capture.load(out/'campaign.json')
    assert state['quota_progress'][0]['clips']==3
    assert attempted==['r1','r2']
    assert [r['reserved_clips'] for r in state['pending_exports']]==[4,1]


def test_incomplete_independent_smoke_keeps_partial_until_new_full_smoke(tmp_path,monkeypatch):
    out=tmp_path/'campaign'; out.mkdir()
    manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=8)]))
    rows=[dict(id=f'r{i}',park=PARK,skateboard=0,plan=f'{i}.json',park_reference='park.png') for i in range(5)]
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:None)
    monkeypatch.setattr(campaign,'export_pending',lambda folder,*a:folder.name!='r0')
    monkeypatch.setattr(campaign,'smoke_source_binding',lambda folder:{'clock':folder.name})
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    monkeypatch.setattr(campaign,'choose_episodes',lambda *args,**kw:[[15,300],[400,120]])
    attempted=[]; registered=[]
    def execute(cmd,check):
        folder=Path(cmd[cmd.index('--out')+1]); folder.mkdir()
        attempted.append(folder.name)
        capture.save(folder/'capture.json',dict(status='captured'))
        capture.save(folder/'clock-evidence.json',dict(status='withheld' if folder.name=='r0' else 'passed'))
        capture.save(folder/'native_pts.json',[]); capture.save(folder/'labels.json',{})
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    def register(folder,entry,*,smoke,remaining):
        registered.append((entry['id'],smoke,remaining))
        if entry['id']=='r1' and smoke:
            raise campaign.InsufficientSmokeCoverage('no 600')
        return dict(status='admitted',episodes=[1,2] if entry['id']=='r1' else [1,2,3][:remaining])
    monkeypatch.setattr(campaign,'register',register)
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=2,admission_only=False,
        smoke_attempts=3,receiver=['local'],phone_ip='phone',port='serial',tunnel_python='device-python',
        selector_profile='profile',selector_qualification='report',selector_state='state',rig_owner='owner',
        rsd=None,touch_anchors=False,frame_witnesses=False,marker_helper=None,
        runner=None,cleanup_python=None,attachment_directory=None)
    campaign.run(args)
    state=capture.load(out/'campaign.json')
    assert attempted==['r0','r1'] and registered==[('r1',True,8)]
    assert 'quota_progress' not in state and not any(v=='admitted' for v in state['recordings'].values())
    assert state['incomplete_smoke']['r1']['eligible_episodes']==[[15,300],[400,120]]
    campaign.run(args)
    state=capture.load(out/'campaign.json')
    assert attempted==['r0','r1','r2','r3']
    assert registered==[('r1',True,8),('r2',True,8),('r1',False,5),('r3',False,3)]
    assert state['recordings']['r0']=='incomplete smoke; quality evidence only'
    assert state['recordings']['r1']=='admitted'
    assert state['quota_progress'][0]['clips']==8
    # A resumed process rechecks evidence and reconstructs the same quota,
    # never actuating any of those five IDs a second time.
    campaign.run(args)
    assert attempted==['r0','r1','r2','r3']
    assert capture.load(out/'campaign.json')['quota_progress'][0]['clips']==8


def test_incomplete_smoke_attempt_cap_survives_resume(tmp_path,monkeypatch):
    out=tmp_path/'campaign'; out.mkdir()
    manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=8)]))
    rows=[dict(id=f'r{i}',park=PARK,skateboard=0,plan=f'{i}.json',park_reference='park.png') for i in range(4)]
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:None)
    monkeypatch.setattr(campaign,'export_pending',lambda *a:False)
    monkeypatch.setattr(campaign,'smoke_source_binding',lambda folder:{'clock':folder.name})
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    attempted=[]
    def execute(cmd,check):
        folder=Path(cmd[cmd.index('--out')+1]); folder.mkdir(); attempted.append(folder.name)
        capture.save(folder/'capture.json',dict(status='captured'))
        capture.save(folder/'clock-evidence.json',dict(status='withheld'))
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=10,admission_only=False,
        smoke_attempts=2,receiver=['local'],phone_ip='phone',port='serial',tunnel_python='device-python',
        selector_profile='profile',selector_qualification='report',selector_state='state',rig_owner='owner',
        rsd=None,touch_anchors=False,frame_witnesses=False,marker_helper=None,
        runner=None,cleanup_python=None,attachment_directory=None)
    campaign.run(args); campaign.run(args)
    assert attempted==['r0','r1']
    assert len(capture.load(out/'campaign.json')['incomplete_smoke'])==2


def test_incomplete_preflight_is_preserved_and_never_calls_retry_tool(tmp_path,monkeypatch):
    out=tmp_path/'campaign'; folder=out/'r0'; folder.mkdir(parents=True)
    (folder/'unknown-menu.png').write_bytes(b'preserve this raw evidence')
    manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=9)]))
    rows=[dict(id=f'r{i}',park=PARK,skateboard=0,plan=f'{i}.json',park_reference='park.png') for i in range(2)]
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**k:pytest.fail('incomplete selection cannot start recovery or next acquisition'))
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,retry_clean_faults=2,admission_only=False)
    with pytest.raises(RuntimeError,match='incomplete preflight; preserve evidence'):
        campaign.run(args)
    assert (folder/'unknown-menu.png').read_bytes()==b'preserve this raw evidence'
    assert not (out/'r1').exists()
    state=capture.load(out/'campaign.json')
    assert state['recordings']['r0'].startswith('incomplete preflight')
    assert state['capture_failures']=={}


def test_reconsidered_same_raw_smoke_promotes_later_already_evaluated_rows(tmp_path,monkeypatch):
    out=tmp_path/'campaign';out.mkdir();manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=5)]))
    rows=[dict(id=f'r{i}',park=PARK,skateboard=0) for i in range(3)]
    for row in rows[:2]:
        folder=out/row['id'];folder.mkdir();capture.save(folder/'capture.json',dict(status='captured'))
    state=dict(manifest_sha256=capture.file_hash(manifest),recordings={'r0':'same-raw independent three-length smoke eligible',
         'r1':'independently evaluated; awaiting three-length smoke'},smoke_attempts_cap=6,
         incomplete_smoke={'r1':dict(source_sha256={'clock':'r1'},eligible_episodes=[[0,120],[120,300]])})
    capture.save(out/'campaign.json',state)
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'export_pending',lambda *a:True)
    monkeypatch.setattr(campaign,'smoke_source_binding',lambda folder:{'clock':folder.name})
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**kw:pytest.fail('previous evidence was actuated again'))
    admitted=[]
    def register(folder,entry,*,smoke,remaining):
        admitted.append((entry['id'],smoke,remaining))
        return dict(status='admitted',episodes=[1,2,3] if smoke else [1,2])
    monkeypatch.setattr(campaign,'register',register)
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=10,admission_only=True)
    campaign.run(args)
    assert admitted==[('r0',True,5),('r1',False,2)]
    state=capture.load(out/'campaign.json')
    assert state['quota_progress'][0]['clips']==5 and state['recordings']['r1']=='admitted'
    campaign.run(args)
    assert admitted==[('r0',True,5),('r1',False,2),('r0',True,5),('r1',False,2)]


def test_repeat_short_flag_does_not_change_initial_or_deferred_smoke_choice(monkeypatch):
    from trueskate_ai.idm import timed_dataset
    normal=[]; repeated=[]
    monkeypatch.setattr(timed_dataset,'select_episodes',lambda pts,labels,q:normal.append(q) or [[0,120],[120,300],[420,600]])
    monkeypatch.setattr(timed_dataset,'select_episode_options',lambda pts,labels,options:repeated.append(options) or [[0,120],[120,120]])
    assert len(campaign.choose_episodes([],{},smoke=True,clips_per_recording=4,repeat_short_windows=True))==3
    assert normal==[{600:1,300:1,120:1}] and not repeated
    campaign.choose_episodes([],{},smoke=False,remaining=2,clips_per_recording=4,repeat_short_windows=True)
    assert repeated and max(sum(q.values()) for q in repeated[0])==2
    assert {600:1} in repeated[0] and {120:2} in repeated[0]
    assert repeated[0].index({600:1})<repeated[0].index({120:2})


@pytest.mark.parametrize('case',['exact-menu','unknown-overlay','extra-presses'])
def test_retry_reset_uses_exact_header_close_and_bounded_short_presses(tmp_path,monkeypatch,case):
    import base64
    out=tmp_path/'recovery';out.mkdir();folder=tmp_path/'failed';folder.mkdir()
    lease=tmp_path/'lease';lease.write_text('owner');state=tmp_path/'state'
    before=dict(schema='xr2-fixed-state-v1',profile_sha256='profile',ready=False,park=PARK,skateboard=0)
    capture.save(state,before)
    args=SimpleNamespace(out=out,phone_ip='phone',rig_owner='owner',pause_file=tmp_path/'PAUSE',
        selector_profile='profile',selector_state=state,park=PARK,skateboard=0)
    for name,value in [('LEASE',lease),('profile_digest',lambda _:'profile'),('board_probe',lambda *a:None),
                       ('wda_session_id',lambda *a:'owned'),('read_profile',lambda *a:dict(tap_wait=0))]:
        monkeypatch.setattr(recovery,name,value)
    monkeypatch.setattr(recovery.time,'sleep',lambda _:None)
    current=[b'menu' if case=='exact-menu' else b'unknown' if case=='unknown-overlay' else b'wrong']
    actions=[]
    monkeypatch.setattr(recovery,'is_reset_menu',lambda p:p.read_bytes()==b'menu')
    def verify(path,**kw):
        if path.read_bytes() in (b'menu',b'unknown'):raise ValueError('overlay')
    monkeypatch.setattr(recovery,'verify_gameplay',verify)
    def scene(path,*a,**kw):
        if path.read_bytes()!=b'exact':raise ValueError('different waypoint')
        return dict(park=PARK,slot=0)
    monkeypatch.setattr(recovery,'validate_scene',scene)
    def http(url,payload=None,**kw):
        if url.endswith('/wda/tap'):
            assert current[0]==b'menu' and payload==dict(x=26,y=40)
            actions.append('close');current[0]=b'wrong';return dict(value=None)
        if url.endswith('/wda/touchAndHold'):
            assert current[0]==b'wrong' and payload==dict(x=207,y=50,duration=.05)
            actions.append('short-press')
            if case=='exact-menu' or actions.count('short-press')==3:current[0]=b'exact'
            return dict(value=None)
        vals={'locked':False,'video':None,'activeAppInfo':{'bundleId':recovery.GAME},
              'screenshot':base64.b64encode(current[0]).decode(),'rect':dict(width=414,height=896)}
        return dict(value=vals[url.rsplit('/',1)[-1]])
    monkeypatch.setattr(recovery,'http',http)
    service=lambda *a:dict(remaining_uuids=[])
    if case=='unknown-overlay':
        with pytest.raises(ValueError,match='overlay'):recovery.prove_and_restore(args,folder,service,{})
        assert not actions and capture.load(state)==before
    else:
        assert recovery.prove_and_restore(args,folder,service,{})['status']=='clean-failed-capture'
        assert actions==(['close','short-press'] if case=='exact-menu' else ['short-press']*3)


@pytest.mark.parametrize('have_spare',[True,False])
def test_cross_cell_pending_revisits_earlier_deficit_and_keeps_later_raw(tmp_path,monkeypatch,have_spare):
    import qualify_composite_pilot_smoke as composite
    out=tmp_path/'campaign';out.mkdir();manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=20),dict(park=PARK,skateboard=1,clips=20)]))
    plan=tmp_path/'continuous.json';capture.save(plan,dict(timing_profile=campaign.CONTINUOUS_PROFILE))
    rows=[dict(id=rid,park=PARK,skateboard=slot,plan=str(plan),park_reference='park.png')
          for rid,slot in [('first',0),('spare',0),('later',1),('later-spare',1)] if have_spare or rid!='spare']
    state=dict(manifest_sha256=capture.file_hash(manifest),recordings={},
        composite_smoke=dict(clips=0,recordings=[]),clips_per_recording=4,continuous_clips_per_recording=12,
        continuous_overlap_selection=dict(strides=[60,30,15],cap=20,historical_ids=[]))
    capture.save(out/'campaign.json',state)
    monkeypatch.setattr(composite,'validate_composite',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:None)
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    actual={};attempted=[];admitted=[]
    monkeypatch.setattr(campaign,'export_pending',lambda folder,*a:True if folder.name in actual else None)
    def execute(cmd,check):
        folder=Path(cmd[cmd.index('--out')+1]);folder.mkdir();attempted.append(folder.name)
        capture.save(folder/'capture.json',dict(status='captured'))
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    def register(folder,entry,*,smoke,remaining,**kw):
        assert not smoke and kw['clips_per_recording']==20 and kw['overlap_strides']==[60,30,15]
        count=min(actual[entry['id']],remaining);admitted.append((entry['id'],count))
        return dict(status='admitted',episodes=[[i*15,120] for i in range(count)])
    monkeypatch.setattr(campaign,'register',register)
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=1,admission_only=False,
        pending_exports=2,pending_cross_cell=True,receiver=None,phone_ip='phone',port='serial',tunnel_python='device-python',
        selector_profile='profile',selector_qualification='report',selector_state='state',rig_owner='owner',
        rsd=None,touch_anchors=False,frame_witnesses=False,marker_helper=None,
        runner=None,cleanup_python=None,attachment_directory=None)
    def pending():
        return [(r['id'],r['reserved_clips']) for r in capture.load(out/'campaign.json')['pending_exports']]
    campaign.run(args)
    assert attempted==['first'] and pending()==[('first',20)]
    campaign.run(args)
    assert attempted==['first','later'] and pending()==[('first',20),('later',20)]
    actual.update(first=12,later=20)
    campaign.run(args)
    if not have_spare:
        assert attempted==['first','later'] and pending()==[('later',20)] and admitted==[('first',12)]
        assert [q['clips'] for q in capture.load(out/'campaign.json')['quota_progress']]==[12,0]
        return
    assert attempted==['first','later','spare']
    assert pending()==[('spare',8),('later',20)] and admitted==[('first',12)]
    actual['spare']=8
    campaign.run(args)
    assert admitted==[('first',12),('first',12),('spare',8),('later',20)]
    assert attempted==['first','later','spare'] and not pending()
    final=capture.load(out/'campaign.json')
    assert [q['clips'] for q in final['quota_progress']]==[20,20]


def test_worker_pack_main_waits_for_receipt_and_does_not_reregister(tmp_path,monkeypatch):
    import qualify_composite_pilot_smoke as composite
    import campaign_worker_registration as worker
    out=tmp_path/'campaign';out.mkdir();manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=3)]))
    row=dict(id='first',park=PARK,skateboard=0,plan='plan.json',park_reference='park.png')
    capture.save(out/'campaign.json',dict(manifest_sha256=capture.file_hash(manifest),recordings={},
        composite_smoke=dict(clips=0,recordings=[])))
    monkeypatch.setattr(composite,'validate_composite',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'read_campaign',lambda _: [row])
    monkeypatch.setattr(campaign,'export_pending',lambda *a:True)
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:None)
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    attempted=[]
    def execute(cmd,check):
        folder=Path(cmd[cmd.index('--out')+1]);folder.mkdir();attempted.append(folder.name)
        capture.save(folder/'capture.json',dict(status='captured'))
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    monkeypatch.setattr(campaign,'register',lambda *a,**kw:pytest.fail('main must wait for ordinary worker receipt'))
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=1,admission_only=False,
        pending_exports=2,pending_worker_pack=True,pending_cross_cell=True,receiver=None,
        phone_ip='phone',port='serial',tunnel_python='device-python',selector_profile='profile',
        selector_qualification='report',selector_state='state',rig_owner='owner',rsd=None,touch_anchors=False,
        frame_witnesses=False,marker_helper=None,runner=None,cleanup_python=None,attachment_directory=None)
    campaign.run(args)
    assert attempted==['first'] and capture.load(out/'campaign.json')['pending_exports'][0]['reserved_clips']==3
    capture.save(out/'first'/worker.RECEIPT,dict(status='admitted'))
    consumed=[]
    monkeypatch.setattr(worker,'consume',lambda *a,**kw:consumed.append(kw) or dict(status='admitted',episodes=[[0,120],[120,300],[420,600]]))
    campaign.run(args)
    state=capture.load(out/'campaign.json')
    assert len(consumed)==1 and consumed[0]['remaining']==3 and state['quota_progress'][0]['clips']==3
    assert attempted==['first'] and state['pending_exports']==[]


def test_reconciles_only_exact_historical_empty_pending_not_genuine_worker_admission(tmp_path,monkeypatch):
    import campaign_admitted_resume as memo
    root=tmp_path/'run';root.mkdir();manifest=tmp_path/'manifest.json';manifest.write_text('{}')
    plan=tmp_path/'plan.json';plan.write_text('{}')
    rows=[dict(id=n,plan=str(plan)) for n in ('old-empty','genuine')]
    for row in rows:
        folder=root/row['id'];folder.mkdir();capture.save(folder/'clock-evidence.json',dict(status='passed'))
    capture.save(root/'genuine'/'admission.json',dict(status='admitted'))
    migration=dict(insertion_mode='continuous-before-unused-v1',audit_dir='manifest-migrations/proven',
         old_attempts_sha256='a',old_manifest_sha256='b',new_manifest_sha256='c')
    old=dict(status='no admitted episodes',source_plan_sha256=capture.file_hash(plan),source_sha256={'clock':'exact'})
    monkeypatch.setattr(memo,'_migration_attempts',lambda *a:(migration,{'old-empty':old},dict(recordings={'old-empty':'no admitted episodes'})))
    monkeypatch.setattr(campaign,'smoke_source_binding',lambda _: {'clock':'exact'})
    reservations=[dict(id='old-empty',park=PARK,skateboard=1,reserved_clips=4),
                  dict(id='genuine',park=PARK,skateboard=2,reserved_clips=12)]
    state=dict(recordings={r['id']:'awaiting ordered independent admission' for r in reservations},
        pending_exports=reservations.copy(),manifest_migrations=[migration],quota_progress=[dict(park=PARK,skateboard=0,clips=11)],
        capture_failures={'old-fault':{'proof_sha256':'retained'}},retry_clean_faults=2)
    repairs=campaign.reconcile_historical_empty_pending(root,rows,state,manifest)
    assert len(repairs)==1 and repairs[0]['id']=='old-empty'
    assert state['recordings']=={'old-empty':'no admitted episodes','genuine':'awaiting ordered independent admission'}
    assert state['pending_exports']==[reservations[1]] and state['quota_progress'][0]['clips']==11
    assert state['capture_failures']=={'old-fault':{'proof_sha256':'retained'}}
    assert campaign.reconcile_historical_empty_pending(root,rows,state,manifest)==[]
    state['recordings']['old-empty']='awaiting ordered independent admission';state['pending_exports'].insert(0,reservations[0])
    monkeypatch.setattr(campaign,'smoke_source_binding',lambda _: {'clock':'tampered'})
    with pytest.raises(ValueError,match='repair evidence differs'):
        campaign.reconcile_historical_empty_pending(root,rows,state,manifest)


def test_worker_pack_does_not_queue_historical_finalized_positive_empty(tmp_path,monkeypatch):
    import qualify_composite_pilot_smoke as composite
    import campaign_worker_registration as worker
    out=tmp_path/'campaign';out.mkdir();manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=3)]))
    rows=[dict(id=rid,park=PARK,skateboard=0,plan='plan.json',park_reference='park.png') for rid in ('old-empty','genuine')]
    for row in rows:
        folder=out/row['id'];folder.mkdir();capture.save(folder/'capture.json',dict(status='captured'))
    capture.save(out/'genuine'/worker.RECEIPT,dict(status='admitted'))
    capture.save(out/'campaign.json',dict(manifest_sha256=capture.file_hash(manifest),
        recordings={'old-empty':'no admitted episodes','genuine':'awaiting ordered independent admission'},
        pending_exports=[dict(id='genuine',park=PARK,skateboard=0,reserved_clips=3)],
        composite_smoke=dict(clips=0,recordings=[])))
    monkeypatch.setattr(composite,'validate_composite',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'export_pending',lambda *a:True)
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**kw:pytest.fail('no physical retry'))
    checked=[]
    def register(folder,entry,**kwargs):
        checked.append(entry['id']);assert entry['id']=='old-empty'
        return dict(status='no admitted episodes')
    monkeypatch.setattr(campaign,'register',register)
    monkeypatch.setattr(worker,'consume',lambda *a,**kw:None if a[3]['id']=='old-empty' else dict(status='admitted',episodes=[[0,120],[120,300],[420,600]]))
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=1,admission_only=True,
        pending_exports=2,pending_worker_pack=True,pending_cross_cell=True,receiver=None)
    campaign.run(args)
    state=capture.load(out/'campaign.json')
    assert checked==['old-empty'] and state['quota_progress'][0]['clips']==3
    assert state['recordings']=={'old-empty':'no admitted episodes','genuine':'admitted'} and state['pending_exports']==[]


@pytest.mark.parametrize('backlog',[2,24])
def test_deferred_native_reserves_known_raw_and_passes_only_one_previous_attachment(tmp_path,monkeypatch,backlog):
    import qualify_composite_pilot_smoke as composite
    out=tmp_path/'campaign';out.mkdir();manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=3),dict(park=PARK,skateboard=1,clips=3),dict(park=PARK,skateboard=2,clips=3)]))
    rows=[dict(id=f'r{i}',park=PARK,skateboard=i,plan='plan.json',park_reference='park.png') for i in range(3)]
    capture.save(out/'campaign.json',dict(manifest_sha256=capture.file_hash(manifest),recordings={},
        composite_smoke=dict(clips=0,recordings=[])))
    monkeypatch.setattr(composite,'validate_composite',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:Path('qualified'))
    monkeypatch.setattr(campaign,'capture_plan',lambda *a,**kw:None)
    monkeypatch.setattr(capture,'validate_raw_acquisition',lambda folder:capture.load(folder/'raw-acquisition.json'),raising=False)
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    monkeypatch.setattr(campaign,'register',lambda *a,**kw:pytest.fail('native pending is not an admission'))
    attempts=[]
    def execute(cmd,check):
        folder=Path(cmd[cmd.index('--out')+1]);folder.mkdir()
        capture.save(folder/'raw-acquisition.json',dict(uuid=folder.name,status='stopped'))
        attempts.append(cmd)
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=1,admission_only=False,
        pending_exports=backlog,pending_cross_cell=True,defer_native_export=True,receiver=None,
        phone_ip='phone',port='serial',tunnel_python='device-python',selector_profile='profile',
        selector_qualification='report',selector_state='state',rig_owner='owner',rsd=None,touch_anchors=True,
        frame_witnesses=False,marker_helper='helper',runner=None,cleanup_python=None,attachment_directory='Attachments')
    campaign.run(args);campaign.run(args);campaign.run(args)
    assert len(attempts)==2 and '--defer-native-export' in attempts[0]
    assert '--previous-raw-acquisition' not in attempts[0]
    assert Path(attempts[1][attempts[1].index('--previous-raw-acquisition')+1])==out/'r0'
    pending=capture.load(out/'campaign.json')['pending_exports']
    assert [r['id'] for r in pending]==['r0','r1']
    assert not (out/'r2').exists()
    if backlog>2:
        # One native UUID finalized, but no clock proof yet: actual raw
        # backlog no longer blocks the next physical cell.
        capture.save(out/'r0'/'capture.json',dict(status='captured'))
        monkeypatch.setattr(campaign,'export_pending',lambda *a:None)
        campaign.run(args)
        assert len(attempts)==3 and Path(attempts[-1][attempts[-1].index('--previous-raw-acquisition')+1])==out/'r1'
        assert [r['id'] for r in capture.load(out/'campaign.json')['pending_exports']]==['r0','r1','r2']


@pytest.mark.parametrize('finalized',[True,False])
def test_native_capacity_wait_takes_once_a_stopped_movie_is_finalized(tmp_path,monkeypatch,finalized):
    import qualify_composite_pilot_smoke as composite
    out=tmp_path/'campaign';out.mkdir();manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=i,clips=3) for i in range(3)]))
    rows=[dict(id=f'r{i}',park=PARK,skateboard=i,plan='plan.json',park_reference='park.png') for i in range(3)]
    capture.save(out/'campaign.json',dict(manifest_sha256=capture.file_hash(manifest),recordings={},
        composite_smoke=dict(clips=0,recordings=[])))
    monkeypatch.setattr(composite,'validate_composite',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:Path('qualified'))
    monkeypatch.setattr(campaign,'capture_plan',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'export_pending',lambda *a:None)
    monkeypatch.setattr(capture,'validate_raw_acquisition',lambda folder:capture.load(folder/'raw-acquisition.json'),raising=False)
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    monkeypatch.setattr(campaign,'register',lambda *a,**kw:pytest.fail('native pending is not an admission'))
    attempts=[]
    def execute(cmd,check):
        folder=Path(cmd[cmd.index('--out')+1]);folder.mkdir()
        capture.save(folder/'raw-acquisition.json',dict(uuid=folder.name,status='stopped'))
        attempts.append(cmd)
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=1,admission_only=False,
        pending_exports=24,pending_cross_cell=True,defer_native_export=True,receiver=None,
        phone_ip='phone',port='serial',tunnel_python='device-python',selector_profile='profile',
        selector_qualification='report',selector_state='state',rig_owner='owner',rsd=None,touch_anchors=True,
        frame_witnesses=False,marker_helper='helper',runner=None,cleanup_python=None,attachment_directory='Attachments')
    campaign.run(args);campaign.run(args)
    assert len(attempts)==2
    clock=[1000.];sleeps=[]
    monkeypatch.setattr(campaign.time,'time',lambda:clock[0])
    def sleep(_):
        sleeps.append(1);clock[0]+=1
        if finalized and len(sleeps)==3:capture.save(out/'r0'/'capture.json',dict(status='captured'))
    monkeypatch.setattr(campaign.time,'sleep',sleep)
    args.native_capacity_wait_until=1010.
    campaign.run(args)
    if finalized:
        # One callback: waited for the native worker, then took the next row.
        assert len(sleeps)==3 and len(attempts)==3
        assert Path(attempts[-1][attempts[-1].index('--previous-raw-acquisition')+1])==out/'r1'
    else:
        # Bounded by the physical cutoff; still never a third stopped attachment.
        assert len(sleeps)==10 and len(attempts)==2 and not (out/'r2').exists()


def test_exhausted_cell_continues_later_and_fresh_spare_can_fill_earlier(tmp_path,monkeypatch):
    import qualify_composite_pilot_smoke as composite
    out=tmp_path/'campaign';out.mkdir();manifest=tmp_path/'manifest.json'
    goals=[dict(park=PARK,skateboard=0,clips=3),dict(park=PARK,skateboard=1,clips=3)]
    capture.save(manifest,dict(quotas=goals))
    rows=[dict(id='old-empty',park=PARK,skateboard=0,plan='old.json',park_reference='park.png'),
          dict(id='later',park=PARK,skateboard=1,plan='later.json',park_reference='park.png')]
    (out/'old-empty').mkdir();capture.save(out/'old-empty'/'capture.json',dict(status='captured'))
    capture.save(out/'campaign.json',dict(manifest_sha256=capture.file_hash(manifest),
        recordings={'old-empty':'withheld independent timing evidence'},composite_smoke=dict(clips=0,recordings=[])))
    monkeypatch.setattr(composite,'validate_composite',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'export_pending',lambda folder,*a:folder.name!='old-empty')
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:None)
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    attempted=[]
    def execute(cmd,check):
        folder=Path(cmd[cmd.index('--out')+1]);folder.mkdir();attempted.append(folder.name)
        capture.save(folder/'capture.json',dict(status='captured'))
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    monkeypatch.setattr(campaign,'register',lambda *a,**kw:dict(status='admitted',episodes=[[0,120],[120,300],[420,600]]))
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=1,admission_only=False,
        defer_exhausted_cells=True,pending_exports=2,pending_cross_cell=True,receiver=None,
        phone_ip='phone',port='serial',tunnel_python='device-python',selector_profile='profile',
        selector_qualification='report',selector_state='state',rig_owner='owner',rsd=None,touch_anchors=False,
        frame_witnesses=False,marker_helper=None,runner=None,cleanup_python=None,attachment_directory=None)
    campaign.run(args)
    state=capture.load(out/'campaign.json')
    assert attempted==['later'] and [q['clips'] for q in state['quota_progress']]==[0,3]
    assert state['deferred_cells']==[dict(park=PARK,skateboard=0,actual_clips=0,reserved_clips=0,target_clips=3,
                                          exhausted_source_ids=['old-empty'])]
    # A subsequent audited manifest extension adds a fresh source to the
    # earlier cell. Its existing later actual admission remains untouched.
    rows.insert(1,dict(id='fresh',park=PARK,skateboard=0,plan='fresh.json',park_reference='park.png'))
    capture.save(manifest,dict(quotas=goals,new_version=True));state['manifest_sha256']=capture.file_hash(manifest)
    capture.save(out/'campaign.json',state)
    campaign.run(args)
    state=capture.load(out/'campaign.json')
    assert attempted==['later','fresh'] and [q['clips'] for q in state['quota_progress']]==[3,3]
    assert state['deferred_cells']==[] and state['recordings']['later']=='admitted'


def test_later_cell_ready_proof_admits_even_if_earlier_pending_has_fresh_spare(tmp_path,monkeypatch):
    import qualify_composite_pilot_smoke as composite
    out=tmp_path/'campaign';out.mkdir();manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=5),dict(park=PARK,skateboard=1,clips=3)]))
    rows=[dict(id=rid,park=PARK,skateboard=slot,plan='plan.json',park_reference='park.png')
          for rid,slot in [('early',0),('spare',0),('later',1)]]
    for rid in ('early','later'):
        folder=out/rid;folder.mkdir();capture.save(folder/'capture.json',dict(status='captured'))
    capture.save(out/'campaign.json',dict(manifest_sha256=capture.file_hash(manifest),
        recordings={rid:'awaiting ordered independent admission' for rid in ('early','later')},
        pending_exports=[dict(id='early',park=PARK,skateboard=0,reserved_clips=3),
                         dict(id='later',park=PARK,skateboard=1,reserved_clips=3)],
        composite_smoke=dict(clips=0,recordings=[])))
    monkeypatch.setattr(composite,'validate_composite',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'export_pending',lambda folder,*a:True if folder.name=='later' else None)
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**kw:pytest.fail('admission-only must not start fresh spare'))
    checked=[]
    def register(folder,entry,**kw):
        checked.append(entry['id']);return dict(status='admitted',episodes=[[0,120],[120,300],[420,600]])
    monkeypatch.setattr(campaign,'register',register)
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=1,admission_only=True,
        defer_exhausted_cells=True,pending_exports=2,pending_cross_cell=True,receiver=None)
    campaign.run(args)
    state=capture.load(out/'campaign.json')
    assert checked==['later'] and [q['clips'] for q in state['quota_progress']]==[0,3]
    assert [r['id'] for r in state['pending_exports']]==['early'] and not (out/'spare').exists()


@pytest.mark.parametrize('lost_previous_reservation',[False,True])
def test_later_worker_receipt_stays_reserved_until_actual_admission(tmp_path,monkeypatch,lost_previous_reservation):
    import qualify_composite_pilot_smoke as composite
    import campaign_worker_registration as worker
    out=tmp_path/'campaign';out.mkdir();manifest=tmp_path/'manifest.json';plan=tmp_path/'plan.json'
    capture.save(manifest,dict(quotas=[dict(park=PARK,skateboard=0,clips=20),dict(park=PARK,skateboard=1,clips=20)]))
    capture.save(plan,dict(timing_profile=campaign.CONTINUOUS_PROFILE))
    rows=[dict(id=rid,park=PARK,skateboard=slot,plan=str(plan),park_reference='park.png')
          for rid,slot in [('early',0),('later',1)]]
    folder=out/'later';folder.mkdir();capture.save(folder/'capture.json',dict(status='captured'))
    capture.save(folder/'worker-registration.json',{})
    ledger=out/'campaign.json'
    capture.save(ledger,dict(manifest_sha256=capture.file_hash(manifest),
        recordings={'later':'awaiting ordered independent admission'},
        pending_exports=[dict(id='later',park=PARK,skateboard=1,reserved_clips=20)],
        continuous_clips_per_recording=12,continuous_overlap_selection=dict(strides=[60,30,15],cap=20,historical_ids=[]),
        composite_smoke=dict(clips=0,recordings=[])))
    monkeypatch.setattr(composite,'validate_composite',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'export_pending',lambda *a:True)
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:Path('qualified'))
    monkeypatch.setattr(campaign,'capture_plan',lambda *a,**kw:None)
    monkeypatch.setattr(capture,'validate_raw_acquisition',lambda folder:capture.load(folder/'raw-acquisition.json'))
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    monkeypatch.setattr(campaign,'register',lambda *a,**kw:pytest.fail('ready worker receipt should not need repacking'))
    attempted=[]
    def execute(cmd,check):
        folder=Path(cmd[cmd.index('--out')+1]);folder.mkdir();attempted.append(folder.name)
        capture.save(folder/'raw-acquisition.json',dict(uuid=folder.name,status='stopped'))
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    def interrupt_consume(*a,**kw):
        state=capture.load(ledger)
        assert [r['id'] for r in state['pending_exports']]==['early','later']
        assert state['recordings']['later']=='awaiting ordered independent admission'
        raise RuntimeError('simulated interruption during worker receipt verification')
    monkeypatch.setattr(worker,'consume',interrupt_consume)
    args=SimpleNamespace(out=out,manifest=manifest,minutes=100,max_captures=1,admission_only=False,
        pending_exports=24,pending_cross_cell=True,defer_native_export=True,pending_worker_pack=True,
        defer_exhausted_cells=True,receiver=None,phone_ip='phone',port='serial',tunnel_python='device-python',
        selector_profile='profile',selector_qualification='report',selector_state='state',rig_owner='owner',
        rsd=None,touch_anchors=True,frame_witnesses=False,marker_helper='helper',runner=None,
        cleanup_python=None,attachment_directory='Attachments')
    with pytest.raises(RuntimeError,match='simulated interruption'):
        campaign.run(args)
    state=capture.load(ledger)
    assert attempted==['early'] and [r['id'] for r in state['pending_exports']]==['early','later']
    if lost_previous_reservation:
        # Older runners could persist precisely this intermediate state.
        # The completed named raw + worker receipt remains independently
        # consumable, without another physical execution.
        state['pending_exports'].pop();capture.save(ledger,state)
    monkeypatch.setattr(worker,'consume',lambda *a,**kw:dict(status='admitted',
        episodes=[[60*i,120] for i in range(20)],episode_selection=dict(stride_frames=60)))
    args.admission_only=True
    campaign.run(args)
    state=capture.load(ledger)
    assert attempted==['early'] and [r['id'] for r in state['pending_exports']]==['early']
    assert state['recordings']['later']=='admitted' and [q['clips'] for q in state['quota_progress']]==[0,20]


def test_deferred_failed_capture_accepts_only_exact_finalized_prior_sibling(tmp_path,monkeypatch):
    import finalize_deferred_native as finalizer
    folder=tmp_path/'failed';folder.mkdir()
    prior=tmp_path/'prior';prior.mkdir()
    uid,old=(str(uuid.uuid4()).upper() for _ in range(2))
    directory='tmp/Attachments';owner='owner'
    receipt=dict(recording_uuid=old,rig_owner=owner,attachment_directory=directory)
    baseline=dict(locations=[directory],remaining_uuids=[old])
    cleanup=dict(baseline,asked=1)
    export=dict(sha256='native hash')
    capture.save(folder/'start-intent.json',dict(attachment_directory=directory))
    capture.save(folder/'attachments-at-start.json',baseline)
    capture.save(folder/'cleanup-intent.json',dict(uuid=uid,directory=directory,sha256=export['sha256']))
    capture.save(prior/'raw-acquisition.json',receipt)
    capture.save(prior/'native-finalization.json',dict(recording_uuid=old))
    capture.save(prior/'cleanup.json',dict(remaining_uuids=[]))
    monkeypatch.setattr(recovery,'validate_raw_acquisition',lambda p:capture.load(p/'raw-acquisition.json'))
    monkeypatch.setattr(recovery,'previous_cleanup_verified',lambda *a:True)
    monkeypatch.setattr(finalizer,'verify_deferred_finalization',lambda p:capture.load(p/'native-finalization.json'))
    def check(**kwargs):
        return recovery.deferred_failure_predecessor(folder,uid,export,baseline,cleanup,
                                     rig_owner=kwargs.get('owner',owner),attachment_directory=directory)
    assert check()==dict(folder='prior',recording_uuid=old,raw_sha256=capture.file_hash(prior/'raw-acquisition.json'),
                         finalization_sha256=capture.file_hash(prior/'native-finalization.json'))
    with pytest.raises(ValueError,match='final cleanup'):
        check(owner='other')
    capture.save(prior/'cleanup.json',dict(remaining_uuids=[str(uuid.uuid4())]))
    with pytest.raises(ValueError,match='final cleanup'):
        check()
    capture.save(prior/'cleanup.json',dict(remaining_uuids=[]))
    cleanup['remaining_uuids']=[uid]
    with pytest.raises(ValueError,match='sole predecessor'):
        check()
    cleanup['remaining_uuids']=[old]
    capture.save(folder/'attachments-at-start.json',dict(locations=[directory],remaining_uuids=[]))
    with pytest.raises(ValueError,match='sole predecessor'):
        check()
    # The predecessor's own finalizer removed it before this recorder started.
    cleanup['remaining_uuids']=[]
    assert check()['recording_uuid']==old
    cleanup['remaining_uuids']=[str(uuid.uuid4()).upper()]
    with pytest.raises(ValueError,match='sole predecessor'):
        check()
    cleanup['remaining_uuids']=[old]
    capture.save(folder/'attachments-at-start.json',baseline)
    other=tmp_path/'duplicate';other.mkdir()
    capture.save(other/'raw-acquisition.json',receipt)
    with pytest.raises(ValueError,match='exactly one'):
        check()


def test_predecessor_wait_polls_only_pending_predecessor_and_is_bounded():
    now=[0.0];sleeps=[]
    def clock():return now[0]
    def sleep(s):sleeps.append(s);now[0]+=s
    calls=[]
    def pending_then_ok():
        calls.append(now[0])
        if len(calls)<3:raise recovery.PredecessorPending('deferred predecessor exact final cleanup not proven')
        return 'identity'
    assert recovery.wait_for_predecessor(pending_then_ok,60,clock=clock,sleep=sleep,poll=5)=='identity'
    assert len(calls)==3 and sleeps==[5,5]
    now[0]=0.0;sleeps.clear()
    def always_pending():raise recovery.PredecessorPending('pending')
    with pytest.raises(recovery.PredecessorPending):
        recovery.wait_for_predecessor(always_pending,12,clock=clock,sleep=sleep,poll=5)
    assert now[0]<=15
    other=[]
    def refused():other.append(1);raise ValueError('failed capture scene receipt differs')
    with pytest.raises(ValueError,match='scene receipt differs'):
        recovery.wait_for_predecessor(refused,300,clock=clock,sleep=sleep,poll=5)
    assert other==[1]
    def no_wait():raise recovery.PredecessorPending('pending')
    with pytest.raises(recovery.PredecessorPending):
        recovery.wait_for_predecessor(no_wait,0,clock=clock,sleep=sleep,poll=5)
    assert issubclass(recovery.PredecessorPending,ValueError)
