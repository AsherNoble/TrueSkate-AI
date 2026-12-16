import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import uuid

import pytest

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import collect_timed_pico_capture as capture


@pytest.fixture
def recorded(tmp_path):
    uid=str(uuid.uuid4())
    capture.save(tmp_path/'recording.json',dict(uuid=uid))
    return tmp_path,uid


def silence(*args,**kwargs):
    pass


@pytest.mark.parametrize('reply,reason',[
    ({'value':{'bundleId':capture.GAME}},None),
    ({'value':{'bundleId':'unrelated-app'}},'other-foreground'),
    ({'value':{}},'guard-read-failed'),
    (TimeoutError(),'guard-read-timeout'),
    (ConnectionRefusedError(),'guard-read-failed'),
])
def test_motion_guard_always_uses_one_bounded_read(tmp_path,monkeypatch,reply,reason):
    requests=[]
    def http(url,*,timeout):
        requests.append((url,timeout))
        if isinstance(reply,Exception):
            raise reply
        return reply
    monkeypatch.setattr(capture,'http',http)
    check=capture.motion_guard_failure
    pause=tmp_path/'PAUSE'
    assert check(pause,'phone',None,None)==reason
    assert check(pause,'phone',None,SimpleNamespace(poll=lambda:0))=='frame-witness-stopped'
    assert check(pause,'phone',[SimpleNamespace(exitcode=1)],None)=='screenshot-worker-failed'
    pause.touch()
    assert check(pause,'phone',None,None)=='operator-pause'
    assert requests==[('phone/wda/activeAppInfo',2)]


@pytest.mark.parametrize('elapsed,reply,reason',[
    (2., {'value':{'bundleId':capture.GAME}}, None),
    (2.001, {'value':{'bundleId':capture.GAME}}, 'guard-read-timeout'),
    (2.25, {'value':{'bundleId':'another-app'}}, 'other-foreground'),
    (2.25, {'value':{}}, 'guard-read-failed'),
    (2.25, ConnectionRefusedError(), 'guard-read-failed'),
    (2.25, TimeoutError(), 'guard-read-timeout'),
])
def test_ordinary_guard_times_the_whole_poll_once(monkeypatch,tmp_path,elapsed,reply,reason):
    now=[0.]
    requests=[]
    def request(url,*,timeout):
        requests.append((url,timeout))
        # Header and body reads each finish within the socket timeout.
        for _ in range(2):
            assert elapsed/2 < timeout
            now[0]+=elapsed/2
        if isinstance(reply,Exception):
            raise reply
        return reply
    monkeypatch.setattr(capture,'time',SimpleNamespace(monotonic=lambda:now[0]))
    monkeypatch.setattr(capture,'http',request)
    timing=capture.PollTiming()
    assert capture.motion_guard_failure(tmp_path/'PAUSE','phone',None,None,timing=timing)==reason
    assert requests==[('phone/wda/activeAppInfo',2)]
    assert timing.stats()==dict(polls=1,completed=int(reason is None),
        max_completed_ms=2000 if reason is None else 0,omitted_poll_times=0,
        poll_host_monotonic_s=[[0.,None if isinstance(reply,Exception) else elapsed]])


def test_v4_late_foreground_cancels_before_publishing_ordinary_poll_times(tmp_path,monkeypatch):
    monkeypatch.setenv('TRUESKATE_V4_GAME_RETURN','1')
    monkeypatch.delenv('TRUESKATE_WDA_FOREGROUND_TAKE',raising=False)
    unsafe=capture.threading.Event()
    port=SimpleNamespace(reset_input_buffer=silence)
    monkeypatch.setattr(capture,'board_port',lambda a:capture.nullcontext(port))
    monkeypatch.setattr(capture.sched.timed,'physical_step',lambda *a,**k:5000)
    now=[4.]
    monkeypatch.setattr(capture,'time',SimpleNamespace(monotonic=lambda:now[0],sleep=silence))
    requests=[]
    def http(self,url,*,timeout):
        requests.append((url,timeout))
        now[0]+= .125 if len(requests)==1 else 2.25
        return {'value':{'bundleId':capture.GAME}}
    log=tmp_path/'events.jsonl'
    def play(port,**kw):
        assert unsafe.wait(4)
        assert not log.exists()
        port.fileno()
    monkeypatch.setattr(capture.V4PollTiming,'request',http)
    monkeypatch.setattr(capture,'play',play)
    args=SimpleNamespace(pause_file=tmp_path/'PAUSE',out=tmp_path)
    plan=dict(gestures=[],duration_ms=4000,board_phase_us=0)
    with pytest.raises(RuntimeError,match='lost helper foreground'):
        capture.run_player(args,plan,'private-host',unsafe)
    assert requests==[('private-host/wda/activeAppInfo',2)]*2
    stop,stats=map(json.loads,log.read_text().splitlines())
    assert stop['event']=='motion-guard-stopped' and stop['reason']=='guard-read-timeout'
    assert isinstance(stats.pop('host_s'),float)
    assert stats==dict(event='foreground-read-counts',polls=2,completed=1,max_completed_ms=125,
                       poll_http_host_monotonic_s=[[None]*3,[None]*3],
                       poll_socket_host_monotonic_s=[[None]*2,[None]*2],
                       poll_tcp_counters=[None,None],
                       poll_host_monotonic_s=[[4.,4.125],[4.125,6.375]],omitted_poll_times=0)
    assert 'private-host' not in log.read_text() and capture.GAME not in log.read_text()


def test_motion_guard_cancels_before_reporting_even_if_play_raises(tmp_path,monkeypatch):
    unsafe=capture.threading.Event()
    args=SimpleNamespace(pause_file=tmp_path/'PAUSE',out=tmp_path)
    plan=dict(gestures=[],duration_ms=2000,board_phase_us=0)
    port=SimpleNamespace(reset_input_buffer=silence)
    monkeypatch.setattr(capture,'board_port',lambda a:capture.nullcontext(port))
    monkeypatch.setattr(capture.sched.timed,'physical_step',lambda *a,**k:5000)
    def timeout(*a,**kw):
        raise TimeoutError('private details')
    def play(port,**kw):
        assert unsafe.wait(3)
        assert not (tmp_path/'events.jsonl').exists()
        port.fileno()
    monkeypatch.setattr(capture,'http',timeout)
    monkeypatch.setattr(capture,'play',play)
    with pytest.raises(RuntimeError,match='lost helper foreground'):
        capture.run_player(args,plan,'phone',unsafe)
    event=json.loads((tmp_path/'events.jsonl').read_bytes())
    assert event['event']=='motion-guard-stopped' and event['reason']=='guard-read-timeout'
    assert 'private details' not in str(event)


def test_timeout_after_owned_stop_recovers_full_movie_and_exact_cleanup(recorded,monkeypatch):
    out,uid=recorded
    replies=iter([{'value':{'uuid':uid}},TimeoutError(),{'value':None}])
    def http(*args,**kwargs):
        value=next(replies)
        if isinstance(value,Exception):
            raise value
        return value
    monkeypatch.setattr(capture,'http',http)
    called=[]
    def service(script,*args):
        called.append((script,args))
        if script=='pull_phone_file.py':
            assert args[1] == 'Attachments/'+uid
            Path(args[-1]).write_bytes(b'complete movie')
            return dict(bytes=14)
        assert args==('--uuid',uid.upper(),'--saved-file')
        return dict(remaining_uuids=[])
    pts=[i/60 for i in range(61)]
    monkeypatch.setattr(capture,'native_timeline',lambda *a: ({'pts':list(range(61))},pts))
    result=capture.finish_recording(out,'phone',service,'ffprobe',0,silence)
    assert result['frames']==61 and capture.load(out/'stop.json')['confirmed'] is False
    assert capture.load(out/'export.json')['sha256'] == hashlib.sha256(b'complete movie').hexdigest()
    assert (out/'cleanup.json').exists()
    # A retry can complete idempotently once the attachment and recorder are gone.
    monkeypatch.setattr(capture,'http',lambda *a,**kw: {'value':None})
    capture.finish_recording(out,'phone',service,'ffprobe',0,silence)
    assert [name for name,_ in called].count('pull_phone_file.py')==1


def test_foreign_active_recording_never_stopped(recorded,monkeypatch):
    out,_=recorded
    monkeypatch.setattr(capture,'http',lambda url: {'value':{'uuid':str(uuid.uuid4())}})
    with pytest.raises(ValueError,match='different recording'):
        capture.finish_recording(out,'phone',lambda *a:pytest.fail('no device side effects'),'',0,silence)


@pytest.mark.parametrize('failure',['short pull','bad frames'])
def test_unverified_export_retains_attachment(recorded,monkeypatch,failure):
    out,_=recorded
    monkeypatch.setattr(capture,'http',lambda url: {'value':None})
    def service(name,*args):
        assert name=='pull_phone_file.py'
        Path(args[-1]).write_bytes(b'bytes')
        return {'bytes':10 if failure=='short pull' else 5}
    def bad(*a):
        raise ValueError('bad native frames')
    monkeypatch.setattr(capture,'native_timeline',bad)
    with pytest.raises(ValueError):
        capture.finish_recording(out,'phone',service,'',0,silence)
    assert not (out/'cleanup.json').exists()


def test_native_capture_requires_length_and_frame_density():
    with pytest.raises(ValueError,match='frame count'):
        capture.validate_duration([0,52],52)
    with pytest.raises(ValueError,match='duration'):
        capture.validate_duration([i/60 for i in range(15)],52)
    pts=[i/60 for i in range(3170)]
    assert capture.validate_duration(pts,52)['frames']==3170


def test_campaign_cannot_dispatch_past_smoke_without_independent_evidence(tmp_path,monkeypatch):
    import run_timed_pico_campaign as campaign
    root=tmp_path/'runs'
    root.mkdir()
    smoke=root/'one'
    smoke.mkdir()
    manifest=tmp_path/'manifest.json'
    capture.save(manifest,{'recordings':[]})
    capture.save(smoke/'capture.json',{'status':'captured'})
    monkeypatch.setattr(campaign,'read_campaign',lambda p:[{'id':'one'},{'id':'two'}])
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**kw:pytest.fail('a new recording was dispatched'))
    args=SimpleNamespace(manifest=manifest,out=root,minutes=10,max_captures=2,admission_only=False)
    campaign.run(args)
    assert capture.load(root/'campaign.json')['recordings']['one'].startswith('awaiting independent')


def test_capture_manifest_requires_foreground_safe_sweep_membership(monkeypatch):
    from trueskate_ai.collection import pico_training_schedule as s
    p=dict(schema=s.SCHEMA,trajectory_version=s.timed.VERSION,board_phase_us=s.BOARD_PHASE_US,
           duration_ms=s.DURATION_MS,split='train',requested_mix={'procedural':.8,'human-derived':.2},gestures=s.calibration(),
           sequences=[dict(origin='procedural')]*8 + [dict(origin='human-derived')]*2)
    p['gestures'][0]['purpose']='training'
    with pytest.raises(ValueError,match='holdouts'):
        capture.verify_plan(p)


def test_scoped_uuid_cleanup_requires_observed_target_and_supports_verified_retry(recorded,monkeypatch):
    out,uid=recorded
    uid=uid.upper()
    monkeypatch.setattr(capture,'http',lambda url:{'value':None})
    pts=[i/60 for i in range(62)]
    monkeypatch.setattr(capture,'native_timeline',lambda *a:({},pts))
    targets=[]
    removals=[]
    def service(script,*args):
        if script=='pull_phone_file.py':
            assert args[1].lower()=='tmp/attachments/'+uid.lower()
            Path(args[-1]).write_bytes(b'abc')
            return dict(bytes=3)
        if args:
            assert args==('--uuid',uid,'--saved-file')
            assert targets.pop()==uid
            removals.append(uid)
            return dict(remaining_uuids=[],asked=1)
        return dict(remaining_uuids=list(targets),asked=0)
    with pytest.raises(ValueError,match='never seen'):
        capture.finish_recording(out,'url',service,'ffprobe',0,silence,'tmp/Attachments')
    targets.append(uid)
    for _ in range(2):
        capture.finish_recording(out,'url',service,'ffprobe',0,silence,'tmp/Attachments')
    assert removals==[uid] and capture.load(out/'cleanup.json')['already_absent_after_exact_request']


def test_marker_bookends_require_two_phone_foregrounds_and_independent_presentations(tmp_path):
    from xr2_timed_paths.workshop_bookends import lifecycle_windows
    rows = [dict(kind='started',uptime_s=.1)]
    for block, start in enumerate((1.,58.)):
        rows.append(dict(kind='active',uptime_s=start))
        rows.extend(dict(kind='presented',frame_id=10*block+i,presented_uptime_s=start+i*.017)
                    for i in range(1,7))
        rows.append(dict(kind='inactive',uptime_s=start+.5))
    path=tmp_path/'phone.jsonl'
    def write(events):
        path.write_text(''.join(json.dumps(dict(row,run='pilot'))+'\n' for row in events))
    write(rows)
    windows=lifecycle_windows(path,'pilot')
    assert [w['role'] for w in windows]==['opening','closing']
    assert windows[1]['start_uptime_s']==58 and windows[0]['max_presented_id']==6
    for changed in (rows[:-1], rows+[dict(kind='touch')],rows+[rows[0]],
                    [r for r in rows if r['kind']!='presented' or r['frame_id']<10]):
        write(changed)
        with pytest.raises(ValueError):
            lifecycle_windows(path,'pilot')


def test_recording_deadline_submits_owned_stop_without_waiting_for_motion(tmp_path,monkeypatch):
    import time
    import threading
    stopped=threading.Event()
    monkeypatch.setattr(capture,'stop_owned_recording',lambda *a:stopped.set())
    with capture.recorder_deadline(tmp_path,'phone',time.monotonic()-.1,silence) as expired:
        assert stopped.wait(1)
        assert expired.is_set()

@pytest.mark.parametrize('human',[2,5])
def test_capture_accepts_exact_configured_human_share(human):
    from trueskate_ai.collection import pico_training_schedule as s
    plan=dict(schema=s.SCHEMA,trajectory_version=s.timed.VERSION,board_phase_us=s.BOARD_PHASE_US,
              duration_ms=s.DURATION_MS,split='train',requested_mix={'procedural':(10-human)/10,'human-derived':human/10},
              gestures=s.calibration(),sequences=[dict(origin='procedural')]*(10-human)+[dict(origin='human-derived')]*human)
    plan['gestures'][0]['purpose']='training'
    with pytest.raises(ValueError,match='holdouts'):
        capture.verify_plan(plan)
    plan['sequences'].pop()
    with pytest.raises(ValueError,match='sequence mix'):
        capture.verify_plan(plan)


def test_capture_refuses_corrupt_training_intervals_even_with_identical_gestures(monkeypatch):
    from trueskate_ai.collection import pico_training_schedule as s
    plan=dict(schema=s.SCHEMA,trajectory_version=s.timed.VERSION,board_phase_us=s.BOARD_PHASE_US,
              duration_ms=s.DURATION_MS,split='train',requested_mix={'procedural':.8,'human-derived':.2},
              gestures=s.calibration(),sequences=[dict(origin='procedural')]*8+[dict(origin='human-derived')]*2,
              scheduled_training_intervals_ms=[[0,s.DURATION_MS]])
    with pytest.raises(ValueError,match='calibration boundaries'):
        capture.verify_plan(plan)


def test_app_switch_retry_requires_an_actual_matched_frame_and_records_intervals(tmp_path,monkeypatch):
    import base64
    frames = iter([b'switch',b'settled'])
    args = SimpleNamespace(out=tmp_path,park_reference='reference',park='Workshop',deck_reference=None,deck=None)
    monkeypatch.setattr(capture,'http',lambda *a,**k:dict(value=base64.b64encode(next(frames)).decode()))
    def match(image,*args):
        if image.read_bytes()!=b'settled':
            raise ValueError('Workshop scenery unverified')
        return {'matched':True}
    monkeypatch.setattr(capture,'validate_scene',match)
    events=[]
    report=capture.verify_dispatched_scene(args,'phone',capture.time.monotonic()+1,
        lambda name,**data:events.append(data))
    assert report=={'matched':True} and [e['verified'] for e in events]==[False,True]
    assert [e['attempt'] for e in events]==[1,2]
    assert events[0]['reply_end_host_s'] <= events[1]['request_start_host_s']
    assert (tmp_path/events[0]['screenshot']).read_bytes()==b'switch'
    assert (tmp_path/events[1]['screenshot']).read_bytes()==b'settled'
    with pytest.raises(ValueError,match='deadline'):
        capture.verify_dispatched_scene(args,'phone',capture.time.monotonic()-1,silence)


def test_cleanup_reports_additional_fault_without_masking_dispatch_error():
    events=[]
    def event(name,**data): events.append((name,data))
    with pytest.raises(ValueError,match='screen did not match') as failed:
        try:
            raise ValueError('screen did not match')
        finally:
            with capture.cleanup_step('marker bookends',event):
                raise RuntimeError('only opening marker')
            with capture.cleanup_step('native export and validation',event):
                raise ValueError('short aborted movie')
    assert len(failed.value.__notes__)==2
    assert [data['stage'] for _,data in events]==['marker bookends','native export and validation']
    with pytest.raises(RuntimeError,match='unresolved cleanup'):
        with capture.cleanup_step('postflight board clock',event):
            raise RuntimeError('unresolved cleanup')


def test_bookends_allow_the_real_switch_to_settle_on_both_sides(monkeypatch):
    from xr2_timed_paths import workshop_bookends as wb
    times=[]
    helper=object.__new__(wb.Bookends)
    helper.helper='test-helper'
    helper.foreground=lambda:'test-helper'
    helper.activate=lambda app:times.append(app)
    monkeypatch.setattr(wb.time,'sleep',lambda t:times.append(t))
    helper.opening()
    helper.closing()
    assert times==[.25,wb.GAME,.50,helper.helper,.80]


def test_witness_capture_refuses_an_ordinary_runner_before_recorder_or_motion(tmp_path,monkeypatch):
    from xr2_timed_paths.frame_witness import capture as images
    plan=tmp_path/'plan.json'
    capture.save(plan,{})
    args=SimpleNamespace(out=tmp_path,phone_ip='phone',recover=False,plan=plan,
                         pause_file=tmp_path/'PAUSE',marker_helper='signed',frame_witnesses=True)
    monkeypatch.setattr(capture,'service_for',lambda *a:lambda *b:pytest.fail('attachment operation'))
    monkeypatch.setattr(capture,'verify_plan',lambda plan:None)
    monkeypatch.setattr(capture,'http',lambda *a,**kw:pytest.fail('unexpected phone operation'))
    monkeypatch.setattr(images,'http',lambda *a,**kw:{'value':{'schema':'ordinary-runner'}})
    with pytest.raises(RuntimeError,match='route is unavailable'):
        capture.run_capture(args,('device','port'),silence)
    assert not (tmp_path/'start-intent.json').exists()


def test_reuses_only_verified_same_condition_receipts_after_one_reset(tmp_path, monkeypatch):
    import shutil
    park='Skatepark: Inbound'
    old=tmp_path/'old'
    out=tmp_path/'new'
    shots=out/'scene-selection'
    old.mkdir()
    shots.mkdir(parents=True)
    def receipt(name):
        path=old/name
        path.write_bytes(name.encode())
        return dict(path=name,sha256=capture.file_hash(path))
    selection=dict(profile_sha256='profile',qualification_sha256='qualification',
                   park=dict(kind='park',target=park,selected=receipt('park-selected.png'),gameplay=receipt('park-game.png')),
                   skateboard=dict(kind='skateboard',target=0,selected=receipt('board-selected.png'),gameplay=receipt('board-game.png')),
                   park_retained=receipt('park-retained.png'),skateboard_retained=receipt('board-retained.png'))
    shutil.copyfile(old/'board-retained.png',old/'skateboard-reference.png')
    reference=receipt('park-reference.png')
    before=receipt('before.png')
    capture.save(old/'scene-selection.json',selection)
    scene=dict(park=dict(park=park,reference_sha256=reference['sha256'],screenshot_sha256=before['sha256']),
               skateboard=dict(id=0,reference_sha256=selection['skateboard_retained']['sha256']),
               selection_sha256=capture.file_hash(old/'scene-selection.json'))
    capture.save(old/'scene.json',scene)
    capture.save(old/'capture.json',dict(status='captured'))
    calls=[]
    class Selector:
        identity='profile'
        def __init__(self):
            self.out=shots
        def current(self):
            return dict(park=park,skateboard=0)
        def shot(self,label):
            path=shots/(label+'.png')
            path.write_bytes(label.encode())
            return dict(path=str(path.relative_to(out)),sha256=capture.file_hash(path))
        def sleep(self,_): pass
        def execute(self,a):
            calls.append(a)
        def select(self,*a): pytest.fail('unnecessary menu route')
        def verify_game(self,kind,target):return self.shot('retained-'+kind)
    def park_check(shot,reference,**kw):
        if Path(shot).name.endswith('-start.png'):
            raise ValueError('moved camera')
    monkeypatch.setattr(capture,'short_reset_press',lambda s:s.execute([['press',207,50,.05]]))
    monkeypatch.setattr(capture,'verify_gameplay',lambda *a:None)
    monkeypatch.setattr(capture,'verify_workshop',park_check)
    def check(shot,reference,park,deck_reference,deck,*,skateboard,skateboard_reference):
        assert skateboard==0 and skateboard_reference==old/'skateboard-reference.png'
    monkeypatch.setattr(capture,'validate_scene',check)
    args=SimpleNamespace(park=park,skateboard=0,park_reference=old/'park-reference.png',previous_selection=old)
    result=capture.prepare_scene_selection(args,Selector(),'qualification')
    assert calls==[[['press',207,50,.05]]]
    for kind in ('park','skateboard'):
        assert result[kind]['selected']['sha256']==selection[kind]['selected']['sha256']
        assert result[kind]['gameplay']['sha256']==selection[kind]['gameplay']['sha256']
        assert result[kind]['previous_selection_sha256']==scene['selection_sha256']
    assert result['skateboard_retained']['path']!=selection['skateboard_retained']['path']
    (old/'board-selected.png').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='selection screenshot differs'):
        capture.prepare_scene_selection(args,Selector(),'qualification')


@pytest.mark.parametrize('detour_works',[True,False])
def test_failed_reuse_reset_goes_straight_to_one_alternate_park_detour(tmp_path,monkeypatch,detour_works):
    import shutil
    park='Skatepark: Inbound'
    other='Skateboard GB 2024'
    old=tmp_path/'old';out=tmp_path/'new';shots=out/'scene-selection'
    old.mkdir();shots.mkdir(parents=True)
    def receipt(name):
        path=old/name
        path.write_bytes(name.encode())
        return dict(path=name,sha256=capture.file_hash(path))
    selection=dict(profile_sha256='profile',qualification_sha256='qualification',
                   park=dict(kind='park',target=park,selected=receipt('park-selected.png'),gameplay=receipt('park-game.png')),
                   skateboard=dict(kind='skateboard',target=0,selected=receipt('board-selected.png'),gameplay=receipt('board-game.png')),
                   park_retained=receipt('park-retained.png'),skateboard_retained=receipt('board-retained.png'))
    shutil.copyfile(old/'board-retained.png',old/'skateboard-reference.png')
    reference=receipt('park-reference.png');before=receipt('before.png')
    capture.save(old/'scene-selection.json',selection)
    scene=dict(park=dict(park=park,reference_sha256=reference['sha256'],screenshot_sha256=before['sha256']),
               skateboard=dict(id=0,reference_sha256=selection['skateboard_retained']['sha256']),
               selection_sha256=capture.file_hash(old/'scene-selection.json'))
    capture.save(old/'scene.json',scene);capture.save(old/'capture.json',dict(status='captured'))
    events=[]
    class Selector:
        identity='profile'
        current_park=park
        def __init__(self):self.out=shots
        def current(self):return dict(park=self.current_park,skateboard=0)
        def shot(self,label):
            path=shots/(label+'.png');path.write_bytes(label.encode())
            return dict(path=str(path.relative_to(out)),sha256=capture.file_hash(path))
        def sleep(self,_):pass
        def execute(self,a):events.append(a)
        def select(self,kind,target):
            events.append((kind,target))
            if kind=='park':self.current_park=target
            return dict(kind=kind,target=target,gameplay=self.shot('gameplay'))
        def verify_game(self,kind,target):return self.shot('retained-'+kind)
    def park_check(shot,reference,**kw):
        if not detour_works or ('park',other) not in events:raise ValueError('moved camera')
    monkeypatch.setattr(capture,'short_reset_press',lambda s:s.execute([['press',207,50,.05]]))
    monkeypatch.setattr(capture,'verify_gameplay',lambda *a,**kw:None)
    monkeypatch.setattr(capture,'verify_workshop',park_check)
    monkeypatch.setattr(capture,'validate_scene',lambda *a,**kw:None)
    monkeypatch.setattr(capture,'set_session_marker',lambda args,selector,r:events.append('marker') or dict(after=r))
    args=SimpleNamespace(park=park,skateboard=0,park_reference=old/'park-reference.png',previous_selection=old,
                         allow_idle_navigation=True)
    if detour_works:
        proof=capture.prepare_scene_selection(args,Selector(),'qualification')
        assert proof['park_detour']['target']==other and proof['park']['target']==park
        assert events[-1]=='marker'
    else:
        with pytest.raises(ValueError,match='one alternate'):
            capture.prepare_scene_selection(args,Selector(),'qualification')
    # No same-park re-selection before the detour: other park once, then the target once.
    assert [e for e in events if isinstance(e,tuple)]==[('park',other),('park',park)]
    assert events.count([['press',207,50,.05]])==(1 if detour_works else 5)


@pytest.mark.parametrize('park,target_slot',[
    ('SLS 2015: New Jersey',2),('Skatepark: Double Infinity',0),('Skatepark: Double Infinity',1),
])
@pytest.mark.parametrize('condition',['moved','settled','overlay','overlay-before-detour',
                                      'overlay-in-alternate','wrong-return','different-board'])
def test_reuse_keeps_scene_guards_and_one_fixed_detour(tmp_path,monkeypatch,park,target_slot,condition):
    other='Skateboard GB 2024'
    other_slot=2 if park=='Skatepark: Double Infinity' else 1
    slot=other_slot if condition=='different-board' else target_slot
    monkeypatch.setattr(capture,'PARKS',('Skatepark: Inbound',other,park))
    reference=tmp_path/'park-reference.png'
    reference.write_bytes(b'reference')
    scene=dict(park=dict(park=park,reference_sha256=capture.file_hash(reference)),
               skateboard=dict(id=slot))
    monkeypatch.setattr(capture,'reusable_selection',lambda *a:(tmp_path,scene,{}))
    monkeypatch.setattr(capture,'reuse_receipt',lambda *a:dict(kind=a[-1],target=park if a[-1]=='park' else slot))
    events=[]
    guarded=[]
    class Selector:
        identity='profile'
        out=tmp_path/'scene-selection'
        current_park=park
        def current(self):return dict(park=self.current_park,skateboard=slot)
        def shot(self,label):return dict(path='scene-selection/'+label+'.png')
        def verify_game(self,kind,target):return self.shot('retained-'+kind)
        def sleep(self,_):pass
        def select(self,kind,target):
            events.append((kind,target))
            assert kind=='park'
            self.current_park=target
            return dict(kind=kind,target=target,gameplay=self.shot('alternate' if target==other else 'return'))
    def guard(path,**kwargs):
        assert kwargs==dict(allow_idle_navigation=True)
        guarded.append(path.stem)
        if path.stem=={'overlay':'reuse-park-start','overlay-before-detour':'before-park-detour',
                       'overlay-in-alternate':'alternate'}.get(condition):
            raise ValueError('menu or editor visible')
    def scenery(path,ref,**kwargs):
        assert ref==reference and kwargs==dict(closed_door=False,allow_idle_navigation=True)
        if condition=='wrong-return' or (path.stem=='reuse-park-start' and condition!='settled'):
            raise ValueError('moved camera')
    monkeypatch.setattr(capture,'short_reset_press',lambda s:events.append('reset'))
    monkeypatch.setattr(capture,'verify_gameplay',guard)
    monkeypatch.setattr(capture,'verify_workshop',scenery)
    monkeypatch.setattr(capture,'validate_scene',lambda *a,**kw:events.append('board'))
    monkeypatch.setattr(capture,'set_session_marker',lambda a,s,r:events.append('marker') or dict(after=r))
    args=SimpleNamespace(park=park,skateboard=slot,park_reference=reference,allow_idle_navigation=True)
    if condition.startswith('overlay'):
        with pytest.raises(ValueError,match='menu or editor'):
            capture.prepare_scene_selection(args,Selector(),'qualification')
        assert events==([('park',other)] if condition=='overlay-in-alternate' else [])
    elif condition=='wrong-return':
        with pytest.raises(ValueError,match='one alternate'):
            capture.prepare_scene_selection(args,Selector(),'qualification')
        assert events==[('park',other),('park',park)]+['reset']*5
    else:
        proof=capture.prepare_scene_selection(args,Selector(),'qualification')
        if condition=='moved':
            assert events==[('park',other),('park',park),'board','marker']
            assert proof['park_detour']['target']==other and proof['park']['target']==park
            assert {'reuse-park-start','before-park-detour','alternate','detoured-park-start','retained-park'}<=set(guarded)
        elif condition=='settled':
            assert events==['board'] and 'park_detour' not in proof
        else:
            assert events==['reset','board'] and 'park_detour' not in proof


def test_automatic_export_never_dispatches_past_withheld_first_recording(tmp_path,monkeypatch):
    import run_timed_pico_campaign as campaign
    from xr2_timed_paths import export_game_labels
    root=tmp_path/'runs'
    first=root/'one'
    first.mkdir(parents=True)
    manifest=tmp_path/'manifest.json'
    capture.save(manifest,{'recordings':[]})
    capture.save(first/'capture.json',dict(status='captured'))
    cadence=dict(trajectory_version=capture.sched.timed.VERSION)
    capture.save(first/'plan.json',cadence)
    (tmp_path/'receiver').mkdir();capture.save(tmp_path/'receiver'/'plan.json',cadence)
    monkeypatch.setattr(campaign,'read_campaign',lambda _: [dict(id='one'),dict(id='two')])
    called=[]
    def withhold(folder,*args):
        called.append(folder)
        capture.save(folder/'clock-evidence.json',dict(status='withheld'))
        return {'status':'withheld'}
    monkeypatch.setattr(export_game_labels,'publish',withhold)
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**kw:pytest.fail('new motion after withheld smoke'))
    monkeypatch.setattr(campaign,'register',lambda *a,**kw:pytest.fail('withheld recording admitted'))
    args=SimpleNamespace(out=root,manifest=manifest,minutes=10,max_captures=2,admission_only=False,receiver=[tmp_path/'receiver'])
    campaign.run(args)
    assert called==[first] and not (first/'labels.json').exists()
    assert capture.load(root/'campaign.json')['recordings']['one']=='withheld independent timing evidence'


def test_native_timeline_uses_four_decoder_threads_without_relaxing_frame_checks(tmp_path,monkeypatch):
    movie=tmp_path/'native.mp4'
    decoded=dict(streams=[dict(time_base='1/600',nb_frames='3',width=1656,height=3584,codec_name='hevc')],
                 frames=[dict(pts=t,width=1656,height=3584) for t in (100,110,120)])
    monkeypatch.delenv('TRUESKATE_NATIVE_DECODE_THREADS',raising=False)
    expected_threads=['4']
    def probe(argv,**kwargs):
        assert argv[0]=='ffprobe' and argv[-1]==str(movie)
        assert argv[argv.index('-threads')+1]==expected_threads[0]
        assert argv[argv.index('-err_detect')+1]=='explode'
        assert '-show_frames' in argv and '-show_streams' in argv
        assert kwargs['check'] and kwargs['capture_output']
        return SimpleNamespace(stdout=json.dumps(decoded),stderr='')
    monkeypatch.setattr(capture.subprocess,'run',probe)
    info,times=capture.native_timeline(movie,'ffprobe')
    assert info['pts']==[100,110,120]
    assert times==pytest.approx([100/600,110/600,120/600])
    assert 'codec_name' not in info
    assert capture.native_timeline(movie,'ffprobe',include_codec=True)[0]['codec_name']=='hevc'
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_THREADS','1');expected_threads[0]='1'
    assert capture.native_timeline(movie,'ffprobe')[0]['pts']==[100,110,120]
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_THREADS','8')
    with pytest.raises(ValueError,match='threads'):
        capture.native_timeline(movie,'ffprobe')
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_THREADS','1')
    decoded['frames'].pop()
    with pytest.raises(ValueError,match='frame count'):
        capture.native_timeline(movie,'ffprobe')
    decoded['frames'].append(dict(pts=110,width=1656,height=3584))
    with pytest.raises(ValueError,match='native PTS'):
        capture.native_timeline(movie,'ffprobe')


def test_external_export_window_reserves_only_remaining_same_cell_quota_and_keeps_order(tmp_path,monkeypatch):
    import run_timed_pico_campaign as campaign
    import fixed_scene_selector
    park='Skatepark: Inbound'
    root=tmp_path/'runs'
    root.mkdir()
    manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=park,skateboard=0,clips=8),
                                          dict(park=park,skateboard=1,clips=3)]))
    def row(n,slot):
        return dict(id=f'r{n}',park=park,skateboard=slot,plan=f'{n}.json',park_reference='p.png')
    rows=[row(n,0) for n in range(5)]+[row(5,1)]
    monkeypatch.setattr(campaign,'read_campaign',lambda p:rows)
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:None)
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    def ready(folder):
        capture.save(folder/'clock-evidence.json',dict(status='passed'))
        capture.save(folder/'labels.json',{})
    first=root/'r0'
    first.mkdir()
    capture.save(first/'capture.json',dict(status='captured'))
    ready(first)
    registered=[]
    def register(folder,entry,*,smoke,remaining):
        registered.append(entry['id'])
        assert smoke==(entry['id']=='r0')
        return dict(status='admitted',episodes=[[i*120,120] for i in range(min(3,remaining))])
    monkeypatch.setattr(campaign,'register',register)
    captured=[]
    def actuate(cmd,check):
        path=Path(cmd[cmd.index('--out')+1])
        path.mkdir()
        capture.save(path/'capture.json',dict(status='captured'))
        captured.append(path.name)
    monkeypatch.setattr(campaign.subprocess,'run',actuate)
    args=SimpleNamespace(out=root,manifest=manifest,minutes=100,max_captures=10,admission_only=False,
        pending_exports=4,receiver=None,phone_ip='phone',port='serial',tunnel_python='device-python',
        selector_profile='profile',selector_qualification='report',selector_state='state',rig_owner='owner',
        rsd=None,touch_anchors=False,frame_witnesses=False,marker_helper=None,
        runner=None,cleanup_python=None,attachment_directory=None)
    # The admitted smoke consumes three of the eight target clips. Exactly five
    # possible clips remain, reserved in two further physical recordings.
    campaign.run(args)
    state=capture.load(root/'campaign.json')
    assert captured==['r1','r2'] and registered==['r0']
    assert [r['reserved_clips'] for r in state['pending_exports']]==[3,2]
    assert state['quota_progress'][0]['clips']==3
    # An out-of-order CPU worker cannot consume r1's reservation.
    ready(root/'r2')
    campaign.run(args)
    assert registered==['r0','r0'] and captured==['r1','r2']
    # Once both are ready, ordinary ordered registration consumes exactly the
    # quota. No further captures for slot 0; slot 1 becomes eligible.
    ready(root/'r1')
    campaign.run(args)
    assert registered[-3:]==['r0','r1','r2']
    assert captured==['r1','r2','r5']
    state=capture.load(root/'campaign.json')
    assert state['quota_progress'][0]['clips']==8
    assert state['pending_exports']==[dict(id='r5',park=park,skateboard=1,reserved_clips=3)]


def test_external_export_window_does_not_bypass_smoke(tmp_path,monkeypatch):
    import run_timed_pico_campaign as campaign
    park='Skatepark: Inbound'
    root=tmp_path/'runs'
    smoke=root/'one'
    smoke.mkdir(parents=True)
    manifest=tmp_path/'manifest.json'
    capture.save(manifest,dict(quotas=[dict(park=park,skateboard=0,clips=8)]))
    capture.save(smoke/'capture.json',dict(status='captured'))
    monkeypatch.setattr(campaign,'read_campaign',lambda p:[dict(id=n,park=park,skateboard=0) for n in ('one','two')])
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**kw:pytest.fail('a new recording was dispatched'))
    args=SimpleNamespace(manifest=manifest,out=root,minutes=10,max_captures=10,admission_only=False,pending_exports=4)
    campaign.run(args)
    assert capture.load(root/'campaign.json')['pending_exports']==[]


@pytest.mark.parametrize('settles',[True,False])
def test_full_fixed_route_permits_only_one_verified_reset_before_fresh_grip(tmp_path,monkeypatch,settles):
    park='Skatepark: Inbound'
    shots=tmp_path/'scene-selection'
    shots.mkdir()
    events=[]
    reset=False
    class Selector:
        identity='profile'
        out=shots
        def current(self):
            return dict(park=park,skateboard=0)
        def shot(self,label):
            path=shots/(label+'.png')
            path.write_bytes(label.encode())
            return dict(path=str(path.relative_to(tmp_path)),sha256=capture.file_hash(path))
        def sleep(self,_): pass
        def execute(self,a):
            nonlocal reset
            assert a==[['press',207,50,.05]]
            assert not reset
            reset=True
            events.append('reset')
        def select(self,kind,target):
            events.append('select-'+kind)
            return dict(kind=kind,target=target)
        def verify_game(self,kind,target):
            events.append('retained-'+kind)
            return self.shot('retained-'+kind)
    monkeypatch.setattr(capture,'short_reset_press',lambda s:s.execute([['press',207,50,.05]]))
    monkeypatch.setattr(capture,'verify_gameplay',lambda *a:events.append('gameplay'))
    def park_check(shot,reference,**kw):
        assert reference==tmp_path/'park.png'
        if not reset or not settles:
            raise ValueError('moved camera')
        events.append('matched-original-reference')
    monkeypatch.setattr(capture,'verify_workshop',park_check)
    args=SimpleNamespace(park=park,skateboard=0,park_reference=tmp_path/'park.png')
    if settles:
        proof=capture.prepare_scene_selection(args,Selector(),'qualification')
        assert proof['skateboard_retained']['path'].endswith('retained-skateboard.png')
        assert events.index('gameplay')<events.index('reset')<events.index('matched-original-reference')
        assert events.index('matched-original-reference')<events.index('select-skateboard')<events.index('retained-skateboard')
    else:
        with pytest.raises(ValueError,match='park reference failed'):
            capture.prepare_scene_selection(args,Selector(),'qualification')
        assert events.count('reset')==1
        assert 'select-skateboard' not in events and 'retained-skateboard' not in events


def test_full_fixed_route_never_resets_from_an_overlay(tmp_path,monkeypatch):
    park='Skatepark: Inbound'
    shots=tmp_path/'scene-selection'
    shots.mkdir()
    class Selector:
        identity='profile'
        out=shots
        def select(self,kind,target):
            return dict(kind=kind,target=target)
        def current(self):
            return dict(park=park,skateboard=0)
        def shot(self,label):
            return dict(path='scene-selection/menu.png')
        def execute(self,a):
            pytest.fail('reset tapped from unknown overlay')
    def overlay(*a):
        raise ValueError('menu or editor visible')
    monkeypatch.setattr(capture,'verify_gameplay',overlay)
    args=SimpleNamespace(park=park,skateboard=0,park_reference=tmp_path/'park.png')
    with pytest.raises(ValueError,match='menu or editor'):
        capture.prepare_scene_selection(args,Selector(),'qualification')


@pytest.mark.parametrize('failure',[None,'foreign','foreground','deadline','pause','overlay','viewport','second'])
def test_nonworkshop_cadence_reset_is_owned_bounded_and_unlabelled(tmp_path,monkeypatch,failure):
    import threading
    uid=str(uuid.uuid4())
    reference=tmp_path/'reference.png'
    reference.write_bytes(b'independent park reference')
    args=SimpleNamespace(out=tmp_path,park='Skatepark: Inbound',park_reference=reference,pause_file=tmp_path/'PAUSE')
    if failure=='pause':
        args.pause_file.touch()
    if failure=='second':
        (tmp_path/'cadence-reset-intent.json').touch()
    if failure=='overlay':
        def non_game(_):raise ValueError('menu or editor')
        monkeypatch.setattr(capture,'verify_gameplay',non_game)
    else:
        monkeypatch.setattr(capture,'verify_gameplay',lambda _:None)
    def moved(*args,**kwargs):raise ValueError('scene not at saved start')
    monkeypatch.setattr(capture,'verify_workshop',moved)
    requests=[]
    def http(url,payload=None,timeout=0):
        assert 0<timeout<=4.
        requests.append((url,payload))
        if url.endswith('/wda/video'):
            return dict(value=dict(uuid=str(uuid.uuid4()) if failure=='foreign' else uid))
        if url.endswith('/wda/activeAppInfo'):
            return dict(value=dict(bundleId='other' if failure=='foreground' else capture.GAME))
        if url.endswith('/screenshot'):
            return dict(value='c2hvdA==')
        if url.endswith('/window/rect'):
            return dict(value=dict(width=375 if failure=='viewport' else 414,height=896))
        if url.endswith('/wda/touchAndHold'):
            assert payload==dict(x=207,y=50,duration=.05)
            assert capture.load(tmp_path/'cadence-reset-intent.json')['unlabelled'] is True
            return dict(value=None)
        pytest.fail('unexpected request')
    monkeypatch.setattr(capture,'http',http)
    events=[]
    def event(kind,**fields):events.append((kind,fields))
    deadline=capture.time.monotonic()+(1 if failure=='deadline' else 10)
    if failure:
        with pytest.raises((ValueError,RuntimeError)):
            capture.restore_cadence_dispatch_start(args,'phone','base',dict(uuid=uid),deadline,threading.Event(),event)
        assert not any(path.endswith('/wda/touchAndHold') for path,_ in requests)
    else:
        selected=[]
        capture.restore_cadence_dispatch_start(args,'phone','base',dict(uuid=uid),deadline,threading.Event(),event,
                                               assert_selection=lambda:selected.append(True))
        assert len([path for path,_ in requests if path.endswith('/wda/touchAndHold')])==1
        assert [kind for kind,_ in events]==['cadence-reset-intent','cadence-reset-acknowledged']
        assert selected and events[0][1]['reference_sha256']==capture.file_hash(reference)
        assert not (tmp_path/'labels.json').exists() and not (tmp_path/'before-dispatch.png').exists()


@pytest.mark.parametrize('game,probe',[(None,None),('1',None),(None,'1'),('yes','1'),('1','0'),('1','1')])
def test_rolling_shot_is_opt_in_and_never_supplies_the_reset_reference(tmp_path,monkeypatch,game,probe):
    import threading
    for name,value in [('TRUESKATE_V4_GAME_RETURN',game),('TRUESKATE_V4_ROLLING_SHOT',probe)]:
        if value is None:monkeypatch.delenv(name,raising=False)
        else:monkeypatch.setenv(name,value)
    enabled=game==probe=='1'
    uid=str(uuid.uuid4())
    args=SimpleNamespace(out=tmp_path,park='Skatepark: Inbound',allow_idle_navigation=True,
                         park_reference=tmp_path/'reference.png',pause_file=tmp_path/'PAUSE')
    args.park_reference.write_bytes(b'original')
    prelude=tmp_path/'cadence-prelude'
    prelude.mkdir()
    calls=[];events=[];verified=[]
    now=[10.]
    monkeypatch.setattr(capture,'time',SimpleNamespace(monotonic=lambda:now[0]))
    def request(url,payload=None,timeout=0):
        assert 0<timeout<=4
        calls.append(url)
        now[0]+=.1
        if url=='phone/wda/video':return dict(value=dict(uuid=uid))
        if url=='phone/wda/activeAppInfo':return dict(value=dict(bundleId=capture.GAME))
        if url=='phone/screenshot':
            assert payload is None and timeout<=2
            if enabled and not verified:return dict(value='cm9sbGluZw==')
            return dict(value='ZnJlc2g=')
        if url=='base/window/rect':return dict(value=dict(width=414,height=896))
        assert url=='base/wda/touchAndHold' and payload==dict(x=207,y=50,duration=.05)
        return dict(value=None)
    def verify(path,*,allow_idle_navigation):
        assert allow_idle_navigation
        verified.append(path.read_bytes())
        return capture.file_hash(path)
    def moved(path,reference,**kwargs):
        assert path.read_bytes()==b'fresh' and reference==args.park_reference
        raise ValueError('moved')
    monkeypatch.setattr(capture,'http',request)
    monkeypatch.setattr(capture,'verify_gameplay',verify)
    monkeypatch.setattr(capture,'verify_workshop',moved)
    capture.restore_cadence_dispatch_start(args,'phone','base',dict(uuid=uid),25.,threading.Event(),
        lambda name,**kw:events.append((name,kw)),assert_selection=lambda:calls.append('selection'))
    guard=['selection','phone/wda/video','phone/wda/activeAppInfo']
    assert calls==((guard+['phone/screenshot']+guard if enabled else [])+
                   guard+['phone/screenshot']+guard+['base/window/rect']+guard+['base/wda/touchAndHold']+guard)
    assert verified==([b'rolling',b'fresh'] if enabled else [b'fresh'])
    assert [name for name,_ in events]==['cadence-reset-intent','cadence-reset-acknowledged']
    assert events[0][1]['screenshot_sha256']==hashlib.sha256(b'fresh').hexdigest()
    if enabled:
        proof=capture.load(prelude/'rolling-shot.json')
        assert proof['recording_uuid']==uid and proof['screenshot']=='rolling-shot.png'
        assert proof['screenshot_sha256']==capture.file_hash(prelude/proof['screenshot'])
        assert [proof[key+'_host_s'] for key in ('guard_start','request_start','reply_end','guard_end')]==pytest.approx(
            [10.,10.2,10.3,10.5])
    else:
        assert not list(prelude.iterdir())


@pytest.mark.parametrize('failure',[
    'pause','expired','foreign','foreground','lease','timeout','long-reply','three-seconds',
    'dispatch-reserve','overlay','bad-image','prior-shot','prior-proof'])
def test_rolling_shot_failure_stops_before_reset_without_retry(tmp_path,monkeypatch,failure):
    import threading
    monkeypatch.setenv('TRUESKATE_V4_GAME_RETURN','1')
    monkeypatch.setenv('TRUESKATE_V4_ROLLING_SHOT','1')
    uid=str(uuid.uuid4())
    args=SimpleNamespace(out=tmp_path,park='Skatepark: Inbound',pause_file=tmp_path/'PAUSE')
    prelude=tmp_path/'cadence-prelude'
    prelude.mkdir()
    image=prelude/'rolling-shot.png';proof=prelude/'rolling-shot.json'
    if failure=='prior-shot':image.write_bytes(b'old')
    if failure=='prior-proof':proof.write_bytes(b'old')
    now=[10.];shots=[];expired=threading.Event()
    deadline=12.5 if failure=='dispatch-reserve' else 30.
    monkeypatch.setattr(capture,'time',SimpleNamespace(monotonic=lambda:now[0]))
    def selected():
        if shots and failure=='lease':raise RuntimeError('lease lost')
    def request(url,payload=None,timeout=0):
        assert 0<timeout<=min(13.,deadline-2.)-now[0] and payload is None
        if url=='phone/wda/video':
            return dict(value=dict(uuid=str(uuid.uuid4()) if shots and failure=='foreign' else uid))
        if url=='phone/wda/activeAppInfo':
            return dict(value=dict(bundleId='other' if shots and failure=='foreground' else capture.GAME))
        assert url=='phone/screenshot' and not shots
        shots.append(timeout)
        if failure=='timeout':raise TimeoutError('lost reply')
        if failure=='pause':args.pause_file.touch()
        if failure=='expired':expired.set()
        now[0]+=2.1 if failure=='long-reply' else .4
        return dict(value='!' if failure=='bad-image' else 'cm9sbGluZw==')
    def verify(path):
        if failure=='overlay':raise ValueError('overlay')
        if failure=='three-seconds':now[0]+=2.7
        if failure=='dispatch-reserve':now[0]+=.2
        return capture.file_hash(path)
    monkeypatch.setattr(capture,'http',request)
    monkeypatch.setattr(capture,'verify_gameplay',verify)
    def attempt():
        capture.restore_cadence_dispatch_start(args,'phone','base',dict(uuid=uid),deadline,expired,
            lambda *a,**kw:pytest.fail('unexpected reset event'),assert_selection=selected)
    with pytest.raises((TimeoutError,RuntimeError,ValueError,FileExistsError)):
        attempt()
    if failure=='timeout':
        with pytest.raises(FileExistsError):attempt()
    if failure=='prior-shot':assert image.read_bytes()==b'old'
    if failure=='prior-proof':assert proof.read_bytes()==b'old'
    else:assert not proof.exists()
    assert shots==([] if failure.startswith('prior-') else [.5 if failure=='dispatch-reserve' else 2.])
    assert not (tmp_path/'cadence-reset-before.png').exists()
    assert not (tmp_path/'cadence-reset-intent.json').exists()


def test_nonworkshop_scenery_gate_ignores_rotated_board_but_requires_all_four_upper_patches(tmp_path,monkeypatch):
    import cv2
    import numpy as np
    import collect_pico_gestures as scenery
    rng=np.random.default_rng(20261129)
    a=rng.integers(0,256,size=(896,414),dtype=np.uint8)
    b=a.copy()
    # Different deck and ground, including the y320:490 overlap of the old
    # generic regions, must not invalidate otherwise identical park landmarks.
    b[388:]=255-a[388:]
    reference=tmp_path/'reference.png'
    image=tmp_path/'live.png'
    cv2.imwrite(str(reference),a)
    cv2.imwrite(str(image),b)
    monkeypatch.setattr(scenery,'verify_gameplay',lambda p:capture.file_hash(p))
    scenery.verify_workshop(image,reference)
    for left,top,right,bottom in ((70,125,190,235),(225,125,380,235),(70,235,190,365),(225,235,380,365)):
        wrong=b.copy()
        wrong[top:bottom,left:right]=rng.integers(0,256,size=(bottom-top,right-left),dtype=np.uint8)
        cv2.imwrite(str(image),wrong)
        with pytest.raises(ValueError,match='scenery unverified'):
            scenery.verify_workshop(image,reference)


def test_reciprocal_projective_grip_flip_retains_exact_threshold_and_rejects_wrong_board(tmp_path,monkeypatch):
    import cv2
    import numpy as np
    # Smooth but distinctive asymmetric colours inscribed on a fixed board
    # plane; synthesize its opposite orientation without fitting to pixels.
    x,y=np.meshgrid(np.arange(414,dtype=np.float32),np.arange(896,dtype=np.float32))
    board=np.stack((125+70*np.sin(y/22),130+80*np.cos((x-207)/10+y/35),
                    120+85*np.cos(y/13)),axis=2)
    board=np.clip(board,0,255).astype(np.uint8)
    fy,fx=np.meshgrid(np.arange(395,625,dtype=np.float32),np.arange(155,260,dtype=np.float32),indexing='ij')
    b,c,cx=301.32,-.0028933,206.43
    d=1+c*fy
    tx=(cx+np.sqrt(1+b*c)*(fx-cx)/d).astype(np.float32)
    ty=((b-fy)/d).astype(np.float32)
    turned=board.copy()
    turned[395:625,155:260]=cv2.remap(board,tx,ty,cv2.INTER_LINEAR)
    ref=tmp_path/'board.png'
    live=tmp_path/'turned.png'
    wrong=tmp_path/'wrong.png'
    cv2.imwrite(str(ref),board)
    cv2.imwrite(str(live),turned)
    cv2.imwrite(str(wrong),np.full_like(board,5))
    score,evidence=capture.grip_orientation_error(live,ref)
    assert score<=12 and evidence['grip_orientation']=='reversed'
    assert evidence['grip_direct_error']>12
    assert score==max(evidence['grip_reversed_errors'])
    reciprocal,_=capture.grip_orientation_error(ref,live)
    assert reciprocal<=12
    same,evidence=capture.grip_orientation_error(ref,ref)
    assert same==0 and evidence['grip_orientation']=='direct'
    bad,_=capture.grip_orientation_error(wrong,ref)
    assert bad>12
    monkeypatch.setattr(capture,'verify_workshop',lambda *a,**k:{})
    assert capture.validate_scene(live,ref,'Skatepark: Inbound',None,None,skateboard=0,
                                  skateboard_reference=ref)['skateboard']['grip_orientation']=='reversed'
    with pytest.raises(ValueError,match='visible deck differs'):
        capture.validate_scene(wrong,ref,'Skatepark: Inbound',None,None,skateboard=0,
                               skateboard_reference=ref)
    # Historical deck admissions do not silently adopt the new flip mapping.
    with pytest.raises(ValueError,match='visible deck differs'):
        capture.validate_scene(live,ref,'Skatepark: Inbound',ref,'legacy-deck')
    # Agent-approved deck appearance: passes only for the approved park and board.
    approvals=tmp_path/'deck-check-approvals.json'
    approvals.write_text(json.dumps(dict(schema='deck-check-agent-approval-v1',approvals=[
        dict(park='Skatepark: Inbound',skateboard=0,approved_screenshot_sha256='x')])))
    proof=capture.validate_scene(wrong,ref,'Skatepark: Inbound',None,None,skateboard=0,
                                 skateboard_reference=ref,deck_approvals=approvals)['skateboard']
    assert proof['deck_check']=='agent-approved' and proof['grip_mean_abs_colour_error']>12
    with pytest.raises(ValueError,match='visible deck differs'):
        capture.validate_scene(wrong,ref,'Skatepark: Inbound',None,None,skateboard=1,
                               skateboard_reference=ref,deck_approvals=approvals)
    # A ceiling keeps the approval from passing a much larger difference.
    for ceiling,passes in ((bad+1,True),(bad-1,False)):
        approvals.write_text(json.dumps(dict(schema='deck-check-agent-approval-v1',approvals=[
            dict(park='Skatepark: Inbound',skateboard=0,approved_screenshot_sha256='x',max_grip_error=ceiling)])))
        if passes:
            capture.validate_scene(wrong,ref,'Skatepark: Inbound',None,None,skateboard=0,
                                   skateboard_reference=ref,deck_approvals=approvals)
        else:
            with pytest.raises(ValueError,match='visible deck differs'):
                capture.validate_scene(wrong,ref,'Skatepark: Inbound',None,None,skateboard=0,
                                       skateboard_reference=ref,deck_approvals=approvals)
    shipped=json.loads((Path(capture.__file__).parents[2]/'config/deck-check-approvals.json').read_text())
    assert all('max_grip_error' not in e and len(e['approved_screenshot_sha256'])==64 for e in shipped['approvals'])


def test_session_marker_reset_menu_requires_both_exact_fixed_glyphs(tmp_path):
    import cv2
    import numpy as np
    from PIL import Image
    # Rebuild the compact fixed silhouettes on an otherwise synthetic menu.
    frame=np.full((896,414,3),40,dtype=np.uint8)
    frame[80:132,:270]=[210,15,25]
    for ((x0,y0,x1,y1),(w,h),bits) in capture.RESET_GLYPHS:
        glyph=np.unpackbits(np.frombuffer(bytes.fromhex(bits),dtype=np.uint8))[:w*h].reshape(h,w)
        mask=cv2.resize(glyph,(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)>0
        frame[y0:y1,x0:x1][mask]=255
    menu=tmp_path/'menu.png';Image.fromarray(frame).save(menu)
    assert all(r>.86 for r,p in capture.verify_reset_menu(menu))
    frame[153:181,29:241]=40
    Image.fromarray(frame).save(menu)
    with pytest.raises(ValueError,match='text not verified'):
        capture.verify_reset_menu(menu)
    assert len(capture.verify_reset_menu(menu,header_only=True))==1
    with pytest.raises(ValueError,match="RESET menu visible"):
        capture.verify_gameplay(menu,allow_idle_navigation=True)
    for index,((x0,y0,x1,y1),(w,h),bits) in enumerate((*capture.RESET_GLYPHS,capture.RESET_ENABLED_GLYPH)):
        glyph=np.unpackbits(np.frombuffer(bytes.fromhex(bits),dtype=np.uint8))[:w*h].reshape(h,w)
        mask=cv2.resize(glyph,(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)>0
        mask=cv2.resize(glyph,(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST_EXACT)>0
        frame[y0:y1,x0:x1][mask]=155 if index==1 else 255
    Image.fromarray(frame).save(menu)
    assert len(capture.verify_reset_menu(menu,already_set=True))==3
    with pytest.raises(ValueError,match='text not verified'):
        capture.verify_reset_menu(menu)
    frame[:]=100
    Image.fromarray(frame).save(menu)
    with pytest.raises(ValueError,match='red header'):
        capture.verify_reset_menu(menu)


@pytest.mark.parametrize('stage',['success','already-closed','already-set','unknown-menu','bad-final'])
def test_fixed_session_marker_only_uses_verified_idle_menu_and_scene(tmp_path,monkeypatch,stage):
    actions=[]
    park='Skatepark: Inbound'
    class Selector:
        out=tmp_path/'scene-selection'
        base='phone/session/owned'
        def current(self):return dict(park=park,skateboard=0)
        def check_idle(self):actions.append('guard')
        def request(self,url,payload,timeout):
            assert actions[-1]=='guard'
            assert url.endswith('/wda/touchAndHold') and payload==dict(x=207,y=50,duration=1.2)
            actions.append('hold')
        def sleep(self,_):pass
        def shot(self,label):return dict(path='scene-selection/'+label+'.png')
        def execute(self,a):actions.append(a)
    def verify_reset(path,*,header_only=False,already_set=False):
        if stage=='already-set':
            if not (header_only or already_set):raise ValueError('disabled Set')
        else:
            assert header_only is ('after-set' in path.name)
        if stage=='unknown-menu' or (stage=='already-closed' and 'after-set' in path.name):
            raise ValueError('unknown menu')
        return [[1.,1.],[1.,1.]]
    def scene(path,*a,**kw):
        assert kw['allow_idle_navigation'] and kw['skateboard']==0
        if stage=='bad-final' and 'gameplay' in path.name:
            raise ValueError('wrong scene')
        actions.append('verified:'+path.name)
        return {}
    monkeypatch.setattr(capture,'verify_reset_menu',verify_reset)
    monkeypatch.setattr(capture,'validate_scene',scene)
    args=SimpleNamespace(park=park,skateboard=0,park_reference=tmp_path/'reference.png',allow_idle_navigation=True)
    before=dict(path='scene-selection/start.png')
    if stage in ('unknown-menu','bad-final'):
        with pytest.raises(ValueError):capture.set_session_marker(args,Selector(),before)
    else:
        result=capture.set_session_marker(args,Selector(),before)
        assert result['after']['path'].endswith('session-marker-gameplay.png')
        assert result['close']==([26,40] if stage in ('success','already-set') else None)
        assert result['already_set'] is (stage=='already-set')
    assert actions[:3]==['verified:start.png','guard','hold']
    assert actions.count([['tap',150,168]])==(0 if stage in ('unknown-menu','already-set') else 1)
    assert actions.count([['tap',26,40]])==(1 if stage in ('success','already-set','bad-final') else 0)


@pytest.mark.parametrize('reload_works',[True,False])
def test_failed_same_park_reset_reloads_via_one_qualified_alternate(tmp_path,monkeypatch,reload_works):
    park='Skatepark: Inbound'
    other='Skateboard GB 2024'
    events=[]
    class Selector:
        identity='profile'
        out=tmp_path/'scene-selection'
        current_park=park
        def current(self):return dict(park=self.current_park,skateboard=0)
        def shot(self,label):return dict(path='scene-selection/'+label+'.png')
        def verify_game(self,kind,target):return self.shot('retained-'+kind)
        def sleep(self,_):pass
        def execute(self,a):events.append(a)
        def select(self,kind,target):
            events.append((kind,target))
            if kind=='park':self.current_park=target
            return dict(kind=kind,target=target,gameplay=self.shot('gameplay'))
    monkeypatch.setattr(capture,'short_reset_press',lambda s:s.execute([['press',207,50,.05]]))
    monkeypatch.setattr(capture,'verify_gameplay',lambda *a,**kw:None)
    def park_scene(*a,**kw):
        if not reload_works or ('park',other) not in events:
            raise ValueError('not same start')
    monkeypatch.setattr(capture,'verify_workshop',park_scene)
    def marker(args,selector,receipt):
        events.append('marker')
        return dict(after=receipt)
    monkeypatch.setattr(capture,'set_session_marker',marker)
    args=SimpleNamespace(park=park,skateboard=0,park_reference=tmp_path/'park.png',allow_idle_navigation=True)
    if reload_works:
        proof=capture.prepare_scene_selection(args,Selector(),'qualification')
        assert proof['park_detour']['target']==other and proof['park']['target']==park
        assert events[-1]=='marker'
    else:
        with pytest.raises(ValueError,match='one alternate'):
            capture.prepare_scene_selection(args,Selector(),'qualification')
        assert 'marker' not in events
    assert events.count(('park',other))==1
    assert events.count(('park',park))==2
    assert events.count([['press',207,50,.05]])==(1 if reload_works else 5)


def test_explicit_short_reset_uses_owned_selector_idle_guard():
    actions=[]
    subject=SimpleNamespace(base='phone/session/owned',profile={'tap_wait':.5},
        check_idle=lambda:actions.append('idle'),
        request=lambda url,payload,timeout:actions.append((url,payload,timeout)),
        sleep=lambda duration:actions.append(duration))
    capture.short_reset_press(subject)
    assert actions==['idle',('phone/session/owned/wda/touchAndHold',{'x':207,'y':50,'duration':.05},8),.5]


@pytest.mark.parametrize('actual',['hevc','h264',None])
def test_explicit_hevc_native_file_codec_verified_after_strict_backup_and_cleanup(recorded,monkeypatch,actual):
    out,uid=recorded
    capture.save(out/'recording.json',dict(uuid=uid,codec=1,requested_native_codec='hevc'))
    monkeypatch.setattr(capture,'http',lambda *a,**k:{'value':None})
    actions=[]
    def service(script,*args):
        if script=='pull_phone_file.py':
            actions.append('pull');Path(args[-1]).write_bytes(b'original native movie');return {'bytes':21}
        assert args==('--uuid',uid.upper(),'--saved-file')
        assert actions[-1]=='strict-decode'
        actions.append('exact-cleanup');return {'remaining_uuids':[]}
    def timeline(movie,ffprobe,*,include_codec=False):
        assert include_codec is True and actions==['pull']
        actions.append('strict-decode');return dict(codec_name=actual,pts=list(range(61))),[i/60 for i in range(61)]
    monkeypatch.setattr(capture,'native_timeline',timeline)
    if actual=='hevc':
        assert capture.finish_recording(out,'phone',service,'ffprobe',0,silence)['frames']==61
    else:
        with pytest.raises(ValueError,match='recorded native codec differs'):
            capture.finish_recording(out,'phone',service,'ffprobe',0,silence)
    assert actions==['pull','strict-decode','exact-cleanup']
    assert capture.load(out/'native-clock.json')['codec_name']==actual
    assert capture.load(out/'cleanup.json')['remaining_uuids']==[]


def deferred_fixture(folder,monkeypatch,*,previous=None):
    folder.mkdir()
    uid=str(uuid.uuid4()).upper()
    plan=dict(split='train',duration_ms=42000,trajectory_version='test trajectory')
    monkeypatch.setattr(capture,'verify_plan',lambda plan:None)
    metadata=dict(status='captured',split=plan['split'],trajectory_version=plan['trajectory_version'],
                  frame_witness_source='game-display-cadence',touch_anchors=True,frame_witnesses=False,
                  training_admission='pending-independent-clock',native_codec='hevc')
    for directory in ('anchors-before','anchors-after','switch-instruments','cadence-prelude','scene-selection','capture-control'):
        (folder/directory).mkdir()
        (folder/directory/'proof').write_text('physical proof')
    for name in ('scene.json','scene-selection.json','before.png','before-dispatch.png','after.png',
                 'park-reference.png','skateboard-reference.png','receipts.json','clock-preflight.json','clock-preflight.bin',
                 'clock-postflight.json','clock-postflight.bin','phone-clock.jsonl','phone.jsonl','marker-bookends.json',
                 'marker-intent.json','events.jsonl','anchors-before-plan.json','anchors-after-plan.json'):
        (folder/name).write_text('physical proof')
    prior_ids=[] if previous is None else [capture.validate_raw_acquisition(previous)['recording_uuid']]
    for name,data in {
        'plan.json':plan,'recording.json':dict(uuid=uid,requested_native_codec='hevc'),
        'stop.json':dict(uuid=uid,confirmed=True),'start-intent.json':dict(attachment_directory='Attachments'),
        'attachments-before.json':dict(remaining_uuids=prior_ids),
        'attachments-at-start.json':dict(remaining_uuids=prior_ids),
        'player.json':dict(status='passed',timed_receipt_check=dict(matched=True)),
        'touch-anchors.json':dict(recording_uuid=uid),'display-cadence-witness.json':dict(recording_uuid=uid)
    }.items():
        capture.save(folder/name,data)
    args=SimpleNamespace(out=folder,rig_owner='owner',attachment_directory='Attachments',previous_raw_acquisition=previous)
    monkeypatch.setattr(capture,'http',lambda *a,**kw:dict(value=None))
    receipt=capture.raw_acquisition_receipt(args,'phone',lambda *a:dict(remaining_uuids=prior_ids+[uid]),metadata,plan)
    capture.save(folder/'raw-acquisition.json',receipt)
    return args,uid


def test_deferred_raw_proof_separate_from_native_export(tmp_path,monkeypatch):
    args,uid=deferred_fixture(tmp_path/'first',monkeypatch)
    proof=capture.validate_raw_acquisition(args.out)
    assert proof['recording_uuid']==uid and 'video' not in proof['capture']
    # The finalizer may independently publish native and final files without altering raw proof.
    (args.out/'native.mp4').write_bytes(b'movie')
    capture.save(args.out/'capture.json',dict(proof['capture'],video={'frames':2500}))
    assert capture.validate_raw_acquisition(args.out)==proof
    (args.out/'phone.jsonl').write_text('tampered')
    with pytest.raises(ValueError,match='source bytes changed'):
        capture.validate_raw_acquisition(args.out)


def test_deferred_attachment_allowance_exact_prior_uuid(tmp_path,monkeypatch):
    first,uid=deferred_fixture(tmp_path/'first',monkeypatch)
    second,next_uid=deferred_fixture(tmp_path/'second',monkeypatch,previous=first.out)
    assert capture.validate_raw_acquisition(second.out)['previous_raw']['recording_uuid']==uid
    assert capture.checked_attachments(second,lambda *a:dict(remaining_uuids=[uid]))['remaining_uuids']==[uid]
    with pytest.raises(RuntimeError,match='unknown'):
        capture.checked_attachments(second,lambda *a:dict(remaining_uuids=[uid,str(uuid.uuid4())]))
    with pytest.raises(RuntimeError,match='missing'):
        capture.checked_attachments(second,lambda *a:dict(remaining_uuids=[uid]),current_uuid=next_uid)
    monkeypatch.setattr(capture.time,'sleep',lambda _:None)
    with pytest.raises(RuntimeError,match='absent without verified'):
        capture.checked_attachments(second,lambda *a:dict(remaining_uuids=[]))
    movie=first.out/'native.mp4';movie.write_bytes(b'movie')
    digest=capture.file_hash(movie)
    capture.save(first.out/'export.json',dict(uuid=uid,bytes=5,sha256=digest))
    capture.save(first.out/'cleanup-intent.json',dict(uuid=uid,directory='Attachments',sha256=digest))
    capture.save(first.out/'cleanup.json',dict(asked=1,locations=['Attachments'],remaining_uuids=[]))
    ticks=list(range(2521))
    capture.save(first.out/'native-clock.json',dict(pts=ticks,time_base='1/60',width=1656,height=3584,codec_name='hevc'))
    capture.save(first.out/'native_pts.json',[i/60 for i in ticks])
    assert capture.checked_attachments(second,lambda *a:dict(remaining_uuids=[]))['remaining_uuids']==[]
    second.rig_owner='other'
    with pytest.raises(ValueError,match='another reservation'):
        capture.checked_attachments(second,lambda *a:dict(remaining_uuids=[uid]))
    # A new receipt cannot authenticate an arbitrary extra attachment, nor reuse a mutated predecessor.
    proof=capture.load(first.out/'raw-acquisition.json');proof['rig_owner']='other'
    capture.save(first.out/'raw-acquisition.json',proof)
    with pytest.raises(ValueError,match='predecessor receipt differs'):
        capture.validate_raw_acquisition(second.out)


def test_export_stopped_recording_never_stops_wda(recorded,monkeypatch):
    from contextlib import contextmanager
    out,uid=recorded
    active=[]
    monkeypatch.setattr(capture,'http',lambda *a,**kw:pytest.fail('export may not contact WDA'))
    monkeypatch.setattr(capture,'native_timeline',lambda *a:(
        dict(pts=list(range(61)),time_base='1/60',width=1656,height=3584),[i/60 for i in range(61)]))
    @contextmanager
    def guard():
        active.append(True)
        try:yield
        finally:active.clear()
    def service(name,*args):
        if name=='pull_phone_file.py':
            assert not active
            Path(args[-1]).write_bytes(b'complete movie')
            return dict(bytes=14)
        assert active
        if args:return dict(asked=1,remaining_uuids=[])
        return dict(remaining_uuids=[uid])
    result=capture.export_stopped_recording(out,service,'ffprobe',0,silence,'Attachments',cleanup_guard=guard)
    assert result['frames']==61 and not active and (out/'cleanup.json').is_file()



def test_deferred_resume_reuses_only_exact_completed_native_decode(recorded,monkeypatch):
    from contextlib import contextmanager
    out,uid=recorded;decoded=[]
    def decode(*a):
        decoded.append(True)
        return dict(pts=list(range(61)),time_base='1/60',width=1656,height=3584),[i/60 for i in range(61)]
    monkeypatch.setattr(capture,'native_timeline',decode)
    pending=['expired']
    @contextmanager
    def guard():
        if pending:raise TimeoutError(pending.pop())
        yield
    def service(name,*args):
        if name=='pull_phone_file.py':
            Path(args[-1]).write_bytes(b'complete movie')
            return dict(bytes=14)
        if args:return dict(asked=1,remaining_uuids=[])
        return dict(remaining_uuids=[uid])
    with pytest.raises(TimeoutError):
        capture.export_stopped_recording(out,service,'ffprobe',0,silence,'Attachments',cleanup_guard=guard)
    assert len(decoded)==1 and (out/capture.NATIVE_DECODE_RECEIPT).is_file() and not (out/'cleanup.json').exists()
    result=capture.export_stopped_recording(out,service,'ffprobe',0,silence,'Attachments',cleanup_guard=guard)
    assert result['frames']==61 and len(decoded)==1
    saved=capture.load(out/'native-clock.json');saved['width']+=1
    capture.save(out/'native-clock.json',saved)
    with pytest.raises(ValueError,match='checkpoint differs'):
        capture.export_stopped_recording(out,service,'ffprobe',0,silence,'Attachments',cleanup_guard=guard)
    assert len(decoded)==1


def test_bookends_cold_game_activation_waits_only_outside_recording(tmp_path,monkeypatch):
    from xr2_timed_paths import workshop_bookends as wb
    obj=wb.Bookends('phone','wda','com.trueskate.research.touchtimeline',tmp_path,None)
    calls=[]
    monkeypatch.setattr(wb,'http',lambda url,*a,**kw: calls.append(url) or {'value':None})
    monkeypatch.setattr(wb,'wait_for_foreground',lambda current,expected,timeout: calls.append((expected,timeout)))
    obj.activate(wb.GAME)
    assert calls==[obj.phone+'/wda/video',obj.base+'/wda/apps/activate',(wb.GAME,10)]
    calls.clear();obj.launched=True
    obj.activate(wb.GAME)
    assert calls==[obj.base+'/wda/apps/activate',(wb.GAME,3)]
    obj.launched=False
    monkeypatch.setattr(wb,'http',lambda *a,**kw:{'value':{'uuid':'active'}})
    with pytest.raises(RuntimeError,match='idle recorder'):
        obj.activate(wb.GAME)


@pytest.mark.parametrize('late',['tap','tap-and-shot','status'])
def test_cadence_reset_tolerates_a_lost_wda_reply_without_a_second_tap(tmp_path,monkeypatch,late):
    import threading
    uid=str(uuid.uuid4())
    reference=tmp_path/'reference.png'
    reference.write_bytes(b'independent park reference')
    args=SimpleNamespace(out=tmp_path,park='Skatepark: Inbound',park_reference=reference,pause_file=tmp_path/'PAUSE')
    monkeypatch.setattr(capture,'verify_gameplay',lambda _:None)
    def moved(*a,**k):raise ValueError('scene not at saved start')
    monkeypatch.setattr(capture,'verify_workshop',moved)
    requests=[];video_calls=[]
    def http(url,payload=None,timeout=0):
        assert 0<timeout<=4.
        requests.append(url)
        if url.endswith('/wda/video'):
            video_calls.append(timeout)
            if late=='status' and len(video_calls)==1:raise TimeoutError('timed out')
            return dict(value=dict(uuid=uid))
        if url.endswith('/wda/activeAppInfo'):return dict(value=dict(bundleId=capture.GAME))
        if url.endswith('/screenshot'):
            if late=='tap-and-shot' and any(r.endswith('/wda/touchAndHold') for r in requests):raise TimeoutError('timed out')
            return dict(value='c2hvdA==')
        if url.endswith('/window/rect'):return dict(value=dict(width=414,height=896))
        if url.endswith('/wda/touchAndHold'):
            if late.startswith('tap'):raise TimeoutError('timed out')
            return dict(value=None)
        pytest.fail('unexpected request')
    monkeypatch.setattr(capture,'http',http)
    events=[]
    capture.restore_cadence_dispatch_start(args,'phone','base',dict(uuid=uid),capture.time.monotonic()+20,
                                           threading.Event(),lambda kind,**f:events.append((kind,f)))
    assert sum(r.endswith('/wda/touchAndHold') for r in requests)==1
    if late=='status':
        assert [k for k,_ in events]==['cadence-reset-intent','cadence-reset-acknowledged']
    else:
        assert [k for k,_ in events]==['cadence-reset-intent','cadence-reset-reply-lost']
        assert ('screenshot_sha256' in events[1][1])==(late=='tap')
        assert (tmp_path/'cadence-reset-after.png').exists()==(late=='tap')


def test_wda_read_retries_one_lost_reply_and_never_other_errors(monkeypatch):
    import record_pico_kickflips as rk
    calls=[]
    def http(url,payload=None,timeout=0):
        calls.append(timeout)
        if len(calls)<=2:raise TimeoutError('timed out')
        return dict(value=1)
    monkeypatch.setattr(rk,'http',http)
    with pytest.raises(TimeoutError):rk.wda_read('u',lambda:10.)
    assert calls==[4.,4.]
    assert rk.wda_read('u',lambda:1.5)==dict(value=1) and calls[-1]==1.5
    def refused(url,payload=None,timeout=0):raise ConnectionRefusedError()
    monkeypatch.setattr(rk,'http',refused)
    with pytest.raises(ConnectionRefusedError):rk.wda_read('u',lambda:10.)


def test_bookend_foreground_poll_treats_a_late_reply_as_unknown(monkeypatch,tmp_path):
    from xr2_timed_paths import workshop_bookends as wb
    replies=iter([TimeoutError('timed out'),dict(value=dict(bundleId='helper'))])
    def http(url,payload=None,timeout=0):
        r=next(replies)
        if isinstance(r,Exception):raise r
        return r
    monkeypatch.setattr(wb,'http',http)
    b=object.__new__(wb.Bookends);b.phone='http://phone:8100'
    assert b.foreground() is None and b.foreground()=='helper'


def test_feature_match_passes_a_turned_board_but_not_another(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    rng = np.random.default_rng(0)
    def board(seed):
        frame = np.full((896, 414, 3), 90, np.uint8)
        grip = cv2.GaussianBlur(np.random.default_rng(seed).integers(0, 255, (330, 140, 3), dtype=np.uint8), (5, 5), 0)
        frame[340:670, 140:280] = grip
        return frame
    ref, other = board(1), board(2)
    turned = ref.copy()
    turned[340:670, 140:280] = cv2.rotate(ref[340:670, 140:280], cv2.ROTATE_180)
    worn = np.clip(turned.astype(int) + rng.integers(-25, 25, turned.shape), 0, 255).astype(np.uint8)
    paths = {}
    for name, frame in dict(ref=ref, worn=worn, other=other).items():
        paths[name] = tmp_path / f'{name}.png'
        cv2.imwrite(str(paths[name]), frame)
    assert capture.grip_feature_matches(paths['worn'], paths['ref']) >= capture.GRIP_FEATURE_MATCHES
    assert capture.grip_feature_matches(paths['other'], paths['ref']) < capture.GRIP_FEATURE_MATCHES
    monkeypatch.setattr(capture, 'verify_workshop', lambda *a, **k: {})
    proof = capture.validate_scene(paths['worn'], paths['ref'], 'Skatepark: Inbound', None, None,
                                   skateboard=0, skateboard_reference=paths['ref'])['skateboard']
    assert proof['deck_check'] == 'feature-matched' and proof['grip_mean_abs_colour_error'] > 12
    with pytest.raises(ValueError, match='visible deck differs'):
        capture.validate_scene(paths['other'], paths['ref'], 'Skatepark: Inbound', None, None,
                               skateboard=0, skateboard_reference=paths['ref'])
