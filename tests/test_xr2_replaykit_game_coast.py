import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))

from xr2_timed_paths.replaykit import game_coast as coast


def capture(tmp_path, monkeypatch, *, end_game=True, seconds=4, deadline=40, extra=False):
    uid=str(uuid.uuid4())
    now=[10.0]
    def wda(url, timeout):
        now[0]+=.01
        if url.endswith('/screenshot'):
            return {'value':'YWJj'}
        if url.endswith('/wda/video'):
            return {'value':{'uuid':uid}}
        return {'value':{'bundleId':coast.GAME if end_game or now[0]<12 else 'other'}}
    monkeypatch.setattr(coast,'time',SimpleNamespace(monotonic=lambda:now[0], sleep=lambda dt:now.__setitem__(0,now[0]+dt)))
    monkeypatch.setattr(coast,'http',wda)
    args=SimpleNamespace(game_coast_seconds=seconds,out=tmp_path,pause_file=tmp_path/'PAUSE')
    def push(ordinal,deadline,check):
        assert now[0]<deadline
        checks=[]
        for delay in (.3,1.,1.7):
            now[0]+=delay
            check(now[0])
            checks.append(now[0])
        return dict(ordinal=ordinal,folder=f'coast-push-{ordinal:02d}',guard_checks_host_s=checks)
    coast.record_coast(args,'phone',SimpleNamespace(run='test'),{'uuid':uid},SimpleNamespace(poll=lambda:None),
                       deadline,coast_push=push if extra else None)
    return json.loads((tmp_path/'game-coast.json').read_text())


def test_verified_interval_preserves_both_screen_samples(tmp_path,monkeypatch):
    result=capture(tmp_path,monkeypatch)
    for phase in ('opening','closing'):
        row=result[phase]
        assert hashlib.sha256((tmp_path/row['image']).read_bytes()).hexdigest()==row['sha256']
    assert result['opening']['host_end_s'] < result['checks'][0] < result['checks'][-1] < result['closing']['host_begin_s']
    assert result['closing']['host_begin_s']-result['opening']['host_end_s']>=4


@pytest.mark.parametrize('options,error',[({'end_game':False},RuntimeError),({'deadline':16},RuntimeError),({'seconds':50},ValueError)])
def test_lost_foreground_or_deadline_has_no_complete_evidence(tmp_path,monkeypatch,options,error):
    with pytest.raises(error):
        capture(tmp_path,monkeypatch,**options)
    assert not (tmp_path/'game-coast.json').exists()

def test_two_bounded_coast_pushes_preserve_foreground_cadence(tmp_path,monkeypatch):
    result=capture(tmp_path,monkeypatch,seconds=12,extra=True)
    assert [r['ordinal'] for r in result['diagnostic_pushes']]==[1,2]
    start=result['opening']['host_end_s']
    for row in result['diagnostic_pushes']:
        assert row['target_offset_s']<=row['callback_start_host_s']-start<=row['target_offset_s']+1
        assert 2.5<row['callback_end_host_s']-row['callback_start_host_s']<=4.5
        assert all(t in result['checks'] for t in row['guard_checks_host_s'])
    all_checks=[start,*result['checks'],result['closing']['host_begin_s']]
    assert max(b-a for a,b in zip(all_checks,all_checks[1:]))<=2.6


def test_coast_push_option_requires_full_diagnostic_duration(tmp_path,monkeypatch):
    with pytest.raises(ValueError,match='12-second'):
        capture(tmp_path,monkeypatch,seconds=4,extra=True)


@pytest.mark.parametrize('correct_uuid',[True,False])
def test_coast_push_guard_exact_uuid_and_intent(tmp_path,monkeypatch,correct_uuid):
    import io,base64
    from PIL import Image
    import probe_xr2_frame_witness as probe
    uid=str(uuid.uuid4()); now=[10.]
    sent=[]
    stream=io.BytesIO(); Image.new('RGB',(414,896),(30,60,90)).save(stream,format='PNG')
    def http(url,*a,timeout):
        now[0]+=.05
        if url.endswith('/wda/video'):
            return {'value':{'uuid':uid if correct_uuid else str(uuid.uuid4())}}
        if url.endswith('/wda/activeAppInfo'):
            return {'value':{'bundleId':coast.GAME}}
        if url.endswith('/screenshot'):
            return {'value':base64.b64encode(stream.getvalue()).decode()}
        assert url.endswith('perform_trick_gestures')
        assert (tmp_path/'coast-push-01'/'push-intent.json').is_file()
        assert a[0]==probe.workshop_push()['payload']
        sent.append(url)
        return {'value':None}
    monkeypatch.setattr(probe,'http',http)
    monkeypatch.setattr(probe,'time',SimpleNamespace(monotonic=lambda:now[0]))
    monkeypatch.setattr('collect_pico_gestures.verify_gameplay',lambda p:hashlib.sha256(p.read_bytes()).hexdigest())
    args=SimpleNamespace(method='rolling-reentry',coast_pushes=True,absolute_display_phase=True,game_coast_seconds=12,
                         out=tmp_path,pause_file=tmp_path/'PAUSE')
    expired=SimpleNamespace(is_set=lambda:False)
    if correct_uuid:
        result=probe.coast_push(args,'phone',{'uuid':uid},expired,1,12.)
        assert result['ordinal']==1 and result['folder']=='coast-push-01'
        assert len(result['guard_checks_host_s'])==3
        assert len(sent)==1 and (tmp_path/'coast-push-01'/'push-response.json').is_file()
        with pytest.raises(FileExistsError):
            probe.coast_push(args,'phone',{'uuid':uid},expired,1,12.)
        assert len(sent)==1
    else:
        with pytest.raises(RuntimeError,match='exact active UUID'):
            probe.coast_push(args,'phone',{'uuid':uid},expired,1,12.)
        assert not sent and not (tmp_path/'coast-push-01'/'push-intent.json').exists()

@pytest.mark.parametrize('idle_navigation',[False,True])
def test_offline_coast_receipt_checks_both_known_pushes_and_screen_bytes(tmp_path,monkeypatch,idle_navigation):
    from PIL import Image
    from probe_xr2_frame_witness import workshop_push
    uid=str(uuid.uuid4())
    monkeypatch.setattr('collect_pico_gestures.verify_gameplay',lambda p,**k:hashlib.sha256(p.read_bytes()).hexdigest())
    proof=None
    if idle_navigation:
        shot=tmp_path/'before-dispatch.png'
        Image.new('RGB',(414,896)).save(shot)
        h=hashlib.sha256(shot.read_bytes()).hexdigest()
        (tmp_path/'push-intent.json').write_text(json.dumps(dict(recording_uuid=uid,gesture=workshop_push(),
            scene={'park':dict(park='Skateboard GB 2024',idle_navigation_allowed=True,
                               screenshot_sha256=h,reference_sha256=h)})))
        (tmp_path/'push-response.json').write_text(json.dumps(dict(recording_uuid=uid,acknowledged=True)))
        proof=coast.coast_idle_navigation_proof(tmp_path,uid,'Skateboard GB 2024',h)
    rows=[]
    for ordinal,offset in enumerate((3.,7.),1):
        folder=tmp_path/f'coast-push-{ordinal:02d}';folder.mkdir()
        shot=folder/'before-push.png'
        Image.new('RGB',(414,896)).save(shot)
        h=hashlib.sha256(shot.read_bytes()).hexdigest()
        started=10+offset
        (folder/'push-intent.json').write_text(json.dumps(dict(recording_uuid=uid,ordinal=ordinal,
            gesture=workshop_push(),screenshot_sha256=h,screenshot_begin_host_s=started+.1,
            screenshot_end_host_s=started+.2,dispatch_host_s=started+.3,
            **({'idle_navigation_provenance':proof} if proof else {}))))
        (folder/'push-response.json').write_text(json.dumps(dict(recording_uuid=uid,ordinal=ordinal,
            acknowledged=True,host_s=started+.5)))
        rows.append(dict(ordinal=ordinal,folder=folder.name,target_offset_s=offset,
                         callback_start_host_s=started,callback_end_host_s=started+.6))
    evidence=dict(coast_seconds=12,recording_uuid=uid,opening={'host_end_s':10},
                  closing={'host_begin_s':22.1},diagnostic_pushes=rows)
    coast.verify_diagnostic_pushes(tmp_path,evidence)
    if proof:
        prior=tmp_path/'push-response.json'
        raw=prior.read_text()
        prior.write_text(raw+' ')
        with pytest.raises(ValueError,match='provenance differs'):
            coast.verify_diagnostic_pushes(tmp_path,evidence)
        prior.write_text(raw)
    Image.new('RGB',(414,896),(30,30,30)).save(tmp_path/'coast-push-02'/'before-push.png')
    with pytest.raises(ValueError,match='unverified diagnostic'):
        coast.verify_diagnostic_pushes(tmp_path,evidence)


def test_idle_coast_navigation_is_bound_to_exact_verified_prelude(tmp_path,monkeypatch):
    import base64,io
    from PIL import Image
    import probe_xr2_frame_witness as probe
    uid=str(uuid.uuid4()); park='Skateboard GB 2024'; now=[10.]
    sent=[]; approvals=[]
    stream=io.BytesIO()
    Image.new('RGB',(414,896),(30,60,90)).save(stream,format='PNG')
    image=stream.getvalue()
    (tmp_path/'before-dispatch.png').write_bytes(image)
    reference=tmp_path/'reference.png';reference.write_bytes(image)
    h=hashlib.sha256(image).hexdigest()
    prelude=dict(recording_uuid=uid,gesture=probe.workshop_push(),scene={'park':dict(
        park=park,idle_navigation_allowed=True,screenshot_sha256=h,reference_sha256=h)})
    (tmp_path/'push-intent.json').write_text(json.dumps(prelude))
    (tmp_path/'push-response.json').write_text(json.dumps(dict(recording_uuid=uid,acknowledged=True)))
    def verify(path,*,allow_idle_navigation=False):
        approvals.append(allow_idle_navigation)
        return hashlib.sha256(path.read_bytes()).hexdigest()
    def http(url,*a,timeout):
        now[0]+=.05
        if url.endswith('/wda/video'):
            return {'value':{'uuid':uid}}
        if url.endswith('/wda/activeAppInfo'):
            return {'value':{'bundleId':coast.GAME}}
        if url.endswith('/screenshot'):
            return {'value':base64.b64encode(image).decode()}
        assert a[0]==probe.workshop_push()['payload']
        sent.append(url);return {'value':None}
    monkeypatch.setattr(probe,'http',http)
    monkeypatch.setattr(probe,'time',SimpleNamespace(monotonic=lambda:now[0]))
    monkeypatch.setattr('collect_pico_gestures.verify_gameplay',verify)
    args=SimpleNamespace(method='rolling-reentry',coast_pushes=True,absolute_display_phase=True,
        game_coast_seconds=12,out=tmp_path,pause_file=tmp_path/'PAUSE',park=park,one_workshop_push=reference)
    expired=SimpleNamespace(is_set=lambda:False)
    probe.coast_push(args,'phone',{'uuid':uid},expired,1,12.)
    saved=json.loads((tmp_path/'coast-push-01'/'push-intent.json').read_text())
    provenance=coast.coast_idle_navigation_proof(tmp_path,uid,park,h)
    assert saved['idle_navigation_provenance']==provenance
    assert approvals and all(approvals) and len(sent)==1
    prelude['recording_uuid']=str(uuid.uuid4())
    (tmp_path/'push-intent.json').write_text(json.dumps(prelude))
    with pytest.raises(ValueError,match='guarded park warm-up'):
        probe.coast_push(args,'phone',{'uuid':uid},expired,2,12.)
    assert len(sent)==1


@pytest.mark.parametrize('post_delay,success',[(1.3,True),(2.1,False)])
def test_slow_coast_requests_have_independent_post_timeout_and_guard_timestamps(tmp_path,monkeypatch,post_delay,success):
    import base64, io
    from PIL import Image
    import probe_xr2_frame_witness as probe
    uid=str(uuid.uuid4());now=[10.]
    sent=[];checks=[]
    stream=io.BytesIO();Image.new('RGB',(414,896),(30,60,90)).save(stream,format='PNG')
    def http(url,*a,timeout):
        if url.endswith('/wda/video'):
            delay=.15; response={'value':{'uuid':uid}}
        elif url.endswith('/wda/activeAppInfo'):
            delay=.15; response={'value':{'bundleId':coast.GAME}}
        elif url.endswith('/screenshot'):
            delay=.8; response={'value':base64.b64encode(stream.getvalue()).decode()}
        else:
            assert url.endswith('/wda/perform_trick_gestures')
            assert timeout<=2.
            sent.append(timeout)
            delay=post_delay;response={'value':None}
        if delay>timeout:
            now[0]+=timeout
            raise TimeoutError('simulated asynchronous WDA response missed request cap')
        now[0]+=delay
        return response
    monkeypatch.setattr(probe,'http',http)
    monkeypatch.setattr(probe,'time',SimpleNamespace(monotonic=lambda:now[0]))
    monkeypatch.setattr('collect_pico_gestures.verify_gameplay',lambda p:hashlib.sha256(p.read_bytes()).hexdigest())
    args=SimpleNamespace(method='rolling-reentry',coast_pushes=True,absolute_display_phase=True,game_coast_seconds=12,
                         out=tmp_path,pause_file=tmp_path/'PAUSE')
    expired=SimpleNamespace(is_set=lambda:False)
    def checked_at(stamp):
        previous=checks[-1] if checks else 10.
        assert 0<stamp-previous<=2.6
        checks.append(stamp)
    if success:
        row=probe.coast_push(args,'phone',{'uuid':uid},expired,1,14.5,check=checked_at)
        assert 2.5<now[0]-10<4.5
        assert row['guard_checks_host_s']==checks and len(checks)==3
        intent=json.loads((tmp_path/'coast-push-01'/'push-intent.json').read_text())
        post=json.loads((tmp_path/'coast-push-01'/'post-guard.json').read_text())
        assert intent['guard_checks_host_s']==checks[:2] and post['host_s']==checks[-1]
    else:
        with pytest.raises(TimeoutError,match='response missed'):
            probe.coast_push(args,'phone',{'uuid':uid},expired,1,14.5,check=checked_at)
        assert (tmp_path/'coast-push-01'/'push-intent.json').is_file()
        assert not (tmp_path/'coast-push-01'/'push-response.json').exists()
        assert not (tmp_path/'coast-push-01'/'post-guard.json').exists()
        with pytest.raises(FileExistsError):
            probe.coast_push(args,'phone',{'uuid':uid},expired,1,14.5,check=checked_at)
    assert len(sent)==1


def test_offline_long_action_requires_all_three_exact_guard_receipts(tmp_path,monkeypatch):
    from PIL import Image
    from probe_xr2_frame_witness import workshop_push
    uid=str(uuid.uuid4())
    rows=[]; checks=[]
    for ordinal,offset in enumerate((3.,7.),1):
        folder=tmp_path/f'coast-push-{ordinal:02d}';folder.mkdir()
        shot=folder/'before-push.png';Image.new('RGB',(414,896)).save(shot)
        h=hashlib.sha256(shot.read_bytes()).hexdigest()
        start=10+offset
        guards=[start+.3,start+1.3,start+3.0]
        checks.extend([start,*guards])
        (folder/'push-intent.json').write_text(json.dumps(dict(recording_uuid=uid,ordinal=ordinal,
            gesture=workshop_push(),screenshot_sha256=h,screenshot_begin_host_s=start+.4,
            screenshot_end_host_s=start+1.0,dispatch_host_s=start+1.4,guard_checks_host_s=guards[:2])))
        (folder/'push-response.json').write_text(json.dumps(dict(recording_uuid=uid,ordinal=ordinal,
            acknowledged=True,host_s=start+2.8)))
        (folder/'post-guard.json').write_text(json.dumps(dict(recording_uuid=uid,ordinal=ordinal,
            game=coast.GAME,host_s=guards[-1])))
        rows.append(dict(ordinal=ordinal,folder=folder.name,target_offset_s=offset,
            callback_start_host_s=start,callback_end_host_s=start+3.1,guard_checks_host_s=guards))
    evidence=dict(coast_seconds=12,recording_uuid=uid,opening={'host_end_s':10},
                  closing={'host_begin_s':22.1},diagnostic_pushes=rows,checks=checks)
    monkeypatch.setattr('collect_pico_gestures.verify_gameplay',lambda p:hashlib.sha256(p.read_bytes()).hexdigest())
    coast.verify_diagnostic_pushes(tmp_path,evidence)
    checks.remove(rows[1]['guard_checks_host_s'][1])
    with pytest.raises(ValueError,match='missing exact foreground'):
        coast.verify_diagnostic_pushes(tmp_path,evidence)
