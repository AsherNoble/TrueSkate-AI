"""Offline exact stopped-UUID export ordering and idempotence."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))
import collect_timed_pico_capture as collector
import finalize_deferred_native as worker
from xr2_timed_paths import run_comparison


def fixture(folder,monkeypatch):
    uid=str(uuid4()).upper();other=str(uuid4()).upper();order=[]
    collector.save(folder/'recording.json',dict(uuid=uid,requested_native_codec='hevc'))
    collector.save(folder/'stop.json',dict(uuid=uid,confirmed=True))
    collector.save(folder/'plan.json',dict(duration_ms=42000))
    raw=dict(schema='pico-timed-raw-acquisition-v1',status='raw-acquired',recording_uuid=uid,
             rig_owner='fixture',attachment_directory='Attachments',stopped_attachments=[uid],minimum_seconds=42.,
             capture=dict(status='captured',native_codec='hevc',split='train'))
    collector.save(folder/worker.RAW,raw)
    successor=folder.parent/('next-'+other);successor.mkdir()
    collector.save(successor/worker.RAW,dict(raw,recording_uuid=other,stopped_attachments=[uid,other],
        previous_raw=dict(folder=folder.name,recording_uuid=uid,sha256=collector.file_hash(folder/worker.RAW))))
    validate=lambda folder:collector.load(folder/worker.RAW)
    monkeypatch.setattr(collector,'validate_raw_acquisition',validate)
    config=dict(phone_ip='fixture-host',tunnel_python='fixture-python',rig_owner='fixture',
                attachment_directory='Attachments',rsd=['fixture-rsd','1234'],ffprobe='fixture-probe')
    @contextmanager
    def connect(args,session,*,require_wda):
        assert require_wda is False and args.rsd==config['rsd'];order.append('target-verified');yield tuple(args.rsd)
    active_guard=[False]
    @contextmanager
    def guard(folder,phone,identity,wait,*,known_ready):
        assert identity==uid and 'strict-decode' in order
        order.append('idle-lock');active_guard[0]=True
        try:
            assert known_ready()
            yield
        finally:active_guard[0]=False;order.append('unlock')
    def service_factory(args,rsd):
        def service(script,*params):
            if script=='pull_phone_file.py':
                assert not active_guard[0] and params[:3]==('--path','Attachments/'+uid,'--output')
                Path(params[3]).write_bytes(b'fixture-verified-movie')
                order.append('pull');return {'bytes':len(b'fixture-verified-movie')}
            assert script=='delete_phone_recordings.py' and active_guard[0] and 'strict-decode' in order
            if not params:
                order.append('list');return dict(asked=0,locations=['Attachments'],remaining_uuids=[uid,other])
            assert params==('--uuid',uid,'--saved-file')
            order.append('delete-only-owned');return dict(asked=1,locations=['Attachments'],remaining_uuids=[other])
        return service
    def timeline(movie,probe,*,include_codec):
        assert movie.read_bytes()==b'fixture-verified-movie' and include_codec and 'pull' in order
        order.append('strict-decode')
        return dict(width=1656,height=3584,time_base='1/60',pts=list(range(3000)),codec_name='hevc'),[i/60 for i in range(3000)]
    monkeypatch.setattr(collector,'native_timeline',timeline)
    kwargs=dict(validate=validate,connect=connect,service_factory=service_factory,
                tunnel_check=lambda:order.append('daemon-running'),guard=guard)
    return uid,other,config,kwargs,order


def test_exact_pull_and_decode_before_idle_cleanup_then_publish(tmp_path,monkeypatch):
    uid,other,config,opts,order=fixture(tmp_path,monkeypatch)
    result=worker.finalize(tmp_path,config,**opts)
    assert order==['daemon-running','target-verified','pull','strict-decode','idle-lock','list','delete-only-owned','unlock']
    assert result['status']=='captured' and result['video']['frames']==3000
    assert collector.load(tmp_path/'cleanup.json')['remaining_uuids']==[other]
    proof=worker.verify_deferred_finalization(tmp_path)
    assert proof['recording_uuid']==uid and proof['capture']==result
    assert proof['raw_acquisition_sha256']==collector.file_hash(tmp_path/worker.RAW)
    # Crash between final receipt and ordinary captured status can resume
    # entirely from local exact evidence; not even a device connection.
    (tmp_path/'capture.json').unlink();order.clear()
    assert worker.finalize(tmp_path,config,**opts)==result and not order
    (tmp_path/'native_pts.json').write_text('[]')
    with pytest.raises(ValueError,match='rational PTS'):
        worker.finalize(tmp_path,config,**opts)


def test_failed_decode_preserves_owned_attachment_and_never_publishes(tmp_path,monkeypatch):
    _,_,config,opts,order=fixture(tmp_path,monkeypatch)
    def reject(*args,**kw):raise ValueError('strict decoder failed')
    monkeypatch.setattr(collector,'native_timeline',reject)
    with pytest.raises(ValueError,match='strict decoder'):
        worker.finalize(tmp_path,config,**opts)
    assert order==['daemon-running','target-verified','pull']
    assert (tmp_path/'native.mp4').is_file()
    assert not (tmp_path/'capture.json').exists() and not (tmp_path/worker.FINAL).exists()


def test_exact_stop_owner_and_shared_rsd_required(tmp_path,monkeypatch):
    _,_,config,opts,order=fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='shared'):
        worker.finalize(tmp_path,dict(config,rsd=None),**opts)
    with pytest.raises(ValueError,match='owner'):
        worker.finalize(tmp_path,dict(config,rig_owner='different'),**opts)
    stop=collector.load(tmp_path/'stop.json');collector.save(tmp_path/'stop.json',dict(stop,confirmed=False))
    with pytest.raises(ValueError,match='exact stopped'):
        worker.finalize(tmp_path,config,**opts)
    assert not order


def test_idle_guard_never_stops_other_active_uuid_and_holds_start_lock(tmp_path):
    uid=str(uuid4()).upper();other=str(uuid4()).upper();calls=[];states=[other,None];held=[False]
    @contextmanager
    def lock(folder):
        assert not held[0];held[0]=True;calls.append('lock')
        try:yield
        finally:held[0]=False;calls.append('release')
    def request(uri,*,timeout):
        assert held[0] and uri=='http://fixture/wda/video';calls.append('read-only')
        v=states.pop(0);return {'value':None if v is None else {'uuid':v}}
    with worker.idle_cleanup(tmp_path,'http://fixture',uid,5,request=request,lock_factory=lock,sleep=lambda _:None):
        assert held[0];calls.append('exact delete')
    assert calls==['lock','read-only','release','lock','read-only','exact delete','release']
    states[:]=[uid]
    with pytest.raises(ValueError,match='still active'):
        with worker.idle_cleanup(tmp_path,'http://fixture',uid,5,request=request,lock_factory=lock):pytest.fail('active')
    # The successor may have stopped, but collector is still publishing its
    # raw receipt. Release lock while waiting, then re-check actual idle.
    calls.clear();states[:]=[None,None];proof=[False,True]
    with worker.idle_cleanup(tmp_path,'http://fixture',uid,5,request=request,lock_factory=lock,
                             known_ready=lambda:proof.pop(0),sleep=lambda _:None):
        assert held[0];calls.append('exact delete')
    assert calls==['lock','read-only','release','lock','read-only','exact delete','release']


def test_tunnel_only_connection_verifies_target_and_never_queries_wda(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(run_comparison.subprocess,'run',lambda args,**kw:calls.append(args))
    monkeypatch.setattr(run_comparison,'http',lambda *_a,**_kw:pytest.fail('unexpected WDA access'))
    args=SimpleNamespace(rsd=['registered','1234'],tunnel_python='python',device_id_file='registered-identity')
    with run_comparison.connection(args,tmp_path,require_wda=False) as info:assert info==('registered','1234')
    assert len(calls)==1 and calls[0][-3:]==['registered','1234','registered-identity']


def _launch_fixture(tmp_path,monkeypatch,outcomes):
    """outcomes: per runner, 'exit' (ends before ready) or 'ready'."""
    monkeypatch.setattr(run_comparison.subprocess,'run',lambda args,**kw:SimpleNamespace(stdout='[]',returncode=0))
    monkeypatch.setattr(run_comparison.time,'sleep',lambda _:None)
    ready=[False];runners=[]
    class Runner:
        def __init__(self,cmd,**kw):
            self.outcome=outcomes[len(runners)];runners.append(self);self.done=False
            if self.outcome=='ready':ready[0]=True
        def poll(self):return None if self.outcome=='ready' and not self.done else 1
        def terminate(self):self.done=True
        def wait(self,timeout=None):return 0
    monkeypatch.setattr(run_comparison.subprocess,'Popen',Runner)
    monkeypatch.setattr(run_comparison,'http',lambda *_a,**_kw:{'value':{'ready':ready[0]}})
    args=SimpleNamespace(rsd=['registered','1234'],tunnel_python='python',device_id_file='id',phone_ip='phone',runner='runner')
    return args,runners


def test_wda_launch_relaunches_a_runner_that_ended_before_ready(tmp_path,monkeypatch):
    args,runners=_launch_fixture(tmp_path,monkeypatch,['exit','ready'])
    with run_comparison.connection(args,tmp_path) as info:assert info==('registered','1234')
    assert len(runners)==2 and 'attempt 2 of 3' in (tmp_path/'wda.log').read_text()
    assert sorted(p.name for p in tmp_path.iterdir())==['wda.log']


def test_fresh_wda_launch_first_ends_only_the_automation_overlay(tmp_path,monkeypatch):
    args,runners=_launch_fixture(tmp_path,monkeypatch,['ready'])
    calls=[]
    listing='noise\n'+json.dumps([{'pid':7,'name':'AutomationModeUI'},{'pid':8,'name':'SpringBoard'}])
    def run(cmd,**kw):
        calls.append(cmd)
        return SimpleNamespace(stdout=listing if 'proclist' in cmd else '',returncode=0)
    monkeypatch.setattr(run_comparison.subprocess,'run',run)
    with run_comparison.connection(args,tmp_path):pass
    kills=[c for c in calls if 'kill' in c]
    assert [c[c.index('kill')+1] for c in kills]==['7'] and kills[0][-3:]==['--rsd','registered','1234']
    assert 'ended AutomationModeUI pid 7' in (tmp_path/'wda.log').read_text() and len(runners)==1


def test_overlay_reset_failure_does_not_block_the_launch(tmp_path,monkeypatch):
    args,runners=_launch_fixture(tmp_path,monkeypatch,['ready'])
    def run(cmd,**kw):
        if 'proclist' in cmd:raise run_comparison.subprocess.TimeoutExpired(cmd,30)
        return SimpleNamespace(stdout='',returncode=0)
    monkeypatch.setattr(run_comparison.subprocess,'run',run)
    with run_comparison.connection(args,tmp_path) as info:assert info==('registered','1234')
    assert 'overlay reset skipped: TimeoutExpired' in (tmp_path/'wda.log').read_text()


def test_wda_launch_fails_after_bounded_attempts(tmp_path,monkeypatch):
    args,runners=_launch_fixture(tmp_path,monkeypatch,['exit']*3)
    with pytest.raises(RuntimeError,match='bounded XR2 WDA launch failed'):
        with run_comparison.connection(args,tmp_path):pytest.fail('no WDA')
    assert len(runners)==run_comparison.WDA_LAUNCH_ATTEMPTS==3


def _tunnel_fixture(tmp_path,monkeypatch,outcomes):
    """outcomes: per tunnel, 'timeout', 'closed', 'ready' or 'elsewhere'."""
    import io
    monkeypatch.setattr(run_comparison.subprocess,'run',lambda args,**kw:SimpleNamespace(stdout='[]',returncode=0))
    sleeps=[];monkeypatch.setattr(run_comparison.time,'sleep',sleeps.append)
    tunnels=[]
    class Tunnel:
        def __init__(self,cmd,**kw):
            o=outcomes[len(tunnels)];tunnels.append(self);self.ended=False
            lines={'timeout':['starting\n',json.dumps({'event':'pmd3-tunnel-error','error':'TimeoutError: '})+'\n'],
                   'closed':['starting\n'],
                   'ready':[json.dumps({'event':'pmd3-tunnel-ready','host':'phone','address':'rsd','rsd_port':1})+'\n'],
                   'elsewhere':[json.dumps({'event':'pmd3-tunnel-ready','host':'other','address':'rsd','rsd_port':1})+'\n']}[o]
            self.stdout=io.StringIO(''.join(lines));self.stdin=io.StringIO()
        def poll(self):return 0 if self.ended else None
        def terminate(self):self.ended=True
        def wait(self,timeout=None):return 0
    monkeypatch.setattr(run_comparison.subprocess,'Popen',Tunnel)
    args=SimpleNamespace(rsd=None,phone_ip='phone',tunnel_python='python',device_id_file='id')
    return args,tunnels,sleeps


@pytest.mark.parametrize('first',['timeout','closed'])
def test_tunnel_open_retries_a_failure_before_ready(tmp_path,monkeypatch,first):
    args,tunnels,sleeps=_tunnel_fixture(tmp_path,monkeypatch,[first,first,'ready'])
    with run_comparison.connection(args,tmp_path,require_wda=False) as info:
        assert info==('rsd','1')
        assert [t.ended for t in tunnels]==[True,True,False] and tunnels[0].stdin.closed
    assert tunnels[2].ended and sleeps==[run_comparison.TUNNEL_RETRY_BACKOFF_S]*2
    log=(tmp_path/'tunnel.log').read_text()
    assert 'attempt 1 of 3 failed' in log and 'attempt 2 of 3 failed' in log and 'attempt 3' not in log


def test_tunnel_open_gives_up_after_bounded_attempts_with_the_same_error(tmp_path,monkeypatch):
    args,tunnels,_=_tunnel_fixture(tmp_path,monkeypatch,['timeout']*3)
    with pytest.raises(RuntimeError,match='^TimeoutError: $'):
        with run_comparison.connection(args,tmp_path,require_wda=False):pytest.fail('no tunnel')
    assert len(tunnels)==run_comparison.TUNNEL_OPEN_ATTEMPTS==3 and all(t.ended for t in tunnels)
    assert sorted(p.name for p in tmp_path.iterdir())==['tunnel.log']


def test_tunnel_to_a_different_address_is_never_retried(tmp_path,monkeypatch):
    args,tunnels,sleeps=_tunnel_fixture(tmp_path,monkeypatch,['elsewhere','ready'])
    with pytest.raises(RuntimeError,match='different address'):
        with run_comparison.connection(args,tmp_path,require_wda=False):pytest.fail('wrong phone')
    assert len(tunnels)==1 and tunnels[0].ended and not sleeps
