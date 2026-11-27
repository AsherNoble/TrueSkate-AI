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
