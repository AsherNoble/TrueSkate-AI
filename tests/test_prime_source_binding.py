"""Detect replacement of both the movie and its export after the first decode."""
from pathlib import Path
import json
import shutil
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from test_xr2_cadence_raw_witness import HOST, OPENING, log, recording, save
from xr2_timed_paths.frame_witness import cadence


def prepare_first(folder,bt709):
    folder.mkdir()
    recording(folder,dispatch=OPENING+45,bt709=bt709)
    proof=cadence.load(folder/cadence.MANIFEST)
    profile=cadence.STOCK_BT709_BOOKENDS_PROFILE if bt709 else cadence.ABSOLUTE_BOOKENDS_PROFILE
    if bt709:
        proof['moving_diagnostic'].update(park='Workshop',reference_sha256='b'*64,
                                         alignment_profile=cadence.DIAGNOSTIC_BT709_PROFILE)
    save(folder/cadence.MANIFEST,dict(proof,alignment_profile=profile))
    uid=proof['recording_uuid']
    events=[json.loads(s) for s in (folder/'events.jsonl').read_text().splitlines()]
    events[1]['host_s']=events[1]['reply_end_host_s']+.001
    events[1:1]=[dict(event='opening-helper-ready',host_s=HOST+.1,recording_uuid=uid),
                 dict(event='game-reentry-begin',host_s=HOST+.2,recording_uuid=uid),
                 dict(event='game-activation-settled',host_s=HOST+.3),
                 dict(event='game-reentry-foreground',host_s=HOST+.35,recording_uuid=uid)]
    log(folder/'events.jsonl',events)


@pytest.mark.parametrize('bt709',[False,True])
@pytest.mark.parametrize('prime',[False,True])
@pytest.mark.parametrize('stream',[False,True])
def test_first_decode_pins_original_export(tmp_path,monkeypatch,bt709,prime,stream):
    monkeypatch.setenv('TRUESKATE_STREAM_SCENERY',str(int(stream)))
    source=tmp_path/'source'
    prepare_first(source,bt709)
    other=tmp_path/'other'
    other.mkdir()
    # Same shape and clock, but the replacement never shows the dispatch HUD.
    recording(other,dispatch=OPENING+2,bt709=bt709)
    assert cadence.load(source/'native_pts.json')==cadence.load(other/'native_pts.json')
    assert cadence.digest(source/'native.mp4')!=cadence.digest(other/'native.mp4')
    monkeypatch.delenv('TRUESKATE_NATIVE_DECODE_CACHE',raising=False)
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','1' if prime else '0')
    original=cadence.fit_bookends
    changed=[]
    def swap(folder,*args,**kwargs):
        result=original(folder,*args,**kwargs)
        movie=source/'native.mp4'
        before=cadence.load(source/'export.json')
        shutil.copyfile(other/'native.mp4',movie)
        save(source/'export.json',dict(before,bytes=movie.stat().st_size,sha256=cadence.digest(movie)))
        changed.append(True)
        return result
    monkeypatch.setattr(cadence,'fit_bookends',swap)
    with pytest.raises(ValueError,match='native export changed|display phase|not seen'):
        cadence.verify_stock(source,5000)
    assert changed==[True]


@pytest.mark.parametrize('warm',[False,True])
@pytest.mark.parametrize('stream',[False,True])
def test_export_identity_must_last_until_return(tmp_path,monkeypatch,warm,stream):
    monkeypatch.setenv('TRUESKATE_STREAM_SCENERY',str(int(stream)))
    source=tmp_path/'source'
    prepare_first(source,False)
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_CACHE',str(tmp_path/'memo'))
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','1')
    if warm:
        cadence.verify_stock(source,5000)
    check=cadence.DeferredScopeGrids.verify_unchanged
    changed=[]
    def shift_receipt(grids):
        check(grids)
        path=source/'export.json'
        save(path,dict(cadence.load(path),uuid='00000000-0000-0000-0000-000000000000'))
        changed.append(True)
    monkeypatch.setattr(cadence.DeferredScopeGrids,'verify_unchanged',shift_receipt)
    with pytest.raises(ValueError,match='native export changed'):
        cadence.verify_stock(source,5000)
    assert changed
