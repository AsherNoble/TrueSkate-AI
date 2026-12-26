"""The dispatch estimate must never choose a frame or alter an admission decision."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from test_xr2_cadence_raw_witness import HOST, OPENING, log, recording, save
from trueskate_ai.collection import native_video
from xr2_timed_paths.frame_witness import cadence
from xr2_timed_paths.acquisition_clock import marker_id


@pytest.mark.parametrize('bt709',[False,True])
@pytest.mark.parametrize('memo',[False,True])
def test_prime_scope_only_replaces_a_redecode(tmp_path,monkeypatch,bt709,memo):
    folder=tmp_path/'stock'
    folder.mkdir()
    recording(folder,dispatch=OPENING+45,bt709=bt709)
    manifest=cadence.load(folder/cadence.MANIFEST)
    profile=cadence.STOCK_BT709_BOOKENDS_PROFILE if bt709 else cadence.ABSOLUTE_BOOKENDS_PROFILE
    if bt709:
        manifest['moving_diagnostic'].update(park='Workshop',reference_sha256='b'*64,
                                              alignment_profile=cadence.DIAGNOSTIC_BT709_PROFILE)
    save(folder/cadence.MANIFEST,dict(manifest,alignment_profile=profile))
    uid=manifest['recording_uuid']
    events=[json.loads(r) for r in (folder/'events.jsonl').read_text().splitlines()]
    events[1]['host_s']=events[1]['reply_end_host_s']+.001
    events[1:1]=[dict(event='opening-helper-ready',host_s=HOST+.1,recording_uuid=uid),
                 dict(event='game-reentry-begin',host_s=HOST+.2,recording_uuid=uid),
                 dict(event='game-activation-settled',host_s=HOST+.3),
                 dict(event='game-reentry-foreground',host_s=HOST+.35,recording_uuid=uid)]
    log(folder/'events.jsonl',events)
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    monkeypatch.delenv('TRUESKATE_NATIVE_DECODE_CACHE',raising=False)
    monkeypatch.delenv('TRUESKATE_PRIME_DISPATCH_GRIDS',raising=False)
    original=native_video.native_frames
    passes=[]
    def counted(path):
        passes.append(0)
        for pair in original(path):
            passes[-1]+=1
            yield pair
    monkeypatch.setattr(native_video,'native_frames',counted)
    expected=cadence.verify_stock(folder,5000)
    full=len(cadence.load(folder/'native_pts.json'))
    assert len(passes)==2 and passes[0]==full and 0<passes[1]<full
    assert OPENING+45 in cadence._dispatch_hint(folder)
    passes.clear()
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','1')
    if memo:
        monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_CACHE',str(tmp_path/'memo'))
    assert cadence.verify_stock(folder,5000)==expected
    assert passes==[full]
    passes.clear()
    # A miss still decodes the real requested frames from the start.
    monkeypatch.setattr(cadence,'_dispatch_hint',lambda _:range(2))
    assert cadence.verify_stock(folder,5000)==expected
    assert len(passes)==(1 if memo else 2) and 0<passes[-1]<full
    monkeypatch.delenv('TRUESKATE_NATIVE_DECODE_CACHE',raising=False)
    monkeypatch.setattr(cadence,'_dispatch_hint',lambda _:range(full))
    shot=folder/'before-dispatch.png'
    # Wrong image, correct new hash. Even a full cache must reject.
    from PIL import Image, PngImagePlugin
    info=PngImagePlugin.PngInfo()
    info.add(b'sRGB',bytes((0,)))
    Image.new('RGB',(200,432),(0,0,0)).save(shot,pnginfo=info)
    scene=cadence.load(folder/'scene.json')
    scene['before_dispatch']['park']['screenshot_sha256']=cadence.digest(shot)
    save(folder/'scene.json',scene)
    with pytest.raises(ValueError,match='display phase|not seen'):
        cadence.verify_stock(folder,5000)


def test_hint_never_becomes_evidence(tmp_path):
    assert not cadence._dispatch_hint(tmp_path)
    save(tmp_path/'native_pts.json',[10+i/60 for i in range(600)])
    start=dict(event='start-confirmed',host_s=100)
    shot=dict(event='dispatch-scene',verified=True,request_start_host_s=105.,reply_end_host_s=105.2)
    log(tmp_path/'events.jsonl',[start,shot])
    assert 300 in cadence._dispatch_hint(tmp_path)
    for events in ([shot],[start,shot,shot],[start,dict(shot,verified=False)],
                   [start,dict(shot,reply_end_host_s=112.)],[start,dict(shot,request_start_host_s=None)]):
        log(tmp_path/'events.jsonl',events)
        assert not cadence._dispatch_hint(tmp_path)


def test_marker_cells_are_exact_medians():
    rng=np.random.default_rng(124)
    for j in range(384):
        img=np.zeros((432,200),np.uint8)
        roi=img[58:61,13:193].reshape(3,18,10)[:,:,:5]
        roi[:]=rng.integers(0,256,roi.shape,dtype=np.uint8)
        if j%3:
            roi[:]=rng.integers(0,2,(1,18,1),dtype=np.uint8)*255
            roi[:,0,:]=255
            roi[:,-1,:]=0
            roi[:,1,:]=[63,64,191,192][j%4]
        # Compare the byte fast path to the original general float implementation.
        assert marker_id(img)==marker_id(img.astype(np.float64))
