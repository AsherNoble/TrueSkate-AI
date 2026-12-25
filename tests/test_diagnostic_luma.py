"""A prospectively selected camera pair uses one fixed matrix on both sides."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import uuid4

import av
import numpy as np
from PIL import Image, PngImagePlugin
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/ops"))
from xr2_timed_paths.frame_witness import cadence
from xr2_timed_paths.replaykit import game_scope


def image(path, color=(150,69,37), tag=True, mode="RGB"):
    meta=PngImagePlugin.PngInfo()
    if tag:
        meta.add(b"sRGB",bytes((0,)))
    Image.new(mode,(414,896),color).save(path,pnginfo=meta)
    return sha256(path.read_bytes()).hexdigest()


def frame709(value=84):
    frame=av.VideoFrame(414,896,"yuvj420p")
    frame.color_range=2
    frame.colorspace=1
    frame.color_primaries=1
    frame.color_trc=13
    plane=frame.planes[0]
    pixels=np.full((frame.height,plane.line_size),254,dtype=np.uint8)
    pixels[:,:frame.width]=value
    plane.update(pixels.tobytes())
    return frame


@pytest.mark.parametrize("rgb,y",[
    ((0,0,0),0),((255,255,255),255),((255,0,0),54),((0,255,0),182),((0,0,255),18),
    ((150,69,37),84),((82,82,82),82),
])
def test_full_range_pairs_and_row_padding(tmp_path,rgb,y):
    path=tmp_path/"camera.png"
    digest=image(path,rgb)
    assert np.all(game_scope._shot_cells(path,digest,1.,2.,bt709=True)==y)
    frame=frame709(y)
    assert np.all(cadence._full_range_y(frame)==y)
    assert cadence._full_range_y(frame).shape==(896,414)


@pytest.mark.parametrize("name,bad",[("color_range",1),("colorspace",5),("color_primaries",2),("color_trc",1)])
def test_frame_and_stream_color_tags_required(name,bad,monkeypatch):
    frame=frame709()
    setattr(frame,name,bad)
    with pytest.raises(ValueError,match="frame metadata"):
        cadence._full_range_y(frame)
    ctx=SimpleNamespace(width=414,height=896,pix_fmt="yuvj420p",color_range=2,colorspace=1,
                        color_primaries=1,color_trc=13)
    movie=SimpleNamespace(streams=SimpleNamespace(video=[SimpleNamespace(codec_context=ctx)]))
    monkeypatch.setattr(av,"open",lambda path:nullcontext(movie))
    assert cadence.require_full_range_bt709("x")== (896,414)
    setattr(ctx,name,bad)
    with pytest.raises(ValueError,match="BT.709 video"):
        cadence.require_full_range_bt709("x")


def test_no_grayscale_fallback_or_wrong_image(tmp_path):
    path=tmp_path/"camera.png"
    for args in [dict(tag=False),dict(mode="RGBA",color=(150,69,37,255))]:
        digest=image(path,**args)
        with pytest.raises(ValueError,match="sRGB"):
            game_scope._shot_cells(path,digest,1.,2.,bt709=True)
    digest=image(path)
    with pytest.raises(ValueError,match="content"):
        game_scope._shot_cells(path,"a"*64,1.,2.,bt709=True)
    # Preserve the exact old grayscale path and never choose the easier score.
    legacy=game_scope._shot_cells(path,digest,1.,2.)
    assert not np.all(legacy==84)
    host=np.array([[1.3,1.4]])
    game_scope._shot_seen(path,digest,host,legacy[None,:],1.,2.)
    with pytest.raises(ValueError,match="not seen"):
        game_scope._shot_seen(path,digest,host,legacy[None,:],1.,2.,bt709=True)


@pytest.mark.parametrize("method",["uncached","materialized","deferred"])
def test_threshold_and_same_request_window_unchanged(method,tmp_path):
    path=tmp_path/"opening.png"
    digest=image(path)
    times=np.array([[.1,.2],[1.3,1.4],[2.3,2.4]])
    class Lazy:
        def __init__(self,arr):
            self.arr=arr
        def __getitem__(self,m):
            return self.arr[m]
        def prefetch(self,m):
            raise AssertionError("unnecessary prefetch")
    def compare(grid):
        if method=="uncached":
            return game_scope._shot_seen(path,digest,times,grid,1.,2.,bt709=True)
        obj=Lazy(grid) if method=="deferred" else grid
        cache=game_scope.CandidateScopeCache(tmp_path,"test","u",obj,bt709=True)
        cache.shot_seen(path,digest,times,1.,2.)
        cache.verify_unchanged()
    grids=np.full((3,640),84,dtype=np.uint8)
    grids[1,:]=88
    compare(grids)
    # The other two rows still match exactly, but both are outside the request.
    grids[1,0]=89
    with pytest.raises(ValueError,match="not seen"):
        compare(grids)


def test_deferred_reads_decoded_plane_even_with_strided_rows(tmp_path,monkeypatch):
    from trueskate_ai.collection import native_video
    path=tmp_path/"native.mp4"
    path.write_bytes(b"fake")
    (tmp_path/"native_pts.json").write_text("[0.0,0.1]")
    (tmp_path/"export.json").write_text(json.dumps({"sha256":sha256(path.read_bytes()).hexdigest()}))
    frames=[frame709(40),frame709(84)]
    def sources(_):
        for i,f in enumerate(frames):
            yield i/10,f
    monkeypatch.setattr(native_video,"native_frames",sources)
    grids=cadence.DeferredScopeGrids(tmp_path,[0.,.1],(896,414),bt709=True)
    assert np.all(grids[np.array([False,True])]==84)
    assert set(grids.cache)=={1}
    grids.verify_unchanged()
    frames[0].color_range=1
    with pytest.raises(ValueError,match="frame metadata"):
        grids.prefetch([0])


def test_opt_in_belongs_to_diagnostic_only_and_cannot_rewrite(tmp_path):
    uid=uuid4()
    (tmp_path/"recording.json").write_text(json.dumps({"uuid":str(uid)}))
    cadence.opt_in_diagnostic_profile(tmp_path,bt709=True)
    assert cadence.diagnostic_profile(tmp_path,uid)==cadence.DIAGNOSTIC_BT709_PROFILE
    with pytest.raises(ValueError,match="mismatched"):
        cadence.diagnostic_profile(tmp_path,uuid4())
    with pytest.raises(FileExistsError):
        cadence.opt_in_diagnostic_profile(tmp_path)
    with pytest.raises(ValueError,match="unsupported stock"):
        cadence.measure(tmp_path,stock=True,alignment_profile=cadence.DIAGNOSTIC_BT709_PROFILE)
