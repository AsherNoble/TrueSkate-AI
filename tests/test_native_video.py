from fractions import Fraction

import numpy as np
import pytest

from trueskate_ai.collection.native_video import native_frames


def test_parallel_native_decoder_preserves_exact_pts_and_pixels(tmp_path):
    av=pytest.importorskip('av')
    path=tmp_path/'movie.mp4'
    rng=np.random.default_rng(217)
    with av.open(str(path),mode='w') as movie:
        stream=movie.add_stream('libx264',rate=60)
        stream.width,stream.height,stream.pix_fmt=80,160,'yuv420p'
        stream.time_base=stream.codec_context.time_base=Fraction(1,60)
        stream.options={'preset':'fast','bf':'3'}
        for i,tick in enumerate([0,1,2,4,5,6,12,13,14,15,16,17,18,19,20,21,22,23,24]):
            rgb=rng.integers(0,256,size=(160,80,3),dtype=np.uint8)
            frame=av.VideoFrame.from_ndarray(rgb,format='rgb24')
            frame.pts,frame.time_base=tick,Fraction(1,60)
            for packet in stream.encode(frame): movie.mux(packet)
        for packet in stream.encode(): movie.mux(packet)
    with av.open(str(path)) as original:
        stream=original.streams.video[0]
        stream.codec_context.thread_count=1
        baseline=[(f.time,f.pts,f.time_base,f.to_ndarray()) for f in original.decode(stream)]
    parallel=[(t,f.pts,f.time_base,f.to_ndarray()) for t,f in native_frames(path)]
    assert len(parallel)==len(baseline)==19
    for old,new in zip(baseline,parallel,strict=True):
        assert old[:3]==new[:3]
        assert np.array_equal(old[3],new[3])


def test_bounded_swscale_is_explicit_and_preserves_derived_pixels(monkeypatch):
    av=pytest.importorskip('av')
    from trueskate_ai.collection.native_video import make_swscale_reformatter,swscale_threads
    from trueskate_ai.model1.timed_dataset import DIRECT_FRAME_TRANSFORM,make_frame_transform
    rng=np.random.default_rng(903)
    frame=av.VideoFrame.from_ndarray(rng.integers(0,256,size=(896,414,3),dtype=np.uint8),
                                     format='rgb24').reformat(format='yuvj420p')
    configs=[dict(width=200,height=432,format='gray',interpolation='AREA'),
             dict(width=207,height=448,format='gray',interpolation='AREA'),
             dict(format='gray'),dict(width=128,height=288,format='rgb24',interpolation='AREA')]
    monkeypatch.delenv('TRUESKATE_SWSCALE_THREADS',raising=False)
    assert swscale_threads() is None
    auto=[make_swscale_reformatter()(frame,**cfg).to_ndarray() for cfg in configs]
    packed=make_frame_transform(DIRECT_FRAME_TRANSFORM)(frame)
    for cap in ('1','2','4'):
        monkeypatch.setenv('TRUESKATE_SWSCALE_THREADS',cap)
        assert swscale_threads()==int(cap)
        assert all(np.array_equal(old,make_swscale_reformatter()(frame,**cfg).to_ndarray())
                   for old,cfg in zip(auto,configs,strict=True))
        assert np.array_equal(packed,make_frame_transform(DIRECT_FRAME_TRANSFORM)(frame))
    monkeypatch.setenv('TRUESKATE_SWSCALE_THREADS','unbounded')
    with pytest.raises(ValueError,match='must be'):
        swscale_threads()


def test_explicit_worker_decoder_thread_caps_do_not_change_default(monkeypatch):
    from trueskate_ai.collection.native_video import native_decode_threads
    monkeypatch.delenv('TRUESKATE_NATIVE_DECODE_THREADS',raising=False)
    assert native_decode_threads()==4
    for n in range(1,5):
        monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_THREADS',str(n))
        assert native_decode_threads()==n
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_THREADS','0')
    with pytest.raises(ValueError,match='must be'):
        native_decode_threads()
