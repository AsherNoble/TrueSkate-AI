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
