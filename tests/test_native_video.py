from fractions import Fraction
import shutil
import subprocess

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
    from trueskate_ai.idm.timed_dataset import DIRECT_FRAME_TRANSFORM,make_frame_transform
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


class Short:
    """A movie whose last packet never arrives."""
    def __init__(self,movie): self.movie,self.streams=movie,movie.streams
    def __enter__(self): return self
    def __exit__(self,*_): self.movie.close()
    def demux(self,stream):
        packets=[p for p in self.movie.demux(stream) if p.size]
        yield from packets[:-1]


def test_a_trimmed_clip_may_miss_only_the_frames_it_hides(tmp_path, monkeypatch):
    av=pytest.importorskip('av')
    from trueskate_ai.collection import native_video
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        pytest.skip('ffmpeg is not installed')
    whole,cut=tmp_path/'whole.mp4',tmp_path/'cut.mp4'
    subprocess.run([ffmpeg,'-v','error','-f','lavfi','-i','testsrc=size=128x64:rate=30:duration=3','-c:v','libx264',
                    '-pix_fmt','yuv420p','-g','90','-bf','0',str(whole)],check=True,timeout=30)
    subprocess.run([ffmpeg,'-v','error','-ss','1','-i',str(whole),'-c','copy',str(cut)],check=True,timeout=30)
    assert len(list(native_frames(whole)))==len(list(native_frames(whole,trimmed=True)))==90
    with av.open(str(cut)) as movie:
        assert movie.streams.video[0].frames==90
    with pytest.raises(ValueError,match='incomplete native decode'):
        list(native_frames(cut))
    assert len(list(native_frames(cut,trimmed=True)))==60
    # Any other missing frame is still refused.
    real=native_video.av.open
    monkeypatch.setattr(native_video.av,'open',lambda *a,**k: Short(real(*a,**k)))
    with pytest.raises(ValueError,match='incomplete native decode'):
        list(native_frames(cut,trimmed=True))
