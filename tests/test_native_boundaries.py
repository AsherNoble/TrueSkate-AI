"""Extra synthetic boundary and failure checks for the optimized witness."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from test_xr2_cadence_raw_witness import save
from test_prime_source_binding import prepare_first
from trueskate_ai.collection import native_decode_cache as memo, native_video
from xr2_timed_paths.frame_witness import cadence
from xr2_timed_paths.acquisition_clock import marker_id


def reference_marker(frame,fraction):
    h,w=frame.shape
    y=round(fraction*h+.75*w/20)
    centers=[int((1.5+i)*w/20) for i in range(18)]
    levels=np.asarray([np.median(frame[y-1:y+2,x-2:x+3]) for x in centers])
    white,black=levels[0],levels[-1]
    if white-black<100:return None
    bits=(levels[1:-1]-black)/(white-black)
    if np.any((bits>.25)&(bits<.75)):return None
    return sum(int(v>.5)<<i for i,v in enumerate(bits))


def test_independent_marker_reference_stride_and_thresholds():
    rng=np.random.default_rng(132)
    for height in (3,78,431,432):
        for y in (1,height//2,height-2):
            for step in (1,2,-1):
                storage=np.zeros((height,200*abs(step)),np.uint8)
                image=storage[:,::step]
                top=(y-7.5)/height
                values=(0,24,25,26,50,74,75,76,100,255)
                for j in range(16):
                    # Thresholds include exact 100 contrast, 0.25 and 0.75.
                    cells=np.array([100]+[values[(i+j)%len(values)] for i in range(16)]+[0],np.uint8)
                    if j>9:
                        cells[1:17]=rng.integers(0,2,16,dtype=np.uint8)*100
                    for k,v in enumerate(cells):
                        x=15+10*k
                        image[y-1:y+2,x-2:x+3]=v
                    assert marker_id(image,top)==reference_marker(image,top)
                    # Include non-separable samples and negative strides.
                    image[y-1:y+2,:]=rng.integers(0,256,(3,200),np.uint8)
                    assert marker_id(image,top)==reference_marker(image,top)


@pytest.mark.parametrize('dtype,width',[(np.uint8,199),(np.uint8,201),(np.uint16,200),(np.float32,200)])
def test_other_layouts_keep_general_marker(dtype,width):
    image=np.arange(432*width,dtype=np.uint32).reshape(432,width).astype(dtype)
    assert marker_id(image)==reference_marker(image,.12)


def test_scope_bytes_independent_rounding_on_noncontiguous_inputs():
    rng=np.random.default_rng(613)
    for h,w in ((200,432),(173,103),(432,200)):
        im=rng.integers(0,256,(h,w*2),np.uint8)[:,::2]
        assert not im.flags.c_contiguous
        grid,xy=cadence._scope_grid(im,None)
        assert grid.dtype==np.uint8 and grid.shape==(640,)
        reference=[]
        for row in range(32):
            for col in range(20):
                values=[int(im[int(h*(.18+.70*(ry+.5)/128)),int(w*(.08+.84*(cx+.5)/80))])
                        for ry in range(row*4,row*4+4) for cx in range(col*4,col*4+4)]
                reference.append((sum(values)+8)//16)
        assert grid.tolist()==reference
        assert np.array_equal(cadence._scope_grid(im,xy)[0],grid)


@pytest.mark.parametrize('warm',[False,True])
def test_exact_pts_gate_still_precedes_complete_hint(tmp_path,monkeypatch,warm):
    source=tmp_path/'source'
    prepare_first(source,False)
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_CACHE',str(tmp_path/'memo'))
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','1')
    if warm:
        cadence.verify_stock(source,5000)
    stamps=cadence.load(source/'native_pts.json')
    monkeypatch.setattr(cadence,'_dispatch_hint',lambda folder:range(len(stamps)))
    stamps[12]+=.52e-6
    save(source/'native_pts.json',stamps)
    with pytest.raises(ValueError,match='original decoded PTS differs'):
        cadence.verify_stock(source,5000)


@pytest.mark.parametrize('which',['more','fewer','not_sorted','nan'])
def test_frame_count_and_monotone_clock_rejected(tmp_path,monkeypatch,which):
    source=tmp_path/'source'
    prepare_first(source,False)
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_CACHE',str(tmp_path/'memo'))
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','1')
    stamps=cadence.load(source/'native_pts.json')
    if which=='more':stamps.append(stamps[-1]+.01)
    if which=='fewer':stamps.pop()
    if which=='not_sorted':stamps[10]=stamps[9]
    if which=='nan':stamps[10]=float('nan')
    save(source/'native_pts.json',stamps)
    with pytest.raises(ValueError,match='native PTS and frame count disagree|original decoded PTS differs|invalid saved native frame times'):
        cadence.verify_stock(source,5000)
    assert not list((tmp_path/'memo').glob('*/meta.json'))
    assert not list((tmp_path/'memo').glob('.staging-*'))


@pytest.mark.parametrize('failure',['under_count','over_count','dtype','consistent_shape','mixed_shape','stream_resize','writer_unavailable'])
def test_layout_fallback_preserves_stack_or_failure(tmp_path,monkeypatch,failure):
    # Model only the observer adapter. The true PTS and count gates are tested above.
    height,width=448,207
    n=3
    stamps=[k/60 for k in range(n)]
    count={'under_count':2,'over_count':4}.get(failure,n)
    save(tmp_path/'native_pts.json',[k/60 for k in range(count)])
    save(tmp_path/'export.json',dict(sha256='test'))
    (tmp_path/'native.mp4').write_bytes(b'fake observer input')
    arrays=[np.full((height,width),k,np.uint8) for k in range(n)]
    if failure=='dtype':
        arrays[1]=np.full((height,width),301,np.uint16)
    if failure=='consistent_shape':
        arrays=[a[:,:-1] for a in arrays]
    if failure=='mixed_shape':
        arrays[-1]=arrays[-1][:,:-1]
    seen=[]
    class Writer:
        def __init__(self,*args):
            if failure=='writer_unavailable':
                raise ValueError('no memo')
        def frame(self,frame):
            seen.append(frame.index)
        def commit(self,codes,images,grids,*,check_source):
            check_source()
            assert np.array_equal(images,np.stack(arrays))
            seen.append('commit')
        def abort(self):
            seen.append('abort')
    def fake_fit(folder,max_time_us,*,observe_frame,record):
        for j,a in enumerate(arrays):
            observe_frame(SimpleNamespace(index=j,image=a,width=100+int(failure=='stream_resize' and j==2),height=200))
        record([0]*n)
        return {},(stamps,None,[],[],None)
    monkeypatch.setattr(memo,'root',lambda:tmp_path)
    monkeypatch.setattr(memo,'read',lambda *a,**k:None)
    monkeypatch.setattr(memo,'Writer',Writer)
    monkeypatch.setattr(cadence,'fit_bookends',fake_fit)
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    monkeypatch.setattr(native_video,'make_swscale_reformatter',
                        lambda:lambda frame,**kwargs:SimpleNamespace(to_ndarray=lambda:frame.image))
    if failure in ('stream_resize','mixed_shape'):
        with pytest.raises(ValueError):
            cadence.read_cadence_movie(tmp_path,5000)
        assert 'commit' not in seen
        if failure=='stream_resize':
            assert seen[-1]=='abort'
        return
    _,_,result,_=cadence.read_cadence_movie(tmp_path,5000)
    expected=np.stack(arrays)
    assert result.shape==expected.shape and result.dtype==expected.dtype
    assert np.array_equal(result,expected)
    assert (seen==[] if failure=='writer_unavailable' else seen==[0,1,2,'commit'])


def test_hint_failure_needs_the_original_exact_decoder(tmp_path,monkeypatch):
    source=tmp_path/'source'
    prepare_first(source,True)
    monkeypatch.delenv('TRUESKATE_NATIVE_DECODE_CACHE',raising=False)
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','0')
    baseline=cadence.verify_stock(source,5000)
    calls=[]
    original=cadence._full_range_y
    def invalid_once(frame):
        calls.append(1)
        if len(calls)==1:raise ValueError('unexpected full-range BT.709 frame metadata')
        return original(frame)
    monkeypatch.setattr(cadence,'_full_range_y',invalid_once)
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','1')
    assert cadence.verify_stock(source,5000)==baseline
    assert len(calls)>1
    def always_invalid(frame):
        raise ValueError('unexpected full-range BT.709 frame metadata')
    monkeypatch.setattr(cadence,'_full_range_y',always_invalid)
    with pytest.raises(ValueError,match='BT.709 frame metadata'):
        cadence.verify_stock(source,5000)
