"""Same stock phase decisions with bounded frames and complete memo checks."""
from pathlib import Path
import sys, hashlib, json
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from test_prime_source_binding import prepare_first
from trueskate_ai.collection import native_decode_cache as cache,native_video
from xr2_timed_paths.frame_witness import cadence,cadence_pixels

@pytest.mark.parametrize('length',[2,3,95,96,97,98,192,193,194,307])
def test_all_edges_exact(length):
    rng=np.random.default_rng(1900+length)
    frames=rng.integers(0,256,size=(length,448,207),dtype=np.uint8)
    frames[0:2]=10
    if length>=97:
        frames[95]=0
        frames[96]=255
    if length>=98:frames[97]=0
    expected=cadence.scenery_differences(frames)
    calc=cadence._SceneryStream()
    for im in frames:
        calc.append(im)
        assert 1<=calc.used<=96
    values=calc.finish(len(frames)).values
    assert values.shape==(length-1,4)
    assert values.dtype==expected.dtype==np.float64
    assert values.tobytes()==expected.tobytes()
    assert calc.frames.nbytes==97*448*207

def test_reject_invalid_block_and_cache_inputs():
    s=cadence._SceneryStream()
    for invalid in (np.empty((448,208),np.uint8),np.empty((448,207),np.int16)):
        with pytest.raises(ValueError):s.append(invalid)
    s.append(np.zeros((448,207),np.uint8))
    with pytest.raises(ValueError):s.finish(1)
    with pytest.raises(ValueError):s.finish(2)
    for invalid in [np.ones((1,4),np.float32),np.ones((2,4)),np.ones((1,3)),*(np.full((1,4),x) for x in (np.nan,np.inf,-.1,255.01))]:
        assert not cache._valid_scenery(invalid,2)
        with pytest.raises(ValueError):cadence._SceneryDeltas(invalid,2)

@pytest.mark.parametrize('bt709',[False,True])
@pytest.mark.parametrize('lazy',[False,True])
@pytest.mark.parametrize('memo',[False,True])
@pytest.mark.parametrize('prime',[False,True])
def test_streamed_witness(tmp_path,monkeypatch,bt709,lazy,memo,prime):
    folder=tmp_path/'body'
    prepare_first(folder,bt709)
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS',str(int(lazy)))
    monkeypatch.delenv('TRUESKATE_STREAM_SCENERY',raising=False)
    monkeypatch.delenv(cache.ENV,raising=False)
    baseline=cadence.verify_stock(folder,5000)
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS',str(int(prime)))
    calls=[]
    reader=native_video.native_frames
    def count(path):
        calls.append(0)
        for pair in reader(path):
            calls[-1]+=1
            yield pair
    monkeypatch.setattr(native_video,'native_frames',count)
    n=len(cadence.load(folder/'native_pts.json'))
    monkeypatch.setenv('TRUESKATE_STREAM_SCENERY','1')
    memo_dir=tmp_path/'memo'
    if memo:monkeypatch.setenv(cache.ENV,str(memo_dir))
    assert cadence.verify_stock(folder,5000)==baseline and calls[0]==n
    if not memo:
        assert not memo_dir.exists()
        return
    entry,=memo_dir.iterdir()
    assert (entry/'scenery.npy').is_file() and not (entry/'small.npy').exists()
    assert np.load(entry/'scenery.npy',allow_pickle=False).shape==(n-1,4)
    stored=cadence.load(entry/'meta.json')
    assert cadence_pixels.__name__ in stored['code']['sources']
    rgb=cache.read(folder,need=('rgb','pts','ticks'))
    assert rgb is not None and len(rgb.rgb)==n
    calls.clear()
    assert cadence.verify_stock(folder,5000)==baseline and n not in calls
    monkeypatch.delenv('TRUESKATE_STREAM_SCENERY')
    # A conventional reader must miss the derivative-only memo, decode all
    # frames and expose the same verified source and independent RGB stream.
    calls.clear()
    old_rgb=hashlib.sha256(rgb.rgb.tobytes()).digest()
    assert cadence.verify_stock(folder,5000)==baseline and calls[0]==n
    entry,=memo_dir.iterdir()
    assert (entry/'small.npy').is_file() and not (entry/'scenery.npy').exists()
    assert old_rgb==hashlib.sha256(cache.read(folder,need=('rgb','pts','ticks')).rgb.tobytes()).digest()

def test_scenery_cache_corruption_cannot_supply_evidence(tmp_path,monkeypatch):
    folder=tmp_path/'body'
    prepare_first(folder,False)
    monkeypatch.setenv('TRUESKATE_STREAM_SCENERY','1')
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    monkeypatch.setenv(cache.ENV,str(tmp_path/'memo'))
    baseline=cadence.verify_stock(folder,5000)
    entry,=(tmp_path/'memo').iterdir()
    modules=(*cadence._decode_cache_modules(),cadence_pixels)
    def lookup():return cache.read(folder,need=('pts','codes','scenery'),witness_modules=modules)
    assert lookup() is not None
    data=entry/'scenery.npy'
    n=len(cadence.load(folder/'native_pts.json'))
    saved=data.read_bytes()
    data.write_bytes(saved[:-1]+bytes([saved[-1]^1]))
    assert lookup() is None
    assert cadence.verify_stock(folder,5000)==baseline and data.read_bytes()==saved
    for invalid in (np.zeros((n,4)),np.full((n-1,4),np.nan),np.ones((n-1,4),np.float32)):
        np.save(data,invalid,allow_pickle=False)
        meta=cadence.load(entry/'meta.json')
        meta['sha256']['scenery']=hashlib.sha256(data.read_bytes()).hexdigest()
        (entry/'meta.json').write_text(json.dumps(meta))
        assert lookup() is None
    assert cadence.verify_stock(folder,5000)==baseline and data.read_bytes()==saved
    meta=cadence.load(entry/'meta.json')
    meta['code']['sources'][cadence_pixels.__name__]='0'*64
    (entry/'meta.json').write_text(json.dumps(meta))
    assert lookup() is None

def test_scenery_allocation_falls_back(tmp_path,monkeypatch):
    folder=tmp_path/'body'
    prepare_first(folder,False)
    expected=cadence.verify_stock(folder,5000)
    monkeypatch.setenv('TRUESKATE_STREAM_SCENERY','1')
    class Broken:
        def __init__(self):raise MemoryError('forced')
    monkeypatch.setattr(cadence,'_SceneryStream',Broken)
    assert cadence.verify_stock(folder,5000)==expected
