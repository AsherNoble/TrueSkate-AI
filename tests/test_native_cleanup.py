"""A failed read must not leave unpublished staging that cache eviction ignores."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from test_prime_source_binding import prepare_first
from trueskate_ai.collection import native_decode_cache
from xr2_timed_paths.frame_witness import cadence


@pytest.mark.parametrize('failure',['scope','commit'])
@pytest.mark.parametrize('stream',[False,True])
def test_unpublished_writer_is_aborted_after_fit(tmp_path,monkeypatch,failure,stream):
    monkeypatch.setenv('TRUESKATE_STREAM_SCENERY',str(int(stream)))
    source=tmp_path/'source'
    prepare_first(source,False)
    cache=tmp_path/'memo'
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_CACHE',str(cache))
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','1')
    movie=cadence.digest(source/'native.mp4')
    def fail(*args,**kwargs):
        assert len(list(cache.glob('.staging-*')))==1
        raise MemoryError('isolated post-fit failure')
    if failure=='scope':
        monkeypatch.setattr(cadence.DeferredScopeGrids,'__init__',fail)
    else:
        monkeypatch.setattr(native_decode_cache.Writer,'commit',fail)
    with pytest.raises(MemoryError,match='isolated post-fit failure'):
        cadence.verify_stock(source,5000)
    assert cadence.digest(source/'native.mp4')==movie
    assert not list(cache.glob('*/meta.json'))
    assert not list(cache.glob('.staging-*'))
