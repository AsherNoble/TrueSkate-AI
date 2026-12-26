"""A transient replacement must not supply authenticated grids or reusable RGB."""
from pathlib import Path
import os
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from test_xr2_cadence_raw_witness import OPENING, recording, save
from test_prime_source_binding import prepare_first
from trueskate_ai.collection import native_decode_cache
from xr2_timed_paths.frame_witness import cadence


def movies(tmp_path,monkeypatch):
    source=tmp_path/'source'
    prepare_first(source,False)
    other=tmp_path/'other'
    other.mkdir()
    recording(other,dispatch=OPENING+2,bt709=False)
    assert cadence.load(source/'native_pts.json')==cadence.load(other/'native_pts.json')
    movie=source/'native.mp4'
    good,bad=movie.read_bytes(),(other/'native.mp4').read_bytes()
    assert good!=bad
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    monkeypatch.delenv('TRUESKATE_NATIVE_DECODE_CACHE',raising=False)
    return source,movie,good,bad


@pytest.mark.parametrize('prime',[False,True])
def test_transient_movie_cannot_replace_missing_dispatch(tmp_path,monkeypatch,prime):
    source,movie,good,bad=movies(tmp_path,monkeypatch)
    receipt=source/'export.json'
    movie.write_bytes(bad)
    save(receipt,dict(cadence.load(receipt),bytes=len(bad),sha256=cadence.digest(movie)))
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','1' if prime else '0')
    with pytest.raises(ValueError,match='display phase|not seen'):
        cadence.verify_stock(source,5000)
    original=cadence.fit_bookends
    def swap(*args,**kwargs):
        movie.write_bytes(good)
        try:
            return original(*args,**kwargs)
        finally:
            movie.write_bytes(bad)
    monkeypatch.setattr(cadence,'fit_bookends',swap)
    with pytest.raises(ValueError,match='native .*changed|display phase|not seen'):
        cadence.verify_stock(source,5000)
    assert cadence.digest(movie)==cadence.load(receipt)['sha256']


def test_transient_movie_failure_cannot_poison_rgb_memo(tmp_path,monkeypatch):
    source,movie,good,bad=movies(tmp_path,monkeypatch)
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_CACHE',str(tmp_path/'memo'))
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','1')
    original=cadence.fit_bookends
    def swap(*args,**kwargs):
        movie.write_bytes(bad)
        return original(*args,**kwargs)
    monkeypatch.setattr(cadence,'fit_bookends',swap)
    try:
        with pytest.raises(ValueError,match='native .*changed|display phase|not seen'):
            cadence.verify_stock(source,5000)
    finally:
        movie.write_bytes(good)
    assert native_decode_cache.read(source,need=('pts','rgb')) is None
    assert not list((tmp_path/'memo').glob('.staging-*'))


@pytest.mark.parametrize('name',['native.mp4','native_pts.json','export.json'])
def test_transient_movie_source_changed_before_commit(tmp_path,monkeypatch,name):
    source=tmp_path/'source'
    prepare_first(source,False)
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_CACHE',str(tmp_path/'memo'))
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','1')
    original=cadence.fit_bookends
    path=source/name
    def swap(*args,**kwargs):
        result=original(*args,**kwargs)
        # Preserve final bytes and require the file stamp to span the decode.
        before=path.stat()
        path.write_bytes(path.read_bytes())
        os.utime(path,ns=(before.st_atime_ns,before.st_mtime_ns-1000000000))
        return result
    monkeypatch.setattr(cadence,'fit_bookends',swap)
    with pytest.raises(ValueError,match='native .*changed'):
        cadence.verify_stock(source,5000)
    assert not list((tmp_path/'memo').glob('*/meta.json'))
    assert not list((tmp_path/'memo').glob('.staging-*'))


@pytest.mark.parametrize('stream',[False,True])
@pytest.mark.parametrize('target',['native.mp4','export.json','native_pts.json'])
def test_mutation_during_memo_fsync_aborts_before_publish(tmp_path,monkeypatch,stream,target):
    source,movie,good,bad=movies(tmp_path,monkeypatch)
    cache=tmp_path/'memo'
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_CACHE',str(cache))
    monkeypatch.setenv('TRUESKATE_PRIME_DISPATCH_GRIDS','1')
    monkeypatch.setenv('TRUESKATE_STREAM_SCENERY',str(int(stream)))
    old_sync=os.fsync
    mutations=[]
    def sync(fd):
        old_sync(fd)
        if mutations or not list(cache.glob('.staging-*')):return
        mutations.append(target)
        path=source/target
        original=path.read_bytes()
        # Preserve the bytes, replace the inode during the private cache write.
        temporary=source/'replacement'
        temporary.write_bytes(original)
        temporary.replace(path)
        assert path.read_bytes()==original
    monkeypatch.setattr(os,'fsync',sync)
    with pytest.raises(ValueError,match='native export changed'):
        cadence.verify_stock(source,5000)
    assert mutations==[target]
    assert movie.read_bytes()==good
    assert not list(cache.glob('*/meta.json'))
    assert not list(cache.glob('.staging-*'))


@pytest.mark.parametrize('stream',[False,True])
def test_transient_pts_swap_at_cache_hit_is_caught(tmp_path,monkeypatch,stream):
    source,movie,good,bad=movies(tmp_path,monkeypatch)
    monkeypatch.setenv('TRUESKATE_NATIVE_DECODE_CACHE',str(tmp_path/'memo'))
    monkeypatch.setenv('TRUESKATE_STREAM_SCENERY',str(int(stream)))
    baseline=cadence.verify_stock(source,5000)
    path=source/'native_pts.json'
    original=cadence.fit_bookends
    def shifted(*args,**kwargs):
        value=original(*args,**kwargs)
        assert kwargs.get('decoded') is not None
        other=source/'replacement'
        other.write_bytes(path.read_bytes())
        other.replace(path)
        return value
    monkeypatch.setattr(cadence,'fit_bookends',shifted)
    with pytest.raises(ValueError,match='native export changed'):
        cadence.verify_stock(source,5000)
    monkeypatch.setattr(cadence,'fit_bookends',original)
    assert cadence.verify_stock(source,5000)==baseline
