"""One strict PyAV decode serves publish, verify_export and pack with identical bytes."""
import json
from fractions import Fraction
import shutil
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from test_xr2_cadence_raw_witness import independent_touch_fixture, recording, save
from xr2_timed_paths import export_game_labels as export
from xr2_timed_paths.frame_witness import cadence
from trueskate_ai.collection import native_decode_cache, native_video
from trueskate_ai.idm import timed_dataset

OUTPUTS = ('clock-evidence.json', 'labels.json')


@pytest.fixture
def decodes(monkeypatch):
    """Count every full native PyAV decode pass."""
    seen = []
    original = native_video.native_frames

    def counted(path):
        seen.append(Path(path).parent.name)
        yield from original(path)
    monkeypatch.setattr(native_video, 'native_frames', counted)
    return seen


def stock_capture(folder, monkeypatch):
    folder.mkdir()
    recording(folder)
    receiver = independent_touch_fixture(folder, monkeypatch)
    ticks = [round(t*60) for t in json.loads((folder/'native_pts.json').read_text())]
    save(folder/'native-clock.json', dict(width=200, height=432, time_base='1/60', pts=ticks))
    return receiver


def outputs(folder):
    return {name: (folder/name).read_bytes() for name in OUTPUTS}


def pack(folder, out, monkeypatch, cached, *, recut_intervals=None):
    if cached is None:
        monkeypatch.delenv(native_decode_cache.ENV, raising=False)
    else:
        monkeypatch.setenv(native_decode_cache.ENV, str(cached))
    labels = json.loads((folder/'labels.json').read_text())
    save(folder/'sources.json', dict(recordings=[dict(
        id='unit', group='unit', split='train', park='Workshop', deck='example', video='native.mp4',
        receipts='receipts.json', clock_evidence='clock-evidence.json', labels='labels.json', episodes=[[24, 120]],
        **({'recut_frame_intervals':recut_intervals} if recut_intervals else {}))]))
    assert labels['source']['admission'] == 'passed'
    # The synthetic movie is too short for a supported 120-frame label window;
    # this test compares packed bytes, not episode admission.
    monkeypatch.setattr(timed_dataset, 'load_bundle', lambda path: ('unchecked', None))
    timed_dataset.pack(folder/'sources.json', out, selected_only=True,
                       frame_transform=timed_dataset.DIRECT_FRAME_TRANSFORM)
    return {p.name: p.read_bytes() for p in sorted((out/'unit').iterdir())}


def test_one_decode_reproduces_publish_verify_and_pack_bytes(tmp_path, monkeypatch, decodes):
    raw = tmp_path/'raw'
    receiver = stock_capture(raw, monkeypatch)
    # Historical route: publish, then verify_export and pack each decode again.
    assert export.publish(raw, receiver, 5000, .02)['status'] == 'passed'
    before = outputs(raw)
    uncached = pack(raw, tmp_path/'bundle-a', monkeypatch, None)
    assert len(decodes) == 3
    for name in (*OUTPUTS, '.clock-export.lock', 'sources.json'):
        (raw/name).unlink()
    decodes.clear()

    cache = tmp_path/'decode-cache'
    monkeypatch.setenv(native_decode_cache.ENV, str(cache))
    assert export.publish(raw, receiver, 5000, .02)['status'] == 'passed'
    assert outputs(raw) == before and decodes == ['raw']
    entry, = cache.iterdir()
    assert entry.stat().st_mode & 0o077 == 0
    assert export.serialize(export.verify_export(raw)) == before['labels.json'] and decodes == ['raw']
    assert pack(raw, tmp_path/'bundle-b', monkeypatch, cache) == uncached
    assert decodes == ['raw']


def test_admission_keeps_additional_rgb_for_recut_without_counting_clips(tmp_path, monkeypatch):
    raw = tmp_path/'raw'
    receiver = stock_capture(raw, monkeypatch)
    assert export.publish(raw, receiver, 5000, .02)['status'] == 'passed'
    plain, extra = tmp_path/'old', tmp_path/'extra'
    pack(raw, plain, monkeypatch, None)
    pack(raw, extra, monkeypatch, None, recut_intervals=[[10,30]])
    row, = json.loads((extra/'bundle.json').read_text())['recordings']
    assert row['episodes'] == [[24,120]] and row['packed_intervals'] == [[10,134]]
    base, kept = [np.load(p/'unit/frames.npy', mmap_mode='r') for p in (plain, extra)]
    assert not np.any(base[:24]) and np.any(kept[10:24]) and not np.any(kept[:10])
    assert np.array_equal(base[24:], kept[24:])


def test_recorded_products_equal_a_fresh_decode(tmp_path, monkeypatch):
    raw = tmp_path/'raw'
    stock_capture(raw, monkeypatch)
    monkeypatch.setenv(native_decode_cache.ENV, str(tmp_path/'cache'))
    _, pts, small, grids = cadence.read_cadence_movie(raw, 5000)
    recorded = native_decode_cache.read(raw, need=native_decode_cache.ARRAYS,
                                        witness_modules=cadence._decode_cache_modules())
    assert recorded is not None
    transform = timed_dataset.make_frame_transform(timed_dataset.DIRECT_FRAME_TRANSFORM)
    fresh = list(native_video.native_frames(raw/'native.mp4'))
    assert recorded.pts.tolist() == [t for t, _ in fresh] == pts.tolist()
    assert recorded.ticks.tolist() == [f.pts for _, f in fresh]
    assert np.array_equal(recorded.small, small) and np.array_equal(recorded.grids, grids)
    assert np.array_equal(recorded.rgb, np.stack([transform(f) for _, f in fresh]))
    monkeypatch.delenv(native_decode_cache.ENV)
    _, _, small2, grids2 = cadence.read_cadence_movie(raw, 5000)
    assert np.array_equal(small2, small) and np.array_equal(grids2, grids)


def test_changed_untrusted_or_stale_entries_are_ordinary_misses(tmp_path, monkeypatch, decodes):
    raw = tmp_path/'raw'
    stock_capture(raw, monkeypatch)
    cache = tmp_path/'cache'
    monkeypatch.setenv(native_decode_cache.ENV, str(cache))
    need = dict(need=native_decode_cache.ARRAYS, witness_modules=cadence._decode_cache_modules())
    cadence.read_cadence_movie(raw, 5000)
    entry, = cache.iterdir()
    assert native_decode_cache.read(raw, **need) is not None
    # A changed array byte fails its digest.
    small = entry/'small.npy'
    data = bytearray(small.read_bytes()); data[-1] ^= 1; small.write_bytes(data)
    assert native_decode_cache.read(raw, **need) is None
    data[-1] ^= 1; small.write_bytes(data)
    assert native_decode_cache.read(raw, **need) is not None
    # Group-writable entries are not trusted.
    small.chmod(0o664)
    assert native_decode_cache.read(raw, **need) is None
    small.chmod(0o600)
    # Changed producer code or libraries invalidate the memo.
    identity = native_decode_cache.code_identity
    monkeypatch.setattr(native_decode_cache, 'code_identity', lambda modules=(): dict(identity(modules), pyav='other'))
    assert native_decode_cache.read(raw, **need) is None
    monkeypatch.setattr(native_decode_cache, 'code_identity', identity)
    # A pack-only reader may not request witness arrays without witness code identity.
    assert native_decode_cache.read(raw, need=('pts', 'codes')) is None
    assert native_decode_cache.read(raw, need=('pts', 'ticks', 'rgb')) is not None
    # A different movie (same path) misses, and the witness itself still decodes and refuses.
    movie = raw/'native.mp4'
    original = movie.read_bytes()
    movie.write_bytes(original[:-1]+bytes([original[-1] ^ 1]))
    assert native_decode_cache.read(raw, **need) is None
    movie.write_bytes(original)
    decodes.clear()
    cadence.read_cadence_movie(raw, 5000)
    assert decodes == []  # restored exact bytes hit again
    native_decode_cache.discard(raw)
    assert not any(cache.iterdir())


def test_recorded_decode_keeps_every_saved_clock_check(tmp_path, monkeypatch, decodes):
    raw = tmp_path/'raw'
    stock_capture(raw, monkeypatch)
    monkeypatch.setenv(native_decode_cache.ENV, str(tmp_path/'cache'))
    cadence.read_cadence_movie(raw, 5000)
    saved = json.loads((raw/'native_pts.json').read_text())
    shifted = list(saved); shifted[7] += 1e-5
    (raw/'native_pts.json').write_text(json.dumps(shifted))
    decodes.clear()
    with pytest.raises(ValueError, match='decoded PTS differs'):
        cadence.read_cadence_movie(raw, 5000)
    assert decodes == []
    (raw/'native_pts.json').write_text(json.dumps(saved[:-1]))
    with pytest.raises(ValueError, match='decoded PTS differs|frame count disagree'):
        cadence.read_cadence_movie(raw, 5000)
    # Pack compares every recorded frame with the strict export clock too.
    (raw/'native_pts.json').write_text(json.dumps(saved))
    clock = json.loads((raw/'native-clock.json').read_text())
    frames = list(timed_dataset._packing_frames(raw, raw/'native.mp4', timed_dataset._saved_native_clock(raw),
                                                timed_dataset.DIRECT_FRAME_TRANSFORM))
    assert decodes == [] and [f.pts*f.time_base for _, f in frames] == [Fraction(t, 60) for t in clock['pts']]
    assert all(isinstance(f, timed_dataset._RecordedFrame) for _, f in frames)
    legacy = timed_dataset._packing_frames(raw, raw/'native.mp4', timed_dataset._saved_native_clock(raw),
                                           timed_dataset.LEGACY_FRAME_TRANSFORM)
    assert not isinstance(next(iter(legacy))[1], timed_dataset._RecordedFrame)


def test_unconfigured_cache_decodes_as_before(tmp_path, monkeypatch, decodes):
    raw = tmp_path/'raw'
    stock_capture(raw, monkeypatch)
    cadence.read_cadence_movie(raw, 5000)
    assert native_decode_cache.read(raw, need=('pts',)) is None
    assert len(decodes) == 1


def test_lazy_scope_grids_record_one_decode_for_verify_and_pack(tmp_path, monkeypatch, decodes):
    raw = tmp_path/'raw'
    receiver = stock_capture(raw, monkeypatch)
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS', '1')
    assert export.publish(raw, receiver, 5000, .02)['status'] == 'passed'
    publish_passes = len(decodes)  # primary decode plus any selected-grid prefix
    before = outputs(raw)
    uncached = pack(raw, tmp_path/'bundle-a', monkeypatch, None)
    for name in (*OUTPUTS, '.clock-export.lock', 'sources.json'):
        (raw/name).unlink()
    decodes.clear()

    cache = tmp_path/'decode-cache'
    monkeypatch.setenv(native_decode_cache.ENV, str(cache))
    assert export.publish(raw, receiver, 5000, .02)['status'] == 'passed'
    assert outputs(raw) == before and len(decodes) == publish_passes
    entry, = cache.iterdir()
    # Lazy entries hold no screenshot grids; a non-lazy witness cannot use them.
    assert not (entry/'grids.npy').exists()
    witness = dict(witness_modules=cadence._decode_cache_modules())
    assert native_decode_cache.read(raw, need=native_decode_cache.ARRAYS, **witness) is None
    assert native_decode_cache.read(raw, need=('pts', 'codes', 'small'), **witness) is not None
    decodes.clear()
    # verify_export reuses the recorded PTS, marker codes and layout images;
    # only the selected-grid prefix (if any) is decoded again.
    assert export.serialize(export.verify_export(raw)) == before['labels.json']
    assert len(decodes) == publish_passes-1
    decodes.clear()
    # Pack's own verify_export rebuilds the same selected grids; the RGB rows
    # come from the recorded decode.
    assert pack(raw, tmp_path/'bundle-b', monkeypatch, cache) == uncached
    assert len(decodes) == publish_passes-1


def test_withheld_publish_drops_the_recorded_decode(tmp_path, monkeypatch):
    raw = tmp_path/'raw'
    receiver = stock_capture(raw, monkeypatch)
    cache = tmp_path/'cache'
    monkeypatch.setenv(native_decode_cache.ENV, str(cache))
    monkeypatch.setattr(export, 'receiver_capabilities', lambda *a, **k: (_ for _ in ()).throw(ValueError('no receiver')))
    proof = export.publish(raw, receiver, 5000, .02)
    assert proof['status'] == 'withheld' and proof['reason'] == 'no receiver'
    assert not any(cache.iterdir())


def test_bounded_entries(tmp_path, monkeypatch):
    cache = tmp_path/'cache'
    monkeypatch.setenv(native_decode_cache.ENV, str(cache))
    first = tmp_path/'first'
    stock_capture(first, monkeypatch)
    cadence.read_cadence_movie(first, 5000)
    for i in range(native_decode_cache.MAX_ENTRIES):
        other = tmp_path/f'copy-{i}'
        shutil.copytree(first, other)
        cadence.read_cadence_movie(other, 5000)
    assert len(list(cache.iterdir())) == native_decode_cache.MAX_ENTRIES
    assert native_decode_cache.read(first, need=('pts',)) is None


def test_cleanup_never_touches_folders_it_did_not_make(tmp_path, monkeypatch):
    cache = tmp_path/'shared'
    monkeypatch.setenv(native_decode_cache.ENV, str(cache))
    others = [cache/f'evidence-{i}' for i in range(native_decode_cache.MAX_ENTRIES+2)]
    for folder in others:
        folder.mkdir(parents=True, mode=0o700); (folder/'native.mp4').write_bytes(b'movie')
    cache.chmod(0o700)
    stock_capture(tmp_path/'first', monkeypatch)
    cadence.read_cadence_movie(tmp_path/'first', 5000)
    assert len(list(cache.iterdir())) == len(others)+1
    assert all((folder/'native.mp4').read_bytes() == b'movie' for folder in others)
