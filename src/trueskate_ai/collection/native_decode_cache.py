"""Opt-in local memo of one strict PyAV native decode, shared by later passes.

The stock witness pass (publish) already decodes every native frame. With
TRUESKATE_NATIVE_DECODE_CACHE set to a trusted owner-only directory, that pass
also records, for every frame, the exact products later passes would decode
again: PyAV PTS/time base/size, the 200x432 marker code, the 207x448 layout
image, the screenshot grid (unless lazy scope grids defer it) and the
128x288 RGB packing frame. verify_export
then reruns the complete witness, receipt, receiver and label reconstruction
on these same products, and pack copies the same RGB rows, without decoding.

The memo replaces decoding only. Every check made on decoded frames (saved
PTS, frame count, size, strict ffprobe clock) is still made on the recorded
values. An entry is bound to the exact native.mp4 bytes, the producing code
and library versions and per-array SHA-256; anything missing, changed,
untrusted or unreadable is an ordinary miss and the caller decodes as before.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile

import numpy as np

ENV = 'TRUESKATE_NATIVE_DECODE_CACHE'
SCHEMA = 'native-decode-products-cache-v1'
MAX_ENTRIES = 4
ENTRY_NAME = re.compile('[0-9a-f]{32}')
MARKER_TOP_FRACTION = .12
ARRAYS = ('pts', 'ticks', 'codes', 'small', 'grids', 'rgb')


def _digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _trusted(path, kind):
    st = path.lstat()
    return kind(st.st_mode) and st.st_uid == os.geteuid() and not st.st_mode & 0o022


def root():
    """The configured trusted cache directory, or None (cache disabled)."""
    location = os.environ.get(ENV)
    if not location:
        return None
    try:
        path = Path(location)
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        return path if _trusted(path, stat.S_ISDIR) else None
    except OSError:
        return None


def code_identity(extra_modules=()):
    """Source and library identity of every function that produces a cached array."""
    import av
    import cv2
    from trueskate_ai.collection import native_video
    from trueskate_ai.idm import timed_dataset
    modules = (sys.modules[__name__], native_video, timed_dataset, *extra_modules)
    return dict(sources={m.__name__: _digest(m.__file__) for m in modules},
                python=sys.version, numpy=np.__version__, opencv=cv2.__version__, pyav=av.__version__,
                av_libraries={k: list(v) for k, v in av.library_versions.items()})


def _entry(folder):
    base = root()
    if base is None:
        return None
    folder = Path(folder).resolve()
    key = hashlib.sha256(str(folder).encode()).hexdigest()[:32]
    return base / key


def _movie(folder):
    export = json.loads((Path(folder) / 'export.json').read_text())
    return dict(sha256=export['sha256'], bytes=export['bytes'])


def discard(folder):
    """Drop this recording's entry once no later pass needs it. Never raises."""
    try:
        entry = _entry(folder)
        if entry is not None and entry.exists():
            shutil.rmtree(entry, ignore_errors=True)
    except (OSError, ValueError, KeyError):
        pass


def _valid_scenery(values, n):
    return (isinstance(values, np.ndarray) and n >= 2 and values.shape == (n-1, 4)
            and values.dtype == np.float64 and np.isfinite(values).all()
            and (values >= 0).all() and (values <= 255).all())


class Writer:
    """Collect one decode's per-frame products; publish them atomically on success."""

    def __init__(self, folder, frames, witness_modules):
        from trueskate_ai.idm.timed_dataset import DIRECT_FRAME_TRANSFORM, FRAME_SHAPE, make_frame_transform
        self.folder = Path(folder).resolve()
        self.entry = _entry(self.folder)
        if self.entry is None:
            raise ValueError('native decode cache is not configured')
        self.movie = _movie(self.folder)
        self.code = code_identity(witness_modules)
        self.transform_name = DIRECT_FRAME_TRANSFORM
        self.transform = make_frame_transform(DIRECT_FRAME_TRANSFORM)
        self.staging = Path(tempfile.mkdtemp(dir=self.entry.parent, prefix='.staging-'))
        # The caller's decoder refuses any frame beyond the saved native clock,
        # so the saved frame count bounds the RGB array. Rows are appended to
        # the file, not held in a writable memory map, so they add no resident
        # memory to the decode.
        self.frames, self.frame_shape = frames, tuple(FRAME_SHAPE)
        self.rgb = (self.staging / 'rgb.npy').open('wb')
        np.lib.format.write_array_header_1_0(self.rgb, dict(descr=np.lib.format.dtype_to_descr(np.dtype(np.uint8)),
                                                            fortran_order=False, shape=(frames, *FRAME_SHAPE)))
        self.pts, self.ticks, self.size, self.time_base = [], [], None, None
        self.valid = True

    def frame(self, frame):
        """Record one decoded frame (called once per frame, in decode order)."""
        if not self.valid:
            return
        if frame.pts is None or frame.time_base is None or len(self.pts) >= self.frames:
            self.valid = False
            return
        tb, size = str(frame.time_base), (frame.width, frame.height)
        if self.time_base is None:
            self.time_base, self.size = tb, size
        elif (tb, size) != (self.time_base, self.size):
            self.valid = False
            return
        try:
            row = np.ascontiguousarray(self.transform(frame), dtype=np.uint8)
            if row.shape != self.frame_shape:
                raise ValueError('unexpected RGB packing frame shape')
            self.rgb.write(row.data)
        except Exception:  # A memo failure never changes the decode's own outcome.
            self.valid = False
            return
        self.pts.append(frame.time)
        self.ticks.append(int(frame.pts))

    def abort(self):
        if self.rgb is not None:
            self.rgb.close()
        self.rgb = None
        shutil.rmtree(self.staging, ignore_errors=True)

    def commit(self, codes, small, grids, *, scenery=None, check_source=None):
        """Publish after the complete verified decode. Any failure leaves no entry.

        grids=None (lazy scope grids) records no screenshot grids: the entry
        then serves PTS, marker codes, layout images and RGB, and a later
        witness rebuilds only its selected grids from the movie as before.
        For explicitly selected stock absolute capture, scenery holds the
        exact four float64 differences per edge instead of layout pixels.
        """
        try:
            n = len(self.pts)
            if (not self.valid or n < 2 or n != self.frames or len(codes) != n
                    or (small is None) == (scenery is None)
                    or (small is not None and len(small) != n)
                    or (scenery is not None and not _valid_scenery(scenery, n))
                    or (grids is not None and len(grids) != n) or _movie(self.folder) != self.movie):
                return self.abort()
            self.rgb.close()
            self.rgb = None
            arrays = dict(pts=np.asarray(self.pts, dtype=np.float64), ticks=np.asarray(self.ticks, dtype=np.int64),
                          codes=np.asarray([-1 if c is None else c for c in codes], dtype=np.int64))
            if scenery is None:
                arrays['small'] = small
            else:
                arrays['scenery'] = scenery
            if grids is not None:
                arrays['grids'] = grids
            for name, value in arrays.items():
                np.save(self.staging / f'{name}.npy', value, allow_pickle=False)
            sha = {}
            for name in (*arrays, 'rgb'):
                with (self.staging / f'{name}.npy').open('rb') as handle:
                    os.fsync(handle.fileno())
                sha[name] = _digest(self.staging / f'{name}.npy')
            meta = dict(schema=SCHEMA, folder=str(self.folder), movie=self.movie, code=self.code,
                        time_base=self.time_base, width=self.size[0], height=self.size[1], frames=n,
                        marker_top_fraction=MARKER_TOP_FRACTION, rgb_transform=self.transform_name, sha256=sha)
            (self.staging / 'meta.json').write_text(json.dumps(meta, sort_keys=True))
            if check_source is not None:
                check_source()
            if self.entry.exists():
                shutil.rmtree(self.entry)
            if check_source is not None:
                check_source()
            self.staging.rename(self.entry)
            _evict(self.entry)
        except (OSError, ValueError, TypeError):
            self.abort()


def _evict(keep):
    """Bound disk use: keep at most MAX_ENTRIES newest entries, touching nothing else."""
    try:
        entries = [p for p in keep.parent.iterdir() if ENTRY_NAME.fullmatch(p.name) and p.is_dir()]
        entries.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for old in entries[MAX_ENTRIES:]:
            if old != keep:
                shutil.rmtree(old, ignore_errors=True)
    except OSError:
        pass


class Products:
    """Verified per-frame products of one recorded strict PyAV decode."""

    def __init__(self, meta, arrays):
        self.meta = meta
        self.time_base, self.width, self.height = meta['time_base'], meta['width'], meta['height']
        self.pts = arrays['pts']
        self.ticks = arrays.get('ticks')
        self.codes = arrays.get('codes')
        self.small = arrays.get('small')
        self.scenery = arrays.get('scenery')
        self.grids = arrays.get('grids')
        self.rgb = arrays.get('rgb')

    def rgb_rows(self):
        """Yield the recorded RGB rows in order, read sequentially rather than mapped.

        Reading row by row keeps the 128x288 RGB array out of resident memory
        while pack writes its own frames.
        """
        rows = self.rgb
        if rows.dtype != np.uint8 or not rows.flags.c_contiguous:
            raise ValueError('recorded RGB has an unexpected layout')
        with open(rows.filename, 'rb') as handle:
            handle.seek(rows.offset)
            for _ in range(len(rows)):
                row = np.empty(rows.shape[1:], dtype=np.uint8)
                if handle.readinto(row.data) != row.nbytes:
                    raise ValueError('recorded RGB ended early')
                yield row

    def marker_codes(self):
        return [None if c < 0 else int(c) for c in self.codes.tolist()]


def read(folder, *, need, witness_modules=None):
    """Return Products with arrays `need` if the entry exactly matches, else None.

    witness_modules: also require the witness-producing modules to match
    (marker codes, layout images and grids). Without it, only the decoder and
    RGB transform identities are checked, so only pts/ticks/rgb may be needed.
    """
    try:
        entry = _entry(folder)
        if entry is None or not entry.is_dir() or not _trusted(entry, stat.S_ISDIR):
            return None
        meta_path = entry / 'meta.json'
        if not _trusted(meta_path, stat.S_ISREG):
            return None
        meta = json.loads(meta_path.read_text())
        from trueskate_ai.idm.timed_dataset import DIRECT_FRAME_TRANSFORM
        current = code_identity(witness_modules or ())
        saved = meta['code']
        if witness_modules is None:
            saved = dict(saved, sources={k: v for k, v in saved['sources'].items() if k in current['sources']})
        if (meta['schema'] != SCHEMA or meta['folder'] != str(Path(folder).resolve())
                or meta['movie'] != _movie(folder) or saved != current
                or meta['marker_top_fraction'] != MARKER_TOP_FRACTION
                or meta['rgb_transform'] != DIRECT_FRAME_TRANSFORM
                or _digest(Path(folder) / 'native.mp4') != meta['movie']['sha256']):
            return None
        if witness_modules is None and not set(need) <= {'pts', 'ticks', 'rgb'}:
            return None
        arrays = {}
        for name in need:
            if name not in meta['sha256']:
                return None
            path = entry / f'{name}.npy'
            if not _trusted(path, stat.S_ISREG) or _digest(path) != meta['sha256'][name]:
                return None
            arrays[name] = np.load(path, mmap_mode='r' if name == 'rgb' else None, allow_pickle=False)
            if name == 'scenery':
                if not _valid_scenery(arrays[name], meta['frames']):
                    return None
            elif len(arrays[name]) != meta['frames']:
                return None
        return Products(meta, arrays)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
