"""Exact opt-in memo of a passed round-epoch binding check.

`recursive_round.validate_binding` re-reads and re-hashes the isolated round
qualification (smoke movies, receiver, images) on every campaign callback:
about 20 s of a ~130 s take on the rig. The qualification folders never change
after binding. A full check records every file it opened and every directory
it listed, plus the parent folder of each, with their exact stat identity
(device, inode, size, mtime_ns, ctime_ns). A later check under the same ledger
proof, manifest bytes and binding code is skipped only while every recorded
identity is unchanged, and never for longer than MAX_AGE_S; any change, a
missing file, a different proof or an expired memo runs the full check again.
Opt-in with TRUESKATE_ROUND_BINDING_MEMO=<private directory>.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import threading
import time

from collect_timed_pico_capture import file_hash, load, save

ENV = 'TRUESKATE_ROUND_BINDING_MEMO'
SCHEMA = 'round-binding-memo-v1'
MAX_AGE_S = 6 * 3600
_recording = threading.local()
_hooked = False


def _hook(event, args):
    seen = getattr(_recording, 'paths', None)
    if seen is None:
        return
    if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        mode = args[1] if len(args) > 1 else 'r'
        if isinstance(mode, str) and any(c in mode for c in 'wax+'):
            return
        seen.add(os.fsdecode(args[0]))
    elif event in ('os.listdir', 'os.scandir') and args and isinstance(args[0], (str, bytes, os.PathLike)):
        seen.add(os.fsdecode(args[0]))


def identity(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
        return None
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def directory():
    value = os.environ.get(ENV)
    if not value:
        return None
    root = Path(value).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = root.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o022:
        raise ValueError('untrusted round binding memo directory')
    return root


def key(manifest, proof, code_files):
    material = dict(schema=SCHEMA, manifest_sha256=file_hash(Path(manifest)), proof=proof, python=sys.version,
                    code={str(p): file_hash(Path(p)) for p in code_files})
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


def memoized(manifest, proof, check, code_files, *, now=time.time):
    """Run check() (raises on failure) unless an exact unexpired memo matches."""
    root = directory()
    if root is None:
        return check()
    digest = key(manifest, proof, code_files)
    path = root / f'{digest}.json'
    if path.is_file():
        try:
            row = load(path)
            if (row.get('schema') == SCHEMA and row.get('key') == digest and 0 <= now() - row['checked_epoch_s'] <= MAX_AGE_S
                    and row['files'] and all(identity(p) == v for p, v in row['files'].items())):
                return proof
        except (OSError, ValueError, KeyError, TypeError):
            pass
    global _hooked
    if not _hooked:
        sys.addaudithook(_hook)
        _hooked = True
    _recording.paths = set()
    try:
        result = check()
        paths = set(_recording.paths)
    finally:
        _recording.paths = None
    paths |= {str(Path(p).parent) for p in paths}
    paths |= {str(p) for p in code_files}
    files = {p: identity(p) for p in sorted(paths)}
    files = {p: v for p, v in files.items() if v is not None}
    save(path, dict(schema=SCHEMA, key=digest, checked_epoch_s=now(), files=files))
    return result
