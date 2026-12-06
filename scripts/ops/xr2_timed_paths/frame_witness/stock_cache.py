"""Opt-in local memo of a previously reproduced positive stock frame witness.

This caches only the native display-clock decode, never label admission. Each
reuse independently reruns receipt, receiver, touch and label reconstruction.
Cache material is all inputs consumed by cadence.verify_stock, including the
exact decoder/clock code and library versions. New recordings always decode.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

from . import cadence
from ..acquisition_clock import digest, load

ENV='TRUESKATE_STOCK_WITNESS_CACHE'
SCHEMA='xr2-verified-stock-frame-witness-cache-v1'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def material(folder,max_time_us):
    folder=Path(folder).resolve()
    capture=load(folder/'capture.json')
    if (capture.get('status')!='captured' or capture.get('frame_witness_source')!=cadence.SOURCE
            or capture.get('touch_anchors') is not True):
        raise ValueError('not a completed stock-cadence recording')
    # Conflicts are significant even though no conflicting file is consumed.
    from ..replaykit.stock import MANIFEST
    if any((folder/name).exists() or (folder/name).is_symlink()
           for name in ('game-coast.json','broadcast','frame-witnesses.json',MANIFEST)):
        raise ValueError('conflicting current stock witness mode')
    marker=load(folder/'marker-bookends.json')
    log=marker.get('phone_log','phone.jsonl')
    if not log or Path(log).name!=log:
        raise ValueError('invalid stock marker log path')
    names={'recording.json','export.json','native.mp4','native_pts.json','marker-bookends.json',
           'capture.json','scene.json','events.jsonl','before-dispatch.png','phone-clock.jsonl',
           cadence.MANIFEST,log}
    names.update('cadence-prelude/'+name for name in ('push-intent.json','push-response.json','before-dispatch.png'))
    names.update('switch-instruments/'+name for name in
                 ('display.ktrace','status.json','graphics-codes.json','timebase.json','timebase-after.json'))
    raw={}
    for name in sorted(names):
        path=(folder/name).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise ValueError('missing or external stock frame witness input: '+name)
        raw[name]=digest(path)
    return dict(folder=str(folder),max_time_us=max_time_us,raw_sha256=raw,
                code=cadence._diagnostic_code_identity(),cache_code_sha256=digest(Path(__file__)))


def context(folder,max_time_us):
    """Unconfigured, unavailable or untrusted cache is an ordinary decode, not admission."""
    location=os.environ.get(ENV)
    if not location:
        return None
    try:
        root=Path(location)
        root.mkdir(mode=0o700,parents=True,exist_ok=True)
        st=root.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid!=os.geteuid() or st.st_mode&0o022:
            return None
        checked=material(folder,max_time_us)
        key=fingerprint([checked['folder'],max_time_us])
        return root/(key+'.json'),checked
    except (OSError,ValueError,KeyError,TypeError):
        return None


def read(context,saved):
    if context is None or not isinstance(saved,dict):
        return None
    path,checked=context
    try:
        st=path.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.geteuid() or st.st_mode&0o022:
            return None
        row=load(path)
        result=row['result']
        if (row['schema']!=SCHEMA or row['material']!=checked or result!=saved
                or row['result_sha256']!=fingerprint(result)):
            return None
        return result
    except (OSError,ValueError,KeyError,TypeError):
        return None


def unchanged(context):
    if context is None:
        return False
    _,checked=context
    try:
        return material(Path(checked['folder']),checked['max_time_us'])==checked
    except (OSError,ValueError,KeyError,TypeError):
        return False


def write(context,result):
    """Called only after an ordinary complete compute/publish or exact proof reproduction."""
    if context is None or not isinstance(result,dict) or not unchanged(context):
        return
    path,checked=context
    row=dict(schema=SCHEMA,material=checked,result=result,result_sha256=fingerprint(result))
    try:
        with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix='stock-witness-',suffix='.tmp',delete=False) as stream:
            staging=Path(stream.name)
            try:
                json.dump(row,stream,sort_keys=True,separators=(',',':'),allow_nan=False)
                stream.write('\n');stream.flush();os.fsync(stream.fileno())
                staging.replace(path)
            finally:
                staging.unlink(missing_ok=True)
    except OSError:
        # The cache is never necessary to reproduce a positive receipt.
        pass
