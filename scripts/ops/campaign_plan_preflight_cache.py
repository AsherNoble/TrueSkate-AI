"""Exact opt-in memo of already verified finite campaign source plans.

Every callback reads and hashes current source bytes and still performs
manifest identity, ordering and split checks. The physical collector always
runs normal current-plan preflight independently before dispatch.
"""
from functools import lru_cache
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import stat
import sys

from collect_timed_pico_capture import file_hash,load,save,verify_plan

ENV='TRUESKATE_PLAN_PREFLIGHT_CACHE'
SCHEMA='recursive-plan-preflight-cache-v1'


@lru_cache(maxsize=1)
def code_identity():
    from trueskate_ai.collection import pico_training_schedule,pico_gestures
    from trueskate_ai.control import pico_timed_path,pico_protocol,live_touch
    from trueskate_ai.model2 import execution_trace,pico_adapter
    from trueskate_ai.data import control_hitboxes,usable_region
    modules=(pico_training_schedule,pico_gestures,pico_timed_path,pico_protocol,live_touch,
             execution_trace,pico_adapter,control_hitboxes,usable_region)
    import numpy as np
    result=dict(python=sys.version,numpy=np.__version__,verify_plan=hashlib.sha256(inspect.getsource(verify_plan).encode()).hexdigest(),
                modules={m.__name__:file_hash(Path(m.__file__)) for m in modules},
                cache=file_hash(Path(__file__)))
    return hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()


def trusted(path,kind):
    st=path.lstat()
    return kind(st.st_mode) and st.st_uid==os.geteuid() and not st.st_mode&0o022


class PlanCache:
    def __init__(self,directory):
        self.root=Path(directory).resolve();self.root.mkdir(mode=0o700,parents=True,exist_ok=True)
        if not trusted(self.root,stat.S_ISDIR):raise ValueError('untrusted plan preflight cache directory')
        self.code=code_identity();self.path=self.root/f'{self.code}.json';self.old=self._read()
        self.new=set()

    def _read(self):
        if not self.path.exists():return set()
        if not trusted(self.path,stat.S_ISREG):return set()
        try:
            row=load(self.path)
            if row.get('schema')!=SCHEMA or row.get('code')!=self.code:return set()
            values=row['verified_plan_sha256']
            if not isinstance(values,list) or any(not isinstance(x,str) or len(x)!=64 for x in values):return set()
            return set(values)
        except (OSError,ValueError,KeyError,TypeError):
            return set()

    def verify(self,raw,plan,validator):
        digest=hashlib.sha256(raw).hexdigest()
        if digest not in self.old and digest not in self.new:
            validator(plan)
            self.new.add(digest)

    def flush(self):
        if not self.new:return
        try:
            with (self.root/'cache.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                values=self._read()|self.old|self.new
                save(self.path,dict(schema=SCHEMA,code=self.code,verified_plan_sha256=sorted(values)))
        except OSError:
            return
        self.old=values;self.new.clear()


def open_cache():
    directory=os.environ.get(ENV)
    if not directory:return None
    try:return PlanCache(directory)
    except (OSError,ValueError):return None
