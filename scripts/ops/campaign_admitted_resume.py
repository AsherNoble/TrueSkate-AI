"""Fast local resume of *already admitted* immutable recordings.

A cache hit is not a new admission or training trust boundary. The ordinary
register path must previously have fully reproduced independent labels and
the bundle. This memo lets repeated one-take callbacks reconstruct quota from
that exact receipt without re-decoding every old movie. Every consumed byte
was hashed at cache creation; changed local file identities trigger ordinary
full verification. Final corpus assembly always independently re-verifies.
"""
from functools import lru_cache
import os
from pathlib import Path
import stat

from collect_timed_pico_capture import file_hash,load,save
from prior_pilot_smoke import smoke_material
from trueskate_ai.control import pico_timed_path as timed

SCHEMA='recursive-admitted-resume-v1'


@lru_cache(maxsize=1)
def code_identity():
    from xr2_timed_paths.frame_witness import cadence
    from xr2_timed_paths import export_game_labels, direct_touch_clock, analyze
    from trueskate_ai.model1 import timed_dataset
    from trueskate_ai.collection import skateboards
    from trueskate_ai.control import pico_timed_path
    files=[Path(__file__),Path(__file__).with_name('run_timed_pico_campaign.py'),
           Path(__file__).with_name('prior_pilot_smoke.py'),
           *(Path(m.__file__) for m in (export_game_labels,direct_touch_clock,analyze,timed_dataset,skateboards,pico_timed_path))]
    return dict(witness_code=cadence._diagnostic_code_identity(),files={str(p.resolve()):file_hash(p) for p in files})


def trusted(path,kind):
    st=path.lstat()
    return kind(st.st_mode) and st.st_uid==os.geteuid() and not st.st_mode&0o022


def location(root,rid):
    folder=root/'.admitted-resume-v1'
    folder.mkdir(mode=0o700,exist_ok=True)
    if not trusted(folder,stat.S_ISDIR):raise ValueError('untrusted admitted resume cache directory')
    return folder/(rid+'.json')


def signature(path):
    st=path.lstat()
    if not stat.S_ISREG(st.st_mode):raise ValueError('admitted evidence is no longer a regular file')
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]


def snapshot(folder,entry,admission):
    plan=Path(entry['plan']).resolve()
    expected_step=timed.physical_step(load(plan),require_version=True)
    material=smoke_material(folder,entry,admission,expected_step=expected_step)
    files={str((folder/name).resolve()):digest for name,digest in material['raw_sha256'].items()}
    for receiver in material['receivers']:
        files.update({str((Path(receiver['path'])/name).resolve()):digest for name,digest in receiver['sha256'].items()})
    files[str(plan)]=material['source_plan_sha256']
    park=Path(entry['park_reference']).resolve();scene=load(folder/'scene.json')
    files[str(park)]=scene['park']['reference_sha256']
    if entry.get('deck_reference'):
        deck=Path(entry['deck_reference']).resolve();files[str(deck)]=scene['deck']['reference_sha256']
    # Catch concurrent changes while binding exact bytes once. Future resume
    # checks inexpensive inode/time/size identities, not repeated 250MB reads.
    before={p:signature(Path(p)) for p in files}
    if any(file_hash(Path(p))!=digest for p,digest in files.items()) or before!={p:signature(Path(p)) for p in files}:
        raise ValueError('admitted raw source changed during resume cache creation')
    return dict(files=files,stat=before,material=material)


def read(root,folder,entry,*,remaining,cap):
    try:
        path=location(root,entry['id'])
        if not path.is_file() or not trusted(path,stat.S_ISREG):return None
        row=load(path)
        if (row['schema']!=SCHEMA or row['entry']!=entry or row['code']!=code_identity()
                or not row.get('stat') or set(row['files'])!=set(row['stat'])
                or row['stat']!={p:signature(Path(p)) for p in row['stat']}):
            return None
        required=('native.mp4','capture.json','receipts.json','clock-evidence.json','labels.json','cleanup.json',
                  'recording.json','plan.json','admission.json','admitted-bundle/bundle.json')
        if not all(str((folder/name).resolve()) in row['files'] for name in required):
            return None
        if not all(str(Path(entry[name]).resolve()) in row['files'] for name in ('plan','park_reference')):
            return None
        admission=load(folder/'admission.json')
        if (admission!=row['admission'] or admission['id']!=entry['id']
                or admission['schema']!='pico-timed-capture-admission-v1' or admission['status']!='admitted'
                or row['files'][str((folder/'admission.json').resolve())]!=file_hash(folder/'admission.json')
                or not 1<=len(admission['episodes'])<=cap
                or remaining is not None and len(admission['episodes'])>remaining):
            return None
        return admission
    except (OSError,ValueError,KeyError,TypeError):
        # A stale memo is not a failure or admission; independently reverify.
        return None


def write(root,folder,entry,admission):
    if admission.get('status')!='admitted':raise ValueError('resume cache needs an ordinary positive registration')
    row=dict(schema=SCHEMA,entry=entry,admission=admission,code=code_identity(),**snapshot(folder,entry,admission))
    try:save(location(root,entry['id']),row)
    except (OSError,ValueError):
        # An unavailable cache does not weaken the ordinary registration.
        pass
