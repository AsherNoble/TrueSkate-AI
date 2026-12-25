"""Fast local resume of *already admitted* immutable recordings.

A cache hit is not a new admission or training trust boundary. The ordinary
register path must previously have fully reproduced independent labels and
the bundle. This memo lets repeated one-take callbacks reconstruct quota from
that exact receipt without re-decoding every old movie. Every consumed byte
was hashed at cache creation; changed local file identities trigger ordinary
full verification. Final corpus assembly always independently re-verifies.
"""
from functools import lru_cache
import ast
import hashlib
import os
from pathlib import Path
import stat

from collect_timed_pico_capture import file_hash,load,save
from prior_pilot_smoke import smoke_material
from trueskate_ai.control import pico_timed_path as timed

SCHEMA='recursive-admitted-resume-v1'


def semantic_hash(path, *, omit_functions=(), omit_methods=(), only_functions=None):
    tree=ast.parse(Path(path).read_text())
    if only_functions is not None:
        functions=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in only_functions]
        if {node.name for node in functions}!=set(only_functions):raise ValueError('missing semantic comparison function')
        names={node.id for fn in functions for node in ast.walk(fn) if isinstance(node,ast.Name)}
        # Relevant imported aliases and constants are part of the code
        # projection too; adding unrelated consumer imports is harmless.
        bindings=[]
        for node in tree.body:
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                node.names=[alias for alias in node.names if (alias.asname or alias.name.split('.')[0]) in names]
                if node.names:bindings.append(node)
            elif isinstance(node,(ast.Assign,ast.AnnAssign)):
                targets=node.targets if isinstance(node,ast.Assign) else [node.target]
                if any(isinstance(target,ast.Name) and target.id in names for target in targets):bindings.append(node)
        tree.body=[*bindings,*functions]
    tree.body=[node for node in tree.body if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) or node.name not in omit_functions]
    for node in tree.body:
        if isinstance(node,ast.ClassDef):
            node.body=[member for member in node.body if not isinstance(member,(ast.FunctionDef,ast.AsyncFunctionDef))
                       or (node.name,member.name) not in omit_methods]
    return hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()


def _module_file(name):
    # Locate the module's source without executing it: importing
    # timed_dataset only for its path costs ~5.5 s of torch import per callback.
    import importlib.util,sys
    module=sys.modules.get(name)
    if module is not None:return Path(module.__file__)
    spec=importlib.util.find_spec(name)
    if spec is None or not spec.origin or not spec.has_location:raise ValueError('admission code module not found: '+name)
    return Path(spec.origin)


def _code_paths():
    from xr2_timed_paths import export_game_labels, direct_touch_clock, analyze
    from trueskate_ai.collection import skateboards
    from trueskate_ai.control import pico_timed_path
    files=[Path(__file__),Path(__file__).with_name('run_timed_pico_campaign.py'),
           Path(__file__).with_name('prior_pilot_smoke.py'),
           *(Path(m.__file__) for m in (export_game_labels,direct_touch_clock,analyze)),
           _module_file('trueskate_ai.idm.timed_dataset'),
           *(Path(m.__file__) for m in (skateboards,pico_timed_path))]
    return {p.name:p.resolve() for p in files}


def _semantic_file(name,path):
    if name=='run_timed_pico_campaign.py':
        # The scheduling loop and CLI do not run in the worker's register().
        return semantic_hash(path,omit_functions=('run','main'))
    if name=='campaign_admitted_resume.py':
        # Keep snapshot, exact material and bundle identity verification;
        # ignore cache persistence/lookup machinery and its own fingerprint.
        return semantic_hash(path,only_functions=('snapshot','verify_bundle_identity','signature'))
    return file_hash(path)


@lru_cache(maxsize=1)
def code_identity():
    from xr2_timed_paths.frame_witness import cadence
    from xr2_timed_paths import workshop_bookends
    witness=cadence._diagnostic_code_identity()
    # Bookends.activate performs live phone switching only. Independent
    # reconstruction uses lifecycle_windows, not that acquisition method.
    witness['sources'][workshop_bookends.__name__]=semantic_hash(Path(workshop_bookends.__file__),
        omit_methods=(('Bookends','activate'),))
    return dict(profile='admission-semantic-v1',release_root=str(Path(__file__).resolve().parents[2]),witness_code=witness,
                files={name:_semantic_file(name,p) for name,p in _code_paths().items()})


def _legacy_root(saved):
    paths={Path(p).name:Path(p) for p in saved['files'] if Path(p).is_absolute()}
    memo=paths['campaign_admitted_resume.py'];root=memo.parents[2]
    if memo!=root/'scripts'/'ops'/'campaign_admitted_resume.py':raise ValueError('unexpected archived release layout')
    return root,paths


def code_matches(saved,current=None):
    if current is None:current=code_identity()
    if saved==current:return True
    if saved.get('profile')==current.get('profile')=='admission-semantic-v1':
        return {k:v for k,v in saved.items() if k!='release_root'}=={k:v for k,v in current.items() if k!='release_root'}
    if saved.get('profile') or current.get('profile')!='admission-semantic-v1':return False
    # Legacy worker/cache receipts recorded actual whole-file hashes keyed
    # by release path. Verify archived bytes before comparing only the
    # expressly enumerated non-admission differences. No archive, no reuse.
    try:
        root,paths=_legacy_root(saved)
        present=_code_paths()
        if set(paths)!=set(present) or len(paths)!=len(saved['files']):return False
        for name,old in paths.items():
            current_path=present[name];current_root=present['campaign_admitted_resume.py'].parents[2]
            if old!=root/current_path.relative_to(current_root):return False
            expected=saved['files'][str(old)]
            if expected==file_hash(current_path):continue
            if file_hash(old)!=expected or _semantic_file(name,old)!=current['files'][name]:return False
        from xr2_timed_paths.frame_witness import cadence
        from xr2_timed_paths import workshop_bookends
        witness=cadence._diagnostic_code_identity()
        old_witness=saved['witness_code'];module=workshop_bookends.__name__
        old_source=old_witness['sources'][module]
        if old_source!=witness['sources'][module]:
            old=root/'scripts'/'ops'/'xr2_timed_paths'/'workshop_bookends.py'
            if file_hash(old)!=old_source or semantic_hash(old,omit_methods=(('Bookends','activate'),))!=current['witness_code']['sources'][module]:return False
            witness['sources'][module]=old_source
        return old_witness==witness
    except (OSError,ValueError,KeyError,TypeError,SyntaxError):return False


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
        if (row['schema']!=SCHEMA or row['entry']!=entry or not code_matches(row['code'])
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


def write(root,folder,entry,admission,*,checked=None):
    if admission.get('status')!='admitted':raise ValueError('resume cache needs an ordinary positive registration')
    row=dict(schema=SCHEMA,entry=entry,admission=admission,code=code_identity(),**(checked if checked is not None else snapshot(folder,entry,admission)))
    try:save(location(root,entry['id']),row)
    except (OSError,ValueError):
        # An unavailable cache does not weaken the ordinary registration.
        pass


@lru_cache(maxsize=16)
def _migration_attempts(audit,attempt_digest,manifest_before,manifest_after):
    audit=Path(audit)
    receipt=load(audit/'migration.json')
    row=receipt['migration']
    if (receipt['status']!='committed' or row.get('insertion_mode')!='continuous-before-unused-v1'
            or row['old_attempts_sha256']!=attempt_digest or row['old_manifest_sha256']!=manifest_before
            or row['new_manifest_sha256']!=manifest_after
            or file_hash(audit/'old-attempts.json')!=attempt_digest
            or file_hash(audit/'manifest-before.json')!=manifest_before
            or file_hash(audit/'manifest-after.json')!=manifest_after
            or file_hash(audit/'campaign-before.json')!=receipt['ledger_before_sha256']
            or file_hash(audit/'campaign-after.json')!=receipt['ledger_after_sha256']):
        raise ValueError('committed continuous migration audit differs')
    return row,load(audit/'old-attempts.json'),load(audit/'campaign-before.json')


def bootstrap(root,folder,entry,state,*,remaining,cap):
    """Reconstruct only an existing terminal admitted recording from exact bytes.

    A committed migration supplies an additional retained binding where
    available. Otherwise the prior ordinary terminal ledger admission and
    its immutable receipt/bundle are the boundary; new/pending rows cannot
    enter this path. Final assembly still independently reconstructs every
    witness. No new label or episode admission happens here.
    """
    root,folder=Path(root).resolve(),Path(folder).resolve();rid=entry['id']
    if state.get('recordings',{}).get(rid)!='admitted':return None
    bound=None;promotion=None
    for migration in reversed(state.get('manifest_migrations',[])):
        if migration.get('insertion_mode')!='continuous-before-unused-v1':continue
        audit=(root/migration['audit_dir']).resolve()
        if not audit.is_relative_to(root):raise ValueError('continuous migration audit escapes campaign')
        row,attempts,old_state=_migration_attempts(str(audit),migration['old_attempts_sha256'],
            migration['old_manifest_sha256'],migration['new_manifest_sha256'])
        if row!=migration:raise ValueError('continuous migration ledger audit differs')
        candidate=attempts.get(rid)
        if candidate and candidate.get('status')=='admitted' and old_state['recordings'].get(rid)=='admitted':
            bound=candidate;break
        promoted=row.get('promoted_smoke')
        if promoted and promoted['id']==rid:
            promotion=promoted;break
    admission=load(folder/'admission.json')
    if (admission.get('schema')!='pico-timed-capture-admission-v1' or admission.get('status')!='admitted'
            or admission.get('id')!=rid or not 1<=len(admission['episodes'])<=cap
            or remaining is not None and len(admission['episodes'])>remaining):
        raise ValueError('existing terminal admission receipt differs from residual quota')
    checked=snapshot(folder,entry,admission);raw=checked['material']['raw_sha256']
    if bound:
        if (raw['admission.json']!=bound['admission_sha256']
                or checked['material']['source_plan_sha256']!=bound['source_plan_sha256']
                or any(raw.get(name)!=digest for name,digest in bound['source_sha256'].items())):
            raise ValueError('previously admitted continuous migration raw binding differs')
    elif promotion and (raw['admission.json']!=promotion['target_proof']['admission_sha256']
          or checked['material']!=promotion['target_proof']['material']
          or checked['material']['source_plan_sha256']!=promotion['source_plan_sha256']):
        raise ValueError('promoted continuous smoke source binding differs')
    verify_bundle_identity(folder,entry,admission)
    write(root,folder,entry,admission,checked=checked)
    return admission


def verify_bundle_identity(folder,entry,admission):
    """Recheck exact ordinary registered bundle/labels/PTS without native movie decode."""
    from trueskate_ai.idm.timed_dataset import load_bundle,episode_selection
    from trueskate_ai.collection.skateboards import condition
    import numpy as np
    rid=entry['id']
    identity,records=load_bundle(folder/'admitted-bundle'/'bundle.json')
    if len(records)!=1 or identity!=admission['bundle_digest']:
        raise ValueError('previously admitted immutable bundle differs')
    row,_,pts,labels=records[0];plan=load(Path(entry['plan']))
    if (tuple(row[k] for k in ('id','group','split','park','episodes'))!=(rid,rid,plan['split'],entry['park'],admission['episodes'])
            or condition(row)!=condition(entry) or labels!=load(folder/'labels.json')
            or episode_selection(row)!=episode_selection(admission)
            or any(admission[k]!=labels['source'][k] for k in ('video_sha256','receipts_sha256','clock_evidence_sha256'))
            or not np.array_equal(pts,np.rint(np.asarray(load(folder/'native_pts.json'))*1e6))):
        raise ValueError('previously admitted immutable bundle membership differs')
    return identity
