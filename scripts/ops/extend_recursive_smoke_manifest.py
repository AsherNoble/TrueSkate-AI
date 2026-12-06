#!/usr/bin/env python3
"""Version the finite pilot manifest for two authorized asymmetric smoke attempts.

Existing rows, raw folders and admission evidence never move or disappear.
Only new explicit asymmetric plan IDs are inserted after the last attempted
first-cell row. Under the ordinary campaign lock we retain exact before/after
manifest and ledger snapshots and atomically bind the ledger to the new version.
"""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from collect_timed_pico_capture import capture_plan,file_hash,load,save,verify_plan
from run_timed_pico_campaign import read_campaign,smoke_source_binding
from supervise_recursive_bulk import campaign_progress
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.collection.skateboards import PARKS,pilot_quotas,quotas

AUDIT='recursive-smoke-manifest-migration-v1'
PROFILE=sched.ASYMMETRIC_PROFILE


def serialized(value):
    return (json.dumps(value,allow_nan=False)+'\n').encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def retain(path,data):
    """Create exact snapshots and manifest versions, never replace old bytes."""
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError('existing version or migration evidence differs: '+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as temp:
        staged=Path(temp.name)
        try:
            temp.write(data);temp.flush();os.fsync(temp.fileno())
            os.link(staged,path)
        finally:
            staged.unlink(missing_ok=True)


def source_identities(rows):
    """No duplicate seeds even across splits; no human source family/video leaks."""
    ids=set(); seeds=set(); plans=set(); families={}
    for row in rows:
        path=Path(row['plan'])
        plan=load(path); verify_plan(plan)
        seed=plan['seed']; identity=file_hash(path)
        if row['id'] in ids or seed in seeds or identity in plans:
            raise ValueError('duplicate source ID, schedule or seed in extended manifest')
        ids.add(row['id']);seeds.add(seed);plans.add(identity)
        if 'split' in row and row['split']!=plan['split']:
            raise ValueError('schedule index split differs from plan')
        for sequence in plan['sequences']:
            if sequence['origin']!='human-derived': continue
            split=plan['split']
            # source_split is the historical human dataset assignment. The
            # recursive corpus uses a fresh, family-isolated sequence.split;
            # preserve the original provenance rather than rewriting it.
            if (sequence.get('split')!=split or not sequence.get('source_split')
                    or not sequence.get('seed_family') or not sequence.get('video_sha256')):
                raise ValueError('human source provenance or recursive split assignment is missing')
            keys=[('family',sequence['seed_family']),('video',sequence['video_sha256'])]
            if not sequence.get('source_collection') or not sequence.get('source_recording'):
                raise ValueError('recursive human collection/recording identity is missing')
            keys.append(('recording',sequence['source_collection'],sequence['source_recording']))
            for key in keys:
                if families.setdefault(key,split)!=split:
                    raise ValueError('human source leaks across campaign splits')


def bulk_rows(index,plans_dir=None):
    if index is None:return []
    index=Path(index).resolve()
    pool=load(index)['bulk']
    if set(pool)!={'train','validation','test'} or not all(pool.values()):
        raise ValueError('expected original nonempty bulk schedule index')
    rows=[]
    for split,items in pool.items():
        for item in items:
            path=Path(item['plan'])
            path=(Path(plans_dir)/path.name if plans_dir else index.parent/path).resolve()
            source=load(path)
            if (item['split']!=split or source['split']!=split or source['seed']!=item['seed']):
                raise ValueError('bulk schedule identity changed')
            rows.append(dict(id=item['id'],plan=str(path),split=split))
    return rows


def first_attempted(root,manifest,rows,state):
    """Check every old attempted decision before permitting a new manifest."""
    if (state.get('smoke_attempts_cap')!=4 or len(state.get('incomplete_smoke',{}))!=4
            or quotas(load(manifest)['quotas'])!=quotas(pilot_quotas())):
        raise ValueError('migration requires the exhausted four-attempt pilot smoke cap and exact 50 quota')
    progress=campaign_progress(manifest,root,quotas(pilot_quotas()))
    if progress['smoke'] or progress['clips']:
        raise ValueError('pilot already admitted data; this smoke-only migration is not applicable')
    old_ids={r['id'] for r in rows}
    records=state['recordings']; incomplete=state['incomplete_smoke']; failures=state.get('capture_failures',{})
    if not (set(records)|set(incomplete)|set(failures))<=old_ids:
        raise ValueError('ledger refers to an unknown prior manifest row')
    attempt=[]; consecutive=0
    for i,row in enumerate(rows):
        rid=row['id'];folder=root/rid
        decided=rid in records and records[rid]!='quota filled'
        if not (folder.exists() or decided or rid in incomplete or rid in failures): continue
        if (row['park'],row['skateboard'])!=(PARKS[0],0):
            raise ValueError('smoke-only migration cannot move an attempted later quota cell')
        attempt.append(i)
        if rid in failures:
            proof=folder/'retry-recovery'/'proof.json'
            if ((folder/'capture.json').exists() or file_hash(proof)!=failures[rid]['proof_sha256']
                    or load(proof)['status']!='clean-failed-capture'):
                raise ValueError('prior recovered hardware fault binding differs: '+rid)
            consecutive+=1
            continue
        if rid not in incomplete or not (folder/'capture.json').is_file():
            raise ValueError('unreconciled or unevaluated prior attempted row: '+rid)
        source=Path(row['plan'])
        capture=load(folder/'capture.json')
        cadence=capture.get('frame_witness_source')=='game-display-cadence'
        plan=capture_plan(source,cadence=cadence) if cadence else load(source)
        if load(folder/'plan.json')!=plan:
            raise ValueError('prior attempted physical plan differs: '+rid)
        if plan.get('timing_parent_sha256')==file_hash(source):
            if file_hash(folder/'source-plan.json')!=file_hash(source):
                raise ValueError('prior attempted compact source plan differs: '+rid)
        if smoke_source_binding(folder)!=incomplete[rid]['source_sha256']:
            raise ValueError('prior incomplete smoke raw binding differs: '+rid)
        consecutive=0
    if state.get('retry_clean_faults') and consecutive>=state['retry_clean_faults']:
        raise ValueError('hardware fault cap reached; smoke migration cannot bypass it')
    if not attempt or set(attempt)!=set(range(max(attempt)+1)):
        raise ValueError('prior attempted rows are not the unchanged manifest prefix')
    return max(attempt)+1


def requested_rows(plans,rows_path,first,*,minimum=2,expected_step=sched.timed.STEP_US):
    if plans:
        proposals=[dict(id=path.stem,plan=str(path.resolve())) for path in plans]
        base=Path.cwd()
    else:
        payload=load(rows_path)
        proposals=payload['recordings'] if isinstance(payload,dict) else payload
        base=rows_path.resolve().parent
    if not isinstance(proposals,list) or len(proposals)<minimum:
        raise ValueError(f'at least {minimum} fresh asymmetric plan IDs are required')
    out=[]
    for proposed in proposals:
        path=(base/proposed['plan']).resolve()
        plan=load(path);verify_plan(plan)
        if (plan.get('timing_profile')!=PROFILE or plan['duration_ms']!=sched.COMPACT_DURATION_MS
                or sched.timed.physical_step(plan,require_version=True)!=expected_step):
            raise ValueError(f'new smoke row is not an explicit asymmetric 42s {expected_step//1000}ms physical source')
        # Reuse exactly the qualified first cell and reference; free-form
        # requested rows cannot silently alter park/board or qualification.
        row=dict(first,id=proposed['id'],plan=str(path))
        if any(key not in row or (key not in ('id','plan') and value!=row[key]) for key,value in proposed.items()):
            raise ValueError('new smoke row changes the qualified first cell')
        out.append(row)
    return out


def migrate(manifest,root,out,*,plans=None,rows_path=None,new_smoke_cap,profile,bulk_index=None,bulk_plans_dir=None):
    manifest,root,out=map(lambda p:Path(p).resolve(),(manifest,root,out))
    if manifest==out or new_smoke_cap!=6 or profile!=PROFILE:
        raise ValueError('explicit 4-to-6 asymmetric profile migration requires a distinct manifest version')
    ledger=root/'campaign.json'; old_bytes=manifest.read_bytes(); old_sha=sha(old_bytes)
    previous_bytes=ledger.read_bytes(); state=json.loads(previous_bytes)
    if state['manifest_sha256']!=old_sha:
        # Idempotent recovery only when the ledger already contains this exact
        # migration, and the retained snapshots prove the transaction.
        if not out.is_file(): raise ValueError('campaign already bound to another manifest')
        new_sha=file_hash(out)
        matches=[r for r in state.get('manifest_migrations',[]) if r['old_manifest_sha256']==old_sha and r['new_manifest_sha256']==new_sha]
        if state['manifest_sha256']!=new_sha or len(matches)!=1:
            raise ValueError('campaign already bound to another manifest')
        row=matches[0]; audit=root/row['audit_dir']; receipt=load(audit/'migration.json')
        proposed=requested_rows(plans,rows_path,read_campaign(manifest)[0])
        if ([r['id'] for r in proposed]!=row['new_ids'] or
                {r['id']:file_hash(Path(r['plan'])) for r in proposed}!=row['new_plan_sha256']):
            raise ValueError('requested migration plan identities differ from committed version')
        if (file_hash(audit/'manifest-before.json')!=old_sha or file_hash(audit/'manifest-after.json')!=new_sha
                or receipt['ledger_before_sha256']!=file_hash(audit/'campaign-before.json')
                or receipt['ledger_after_sha256']!=file_hash(audit/'campaign-after.json') or receipt['migration']!=row):
            raise ValueError('retained migration snapshots differ')
        if receipt['status']=='prepared':
            if file_hash(ledger)!=receipt['ledger_after_sha256']:
                raise ValueError('interrupted migration ledger differs')
            save(audit/'migration.json',dict(receipt,status='committed'))
        elif receipt['status']!='committed': raise ValueError('migration has unknown status')
        return row
    old=load(manifest); before=read_campaign(manifest)
    insert=first_attempted(root,manifest,before,state)
    # Keep all existing JSON rows exactly as supplied (including their relative
    # path spellings), and test resolved identity after writing the new version.
    fresh=requested_rows(plans,rows_path,before[0])
    old_ids={r['id'] for r in before};new_ids=[r['id'] for r in fresh]
    if len(set(new_ids))!=len(new_ids) or old_ids&set(new_ids) or any((root/rid).exists() for rid in new_ids):
        raise ValueError('new smoke ID already exists in manifest or physical evidence')
    result=dict(old,recordings=old['recordings'][:insert]+fresh+old['recordings'][insert:])
    new_bytes=serialized(result);new_sha=sha(new_bytes)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent,suffix='.json') as temp:
        temp.write(new_bytes);temp.flush()
        checked=read_campaign(Path(temp.name))
    if [r for r in checked if r['id'] in old_ids]!=before or quotas(result['quotas'])!=quotas(old['quotas']):
        raise ValueError('extended manifest changed old row order, resolved source or quotas')
    bulk=bulk_rows(bulk_index,bulk_plans_dir)
    source_identities(checked+bulk)
    audit=root/'manifest-migrations'/f'{old_sha[:16]}-{new_sha[:16]}'
    row=dict(schema=AUDIT,old_manifest_sha256=old_sha,new_manifest_sha256=new_sha,profile=profile,
             previous_smoke_cap=4,new_smoke_cap=new_smoke_cap,insert_after_id=before[insert-1]['id'],new_ids=new_ids,
             new_plan_sha256={r['id']:file_hash(Path(r['plan'])) for r in fresh},
             checked_bulk_plan_count=len(bulk),
             audit_dir=str(audit.relative_to(root)))
    if bulk_index is not None:row['bulk_index_sha256']=file_hash(Path(bulk_index))
    new_state=deepcopy(state)
    new_state['manifest_sha256']=new_sha
    new_state['smoke_attempts_cap']=new_smoke_cap
    new_state.setdefault('manifest_migrations',[]).append(row)
    after_bytes=serialized(new_state)
    for name,data in (('manifest-before.json',old_bytes),('manifest-after.json',new_bytes),
                      ('campaign-before.json',previous_bytes),('campaign-after.json',after_bytes)):
        retain(audit/name,data)
    receipt=dict(schema=AUDIT,status='prepared',migration=row,ledger_before_sha256=sha(previous_bytes),ledger_after_sha256=sha(after_bytes))
    retain(audit/'migration.json',serialized(receipt))
    retain(out,new_bytes)
    if ledger.read_bytes()!=previous_bytes:
        raise ValueError('campaign ledger changed during locked migration')
    save(ledger,new_state)
    if ledger.read_bytes()!=after_bytes: raise RuntimeError('migrated ledger bytes differ')
    save(audit/'migration.json',dict(receipt,status='committed'))
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('manifest','run-root','out'):p.add_argument('--'+field,type=Path,required=True)
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--plans',type=Path,nargs='+',help='new explicit asymmetric JSON plans, IDs from basename')
    inputs.add_argument('--rows',type=Path,help='JSON list with explicit id and plan per fresh row')
    p.add_argument('--bulk-index',type=Path,help='original schedule index; cross-check every future bulk plan as well')
    p.add_argument('--bulk-plans-dir',type=Path,help='actual location of indexed bulk plan files if relocated')
    p.add_argument('--new-smoke-cap',type=int,choices=(6,),required=True)
    p.add_argument('--profile',choices=(PROFILE,),required=True)
    args=p.parse_args()
    os.umask(0o077)
    with (args.run_root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=migrate(args.manifest,args.run_root,args.out,plans=args.plans,rows_path=args.rows,
                       new_smoke_cap=args.new_smoke_cap,profile=args.profile,bulk_index=args.bulk_index,bulk_plans_dir=args.bulk_plans_dir)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
