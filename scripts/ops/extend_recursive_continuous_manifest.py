#!/usr/bin/env python3
"""Prioritize fresh continuous 5ms schedules within the existing tested epoch.

Only unattempted rows are preceded by new source IDs. Old rows, exact park
and board quotas, source assignments, physical epoch, admitted clips and
fault counters stay unchanged. Requires an isolated independently admitted
continuous stock capture; does not contact the rig.
"""
import argparse
from collections import deque
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import tempfile
import shutil

from collect_timed_pico_capture import file_hash,load,save,verify_plan
from extend_recursive_cell_manifest import (SCHEMA,exact_old_attempts,other_pool,rebind_composite,rebind_carry)
from extend_recursive_smoke_manifest import retain,serialized,sha,source_identities
from physical_profile_epoch import validate_epoch,extend_epoch_binding,STEP
from prior_pilot_smoke import stock_capture,smoke_material
from run_timed_pico_campaign import (read_campaign,CONTINUOUS_PROFILE,CONTINUOUS_CLIP_CAPS)
from supervise_recursive_bulk import campaign_progress
from trueskate_ai.collection.skateboards import quotas,pilot_quotas
from trueskate_ai.control import pico_timed_path as timed
from build_recursive_pico_campaign import targets

MODE='continuous-before-unused-v1'


def smoke_evidence(raw,receiver,*,deep=True):
    raw=Path(raw).resolve()
    _,plan=stock_capture(raw,STEP);verify_plan(plan)
    if plan.get('timing_profile')!=CONTINUOUS_PROFILE:
        raise ValueError('isolated smoke is not the continuous source profile')
    admission=load(raw/'admission.json');scene=load(raw/'scene.json');clock=load(raw/'clock-evidence.json')
    if (admission.get('schema')!='pico-timed-capture-admission-v1' or admission.get('status')!='admitted'
            or not admission['episodes'] or (raw/clock['receiver']).resolve()!=Path(receiver).resolve()):
        raise ValueError('isolated continuous smoke needs an actual ordinary positive admission and the qualified receiver')
    entry=dict(id=admission['id'],plan=str(raw/'plan.json'),park=scene['park']['park'],skateboard=scene['skateboard']['id'])
    material=smoke_material(raw,entry,admission,expected_step=STEP)
    if deep:
        from assemble_timed_pico_corpus import registered
        if registered(raw,entry,plan)['bundle_digest']!=admission['bundle_digest']:
            raise ValueError('isolated continuous smoke ordinary admission did not reproduce')
    return dict(raw=str(raw),receiver=str(Path(receiver).resolve()),id=entry['id'],seed=plan['seed'],
                park=entry['park'],skateboard=entry['skateboard'],episodes=admission['episodes'],material=material,admission_sha256=file_hash(raw/'admission.json'))


def promote_source(index,plans_dir,smoke,source_root,target_root,current,remaining):
    """Bind the actual positive isolated take to its exact source and residual cell quota."""
    if (smoke['park'],smoke['skateboard'])!=current or not 1<=len(smoke['episodes'])<=remaining:
        raise ValueError('isolated smoke admission exceeds the actual current residual cell or has another scene')
    indexed=[r for items in load(index)['bulk'].values() for r in items if r['id']==smoke['id']]
    if len(indexed)!=1:raise ValueError('promoted smoke must be an exact indexed source ID')
    row=indexed[0];path=Path(row['plan'])
    path=(Path(plans_dir)/path.name if plans_dir else Path(index).parent/path).resolve()
    if row['seed']!=smoke['seed'] or file_hash(path)!=row['sha256'] or load(path)!=load(source_root/'plan.json'):
        raise ValueError('promoted continuous smoke source differs from original indexed plan')
    target=target_root/smoke['id']
    if target.resolve()==source_root.resolve():raise ValueError('promotion source must be a separate isolated raw directory')
    return dict(id=smoke['id'],plan=str(path)),target


def copy_promoted_smoke(source,target,proof):
    """Retain the original isolated raw; publish the exact duplicate atomically."""
    if not target.exists():
        if any(p.is_symlink() for p in source.rglob('*')):
            raise ValueError('isolated smoke contains unexpected symlink evidence')
        with tempfile.TemporaryDirectory(dir=target.parent,prefix='.continuous-smoke-stage-') as stage:
            folder=Path(stage)/target.name
            shutil.copytree(source,folder)
            # Preserve relative receiver paths only once the staged folder is
            # at the same depth as the campaign source; moving the directory is
            # atomic and never overwrites any pre-existing raw.
            folder.rename(target)
    actual=smoke_evidence(target,proof['receiver'],deep=True)
    if {k:v for k,v in actual.items() if k!='raw'}!={k:v for k,v in proof.items() if k!='raw'}:
        raise ValueError('promoted continuous raw copy differs from independent admitted evidence')
    return actual


def source_pool(index,plans_dir,excluded):
    index=Path(index).resolve();data=load(index)['bulk']
    if set(data)!={'train','validation','test'}:raise ValueError('continuous index must contain all three destination splits')
    result={s:deque() for s in data};seen=set();seeds=set()
    excluded_ids=set(excluded['ids'])
    # Explicit isolated attempts may share source seed under a renamed ID;
    # exclude both the requested ID and its verified indexed seed.
    excluded['seeds'].update(source['seed'] for items in data.values() for source in items if source['id'] in excluded_ids)
    for split,items in data.items():
        for source in items:
            rid=source['id'];path=Path(source['plan'])
            path=(Path(plans_dir)/path.name if plans_dir else index.parent/path).resolve()
            plan=load(path);verify_plan(plan)
            if (rid in seen or plan['seed'] in seeds or source['split']!=split or plan['split']!=split or plan['seed']!=source['seed']
                    or file_hash(path)!=source['sha256'] or timed.physical_step(plan,require_version=True)!=STEP
                    or plan.get('timing_profile')!=CONTINUOUS_PROFILE):
                raise ValueError('continuous source index identity/profile differs: '+rid)
            seen.add(rid);seeds.add(plan['seed'])
            if rid in excluded['ids'] or plan['seed'] in excluded['seeds']:continue
            result[split].append(dict(id=rid,plan=str(path)))
    if not all(result.values()):raise ValueError('continuous source pool has empty destination split')
    return result


def allocate(pool,cells):
    # Spread finite held-out sources among parks/boads from the start rather
    # than using them only after train quotas fill. Actual split memberships
    # remain immutable and globally family/video/source-recording disjoint.
    assigned={k:[] for k in cells};pattern=('train','train','validation','train','train','test')
    round_no=0
    while any(pool.values()):
        for i,key in enumerate(cells):
            preferred=pattern[(i+round_no)%len(pattern)]
            split=preferred if pool[preferred] else next((s for s in pattern if pool[s]),None)
            if split is None:break
            assigned[key].append(pool[split].popleft())
        round_no+=1
    return assigned


def insert_continuous(old_rows,attempted,assigned):
    insertions=[];by_pos={}
    for key,fresh in assigned.items():
        if not fresh:continue
        indexes=[i for i,r in enumerate(old_rows) if (r['park'],r['skateboard'])==key]
        if not indexes:raise ValueError('continuous insertion condition not present')
        reference=old_rows[indexes[0]]
        old_used=[i for i in indexes if old_rows[i]['id'] in attempted]
        pos=max(old_used)+1 if old_used else indexes[0]
        # Retain original relative row order, including unused spares.
        rows=[dict(reference,id=r['id'],plan=r['plan']) for r in fresh]
        by_pos.setdefault(pos,[]).extend(rows);insertions.append(dict(before_index=pos,park=key[0],skateboard=key[1],new_ids=[r['id'] for r in rows]))
    output=[]
    for i,row in enumerate(old_rows):
        output.extend(by_pos.get(i,[]));output.append(row)
    output.extend(by_pos.get(len(old_rows),[]))
    return output,insertions


def extend(manifest,root,out,index,smoke_root,*,plans_dir=None,cap=12,exclude_source_ids=(),admit_smoke=False):
    manifest,root,out,index,smoke_root=map(lambda p:Path(p).resolve(),(manifest,root,out,index,smoke_root))
    if manifest==out or cap not in CONTINUOUS_CLIP_CAPS:raise ValueError('continuous priority needs a distinct version and explicit 8..12 clip cap')
    ledger=root/'campaign.json';before_bytes=ledger.read_bytes();state=json.loads(before_bytes)
    old_bytes=manifest.read_bytes();old_sha=sha(old_bytes);old=load(manifest);goal=quotas(old['quotas'])
    excluded_attempts=sorted(set(exclude_source_ids))
    pool_ids={row['id'] for items in load(index)['bulk'].values() for row in items}
    if not set(excluded_attempts)<=pool_ids:raise ValueError('explicit isolated attempt ID absent from source index')
    pilot=goal==quotas(pilot_quotas())
    if pilot or goal!=quotas(targets('bulk')):raise ValueError('continuous priority only applies to exact recursive bulk quotas')
    if state['manifest_sha256']!=old_sha:
        if not out.is_file() or state['manifest_sha256']!=file_hash(out):raise ValueError('campaign already bound to another manifest')
        matches=[m for m in state.get('manifest_migrations',[]) if m.get('insertion_mode')==MODE and
                 m['old_manifest_sha256']==old_sha and m['new_manifest_sha256']==file_hash(out)]
        if len(matches)!=1:raise ValueError('campaign already bound to another manifest')
        row=matches[0];audit=root/row['audit_dir'];receipt=load(audit/'migration.json')
        if (row['schedule_index_sha256']!=file_hash(index) or row['continuous_clip_cap']!=cap
                or row['continuous_smoke']['raw']!=str(smoke_root) or row['excluded_source_ids']!=excluded_attempts
                or bool(row.get('promoted_smoke'))!=admit_smoke):
            raise ValueError('requested continuous migration identity differs')
        validate_epoch(out,root,state)
        if receipt['status']=='prepared':
            if file_hash(ledger)!=receipt['ledger_after_sha256']:raise ValueError('interrupted continuous migration ledger differs')
            save(audit/'migration.json',dict(receipt,status='committed'))
        return row
    previous=validate_epoch(manifest,root,state);progress=campaign_progress(manifest,root,goal)
    if not progress['smoke'] or progress['stop'] or progress['complete']:raise ValueError('continuous priority needs established smoke, unfinished quota and no hardware fault cap')
    old_cap=state.get('continuous_clips_per_recording')
    if old_cap is not None and old_cap!=cap:raise ValueError('cannot change established continuous clip cap')
    smoke=smoke_evidence(smoke_root,previous['qualification']['receiver'])
    prior_rows=read_campaign(manifest);attempted=exact_old_attempts(root,prior_rows,state)
    actual=dict.fromkeys(goal,0)
    for q in state.get('quota_progress',[]):actual[q['park'],q['skateboard']]=q['clips']
    cells=[k for k in goal if actual[k]<goal[k]]
    promotional=None
    if admit_smoke:
        if smoke['id'] in excluded_attempts:raise ValueError('cannot promote an explicitly excluded isolated attempt')
        current=cells[0]
        source,target=promote_source(index,plans_dir,smoke,smoke_root,root,current,goal[current]-actual[current])
        if (source['id'] in {r['id'] for r in prior_rows} or source['id'] in state['recordings']):
            raise ValueError('promoted isolated smoke ID already occurs in campaign')
        promotional=dict(id=source['id'],source=source,target=target,key=current,clips=len(smoke['episodes']))
    other,other_receipt=other_pool(state,None,None,None,pilot)
    excluded=dict(ids={smoke['id'],previous['qualification']['stock_smoke_id'],*excluded_attempts},
                  seeds={smoke['seed'],previous['qualification']['stock_seed']})
    excluded['ids'].update(r['id'] for r in prior_rows+other)
    excluded['seeds'].update(load(Path(r['plan']))['seed'] for r in prior_rows+other)
    pool=source_pool(index,plans_dir,excluded)
    future_cells=[k for k in cells if not promotional or k!=promotional['key'] or actual[k]+promotional['clips']<goal[k]]
    assigned=allocate(pool,future_cells) if future_cells else {}
    if promotional:
        assigned={k:([promotional['source']] if k==promotional['key'] else [])+assigned.get(k,[]) for k in cells}
    fresh=[r for key in cells for r in assigned.get(key,[])]
    if any((root/r['id']).exists() for r in fresh if not promotional or r['id']!=promotional['id']):raise ValueError('new continuous ID has previous raw evidence')
    new_rows,insertions=insert_continuous(old['recordings'],attempted,assigned)
    result=dict(old,recordings=new_rows);new_bytes=serialized(result);new_sha=sha(new_bytes)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent,suffix='.json') as temp:
        temp.write(new_bytes);temp.flush();checked=read_campaign(Path(temp.name))
    old_ids={r['id'] for r in prior_rows}
    if [r for r in checked if r['id'] in old_ids]!=prior_rows or quotas(result['quotas'])!=goal:
        raise ValueError('continuous priority changed existing rows or exact quota')
    source_identities(checked+other)
    audit=root/'manifest-migrations'/f'continuous-{old_sha[:12]}-{new_sha[:12]}'
    for name,value in (('manifest-before.json',old_bytes),('manifest-after.json',new_bytes),
                       ('campaign-before.json',before_bytes),('old-attempts.json',serialized(attempted))):
        retain(audit/name,value)
    if promotional:
        target_proof=copy_promoted_smoke(smoke_root,promotional['target'],smoke)
        promotional=dict(id=promotional['id'],park=promotional['key'][0],skateboard=promotional['key'][1],
                         clips=promotional['clips'],source_plan_sha256=file_hash(Path(promotional['source']['plan'])),
                         target_proof=target_proof)
    retain(out,new_bytes)
    updated=deepcopy(state);updated['manifest_sha256']=new_sha
    composite=rebind_composite(manifest,out,root,state,updated,audit)
    carry=rebind_carry(manifest,out,state,updated)
    row=dict(schema=SCHEMA,physical_epoch_extension=True,insertion_mode=MODE,old_manifest_sha256=old_sha,
        new_manifest_sha256=new_sha,insertions=insertions,new_ids=[r['id'] for r in fresh],
        new_plan_sha256={r['id']:file_hash(Path(r['plan'])) for r in fresh},other_pool=other_receipt,
        old_attempts_sha256=file_hash(audit/'old-attempts.json'),audit_dir=str(audit.relative_to(root)),
        schedule_index_sha256=file_hash(index),continuous_clip_cap=cap,continuous_smoke=smoke,excluded_source_ids=excluded_attempts,
        composite_rebinding=composite,prior_carry_rebinding=carry)
    if promotional:
        row['promoted_smoke']=promotional
        updated['recordings'][promotional['id']]='admitted'
        for q in updated['quota_progress']:
            if (q['park'],q['skateboard'])==(promotional['park'],promotional['skateboard']):
                q['clips']+=promotional['clips']
    updated['continuous_clips_per_recording']=cap
    updated['physical_epoch']=extend_epoch_binding(previous,row)
    updated.setdefault('manifest_migrations',[]).append(row)
    after=serialized(updated);retain(audit/'campaign-after.json',after)
    receipt=dict(schema=SCHEMA,status='prepared',migration=row,ledger_before_sha256=sha(before_bytes),ledger_after_sha256=sha(after))
    retain(audit/'migration.json',serialized(receipt))
    validate_epoch(out,root,updated)
    if ledger.read_bytes()!=before_bytes:raise ValueError('campaign ledger changed during locked continuous migration')
    save(ledger,updated)
    final=campaign_progress(out,root,goal)
    added=promotional['clips'] if promotional else 0
    if (final['clips']!=progress['clips']+added or final['recordings']!=progress['recordings']+bool(promotional)
            or final['smoke']!=progress['smoke'] or final['stop']!=progress['stop']):
        raise RuntimeError('continuous source priority changed actual campaign progress beyond its registered isolated promotion')
    save(audit/'migration.json',dict(receipt,status='committed'))
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('manifest','run-root','out','schedule-index','smoke-root'):p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--plans-dir',type=Path);p.add_argument('--admit-smoke',action='store_true',help='count only actual same-cell residual-compatible positive smoke; retain original raw');p.add_argument('--exclude-source-id',action='append',default=[],help='exclude every isolated attempted source ID');p.add_argument('--clips-per-recording',type=int,choices=CONTINUOUS_CLIP_CAPS,default=12)
    a=p.parse_args();os.umask(0o077)
    with (a.run_root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=extend(a.manifest,a.run_root,a.out,a.schedule_index,a.smoke_root,plans_dir=a.plans_dir,cap=a.clips_per_recording,exclude_source_ids=a.exclude_source_id,admit_smoke=a.admit_smoke)
    print(json.dumps(dict(new_ids=len(result['new_ids']),new_manifest_sha256=result['new_manifest_sha256'],
                          audit_dir=result['audit_dir'],smoke_clips=len(result['continuous_smoke']['episodes'])),indent=2))


if __name__=='__main__':main()
