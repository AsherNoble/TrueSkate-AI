#!/usr/bin/env python3
"""Explicit 5ms fallback epoch migration after independent physical qualification.

Retimes only unused future rows (compact first, then physical retime), retains
all attempted/filled rows and old fault receipts, and atomically rebinds the
same exact pilot/bulk quotas. No firmware or device operations occur here.
"""
import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import tempfile

from collect_timed_pico_capture import file_hash,load,save,capture_plan,verify_plan
from extend_recursive_smoke_manifest import retain,serialized,sha,source_identities
from extend_recursive_cell_manifest import exact_old_attempts,other_pool,rebind_composite
from physical_profile_epoch import SCHEMA,STEP,qualification,validate_epoch
from run_timed_pico_campaign import read_campaign
from supervise_recursive_bulk import campaign_progress
from trueskate_ai.collection.skateboards import quotas,pilot_quotas
from build_recursive_pico_campaign import targets
from trueskate_ai.control import pico_timed_path as timed
from trueskate_ai.collection import pico_training_schedule as sched


def retimed_plan(path):
    old=capture_plan(path,cadence=True)
    if timed.physical_step(old,require_version=True)==STEP:
        if old['duration_ms']!=sched.COMPACT_DURATION_MS:raise ValueError('explicit 5ms replacement must be compact physical plan')
        verify_plan(old);return old
    result=timed.retime_plan(old,STEP)
    verify_plan(result)
    return result


def replacements(path):
    if not path:return {}
    raw=load(path);result={}
    for old,row in raw.items():
        if set(row)!={'id','plan'}:raise ValueError('replacement map requires explicit fresh id and source plan')
        result[old]=dict(id=row['id'],plan=str((path.parent/row['plan']).resolve()))
    return result


def rebind_epoch_carry(old_manifest,new_manifest,state,updated,historical):
    old=state.get('prior_pilot_smoke')
    if not old:return None
    from prior_pilot_smoke import validate_binding,make_binding
    validate_binding(old_manifest,old)
    new=make_binding(new_manifest,Path(old['pilot_manifest']),Path(old['pilot_root']),smoke_id=old.get('smoke_id'),deep=False)
    if old.get('smoke_kind')!='composite' and 'alignment_profile' not in old.get('material',{}):
        new['material'].pop('alignment_profile',None)
    mutable={'bulk_manifest_sha256','bulk_plan_sha256'}
    if ({k:v for k,v in old.items() if k not in mutable}!={k:v for k,v in new.items() if k not in mutable}
            or any(old['bulk_plan_sha256'][rid]!=new['bulk_plan_sha256'][rid] for rid in historical)):
        raise ValueError('physical epoch changed prior completed pilot or historic bulk source')
    updated['prior_pilot_smoke']=new
    return dict(before_sha256=sha(serialized(old)),after_sha256=sha(serialized(new)))


def migrate(manifest,root,out,plans_out,summary,*,other_index=None,other_manifest=None,other_plans_dir=None,
            replacement_path=None,prior_pilot=None,additional_path=None):
    manifest,root,out,plans_out,summary=map(lambda p:Path(p).resolve(),(manifest,root,out,plans_out,summary))
    if manifest==out:raise ValueError('physical epoch requires a distinct retained manifest version')
    old=load(manifest);old_bytes=manifest.read_bytes();old_sha=sha(old_bytes);goal=quotas(old['quotas'])
    pilot=goal==quotas(pilot_quotas())
    if not pilot and goal!=quotas(targets('bulk')):raise ValueError('physical epoch only applies to authorized exact pilot50 or bulk550')
    ledger=root/'campaign.json';qualifying=None
    if not ledger.exists():
        if pilot or not prior_pilot:raise ValueError('fresh bulk physical epoch requires explicit completed prior pilot')
        qualifying=qualification(summary,deep=True)
        from prior_pilot_smoke import make_binding
        state=dict(manifest_sha256=old_sha,recordings={},prior_pilot_smoke=make_binding(manifest,*prior_pilot))
        save(ledger,state)
    before_bytes=ledger.read_bytes();state=json.loads(before_bytes)
    if state['manifest_sha256']!=old_sha:
        if out.is_file() and state.get('physical_epoch') and state['manifest_sha256']==file_hash(out):
            proof=validate_epoch(out,root,state)
            if Path(proof['qualification']['summary'])!=summary:raise ValueError('existing epoch qualification differs')
            audit=root/proof['audit_dir'];receipt=load(audit/'migration.json')
            if receipt['status']=='prepared':
                if file_hash(ledger)!=receipt['ledger_after_sha256']:raise ValueError('interrupted physical epoch ledger differs')
                save(audit/'migration.json',dict(receipt,status='committed'))
            elif receipt['status']!='committed':raise ValueError('unknown physical epoch transaction status')
            return receipt['migration']
        raise ValueError('campaign already bound to another manifest')
    if state.get('physical_epoch') or old.get('physical_epoch'):
        raise ValueError('this explicit fallback is only from the original 2ms physical epoch')
    # Qualify the independent receiver, actual ordinary admitted stock smoke
    # and full original restore BEFORE writing any retimed output/ledger.
    qualifying=qualifying or qualification(summary,deep=True)
    old_rows=read_campaign(manifest);progress=campaign_progress(manifest,root,goal)
    if not progress['smoke'] or progress['complete']:
        raise ValueError('physical fallback requires already-established initial smoke and an unfinished campaign')
    attempted=exact_old_attempts(root,old_rows,state)
    actual=dict.fromkeys(goal,0)
    for q in state.get('quota_progress',[]):actual[q['park'],q['skateboard']]=q['clips']
    current=next((k for k in goal if actual[k]<goal[k]),None)
    historical={r['id'] for r in old_rows if r['id'] in attempted}
    replacement=replacements(Path(replacement_path).resolve() if replacement_path else None)
    if set(replacement)&historical or not set(replacement)<={r['id'] for r in old_rows}:
        raise ValueError('replacement map cannot change prior attempted/filled rows')
    out_rows=[];plan_bytes={};retimed={};incompatible=[];used_replacements=set()
    old_ids={r['id'] for r in old_rows}
    for literal,row in zip(old['recordings'],old_rows,strict=True):
        rid=row['id'];source=Path(row['plan'])
        if rid in historical:
            out_rows.append(literal);continue
        proposed=replacement.get(rid)
        try:
            plan=retimed_plan(source)
        except ValueError as exc:
            if not proposed:
                incompatible.append((rid,str(exc)));continue
            parent=Path(proposed['plan']);new_id=proposed['id']
            if new_id in old_ids or (root/new_id).exists():raise ValueError('incompatible spare replacement needs a fresh unused ID')
            plan=retimed_plan(parent);used_replacements.add(rid)
            if plan['split']!=load(source)['split']:raise ValueError('replacement changes destination split')
        else:
            if proposed:raise ValueError('explicit replacement supplied for a compatible old 2ms source')
            new_id=rid;parent=source
        target=plans_out/f'{new_id}-physical-5ms.json'
        data=serialized(plan)
        if target in plan_bytes:raise ValueError('duplicate new physical source plan ID')
        plan_bytes[target]=data
        out_rows.append(dict(literal,id=new_id,plan=str(target)))
        retimed[new_id]=dict(previous_id=rid,original_source=str(source),original_source_sha256=file_hash(source),
            retimed_source=str(parent),retimed_source_sha256=file_hash(parent),plan_sha256=sha(data),
            source_plan_sha256=plan['source_plan_sha256'],replacement=new_id!=rid)
    additional_paths=([additional_path] if isinstance(additional_path,(str,Path)) else additional_path or [])
    for path in additional_paths:
        path=Path(path).resolve();payload=load(path)
        cell=(payload['park'],payload['skateboard'])
        if set(payload)!={'park','skateboard','recordings'} or cell not in goal or actual[cell]>=goal[cell] or not payload['recordings']:
            raise ValueError('additional physical epoch plans must explicitly target an unfinished cell')
        reference=next(r for r in old_rows if (r['park'],r['skateboard'])==cell)
        added=[]
        for proposal in payload['recordings']:
            if set(proposal)!={'id','plan'}:raise ValueError('additional plan requires explicit fresh id and source path')
            rid=proposal['id'];source=(path.parent/proposal['plan']).resolve()
            if rid in old_ids or rid in retimed or (root/rid).exists():raise ValueError('additional physical epoch ID is not fresh')
            plan=retimed_plan(source)
            if plan.get('timing_profile')!=sched.ASYMMETRIC_PROFILE:
                raise ValueError('additional current-cell plan must be explicit asymmetric compact source')
            target=plans_out/f'{rid}-physical-5ms.json';data=serialized(plan)
            if target in plan_bytes:raise ValueError('duplicate additional physical plan ID')
            plan_bytes[target]=data;added.append(dict(reference,id=rid,plan=str(target)))
            retimed[rid]=dict(previous_id=None,original_source=str(source),original_source_sha256=file_hash(source),
                retimed_source=str(source),retimed_source_sha256=file_hash(source),plan_sha256=sha(data),
                source_plan_sha256=plan['source_plan_sha256'],replacement=False,added=True)
        insert=max(i for i,r in enumerate(out_rows) if (r['park'],r['skateboard'])==cell)+1
        out_rows[insert:insert]=added
    if incompatible:
        raise ValueError('incompatible unused 2ms plans need explicit fresh same-split replacements: '+json.dumps(incompatible))
    if set(replacement)!=used_replacements:raise ValueError('replacement map was not applied exactly')
    if not retimed:raise ValueError('no unused future plans available in this physical epoch')
    if not any(r['id'] in retimed and (r['park'],r['skateboard'])==current for r in out_rows):
        raise ValueError('current cell has no future 5ms spare; supply explicit additional current-cell plans')
    if any(rid==qualifying.get('stock_smoke_id') or json.loads(data)['seed']==qualifying.get('stock_seed')
           for rid,data in ((rid,plan_bytes[plans_out/f'{rid}-physical-5ms.json']) for rid in retimed)):
        raise ValueError('isolated physical qualification recording/source cannot enter the campaign')
    descriptor=dict(schema=SCHEMA,report_step_us=STEP,trajectory_version=timed.VERSION_5MS,
        qualification_sha256=sha(serialized(qualifying)),source_manifest_sha256=old_sha,ledger_before_sha256=sha(before_bytes),
        historical_ids=[r['id'] for r in old_rows if r['id'] in historical],
        prior_retry_clean_faults=state.get('retry_clean_faults'),old_attempts_sha256=sha(serialized(attempted)),
        prior_failure_sha256={rid:value['proof_sha256'] for rid,value in state.get('capture_failures',{}).items()})
    result=dict(old,recordings=out_rows,physical_epoch=descriptor);new_bytes=serialized(result);new_sha=sha(new_bytes)
    # Retimed plan files are immutable external evidence and may be safely
    # staged before publishing the new manifest. They never touch old paths.
    for path,data in plan_bytes.items():retain(path,data)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent,suffix='.json') as temp:
        temp.write(new_bytes);temp.flush();checked=read_campaign(Path(temp.name))
    if [r for r in checked if r['id'] in historical]!=[r for r in old_rows if r['id'] in historical] or quotas(result['quotas'])!=goal:
        raise ValueError('physical epoch changed any retained old row or quota')
    other,other_receipt=other_pool(state,other_index,other_manifest,other_plans_dir,pilot)
    source_identities(checked+other)
    audit=root/'manifest-migrations'/f'epoch-{old_sha[:12]}-{new_sha[:12]}'
    for name,data in (('manifest-before.json',old_bytes),('manifest-after.json',new_bytes),('campaign-before.json',before_bytes),
                      ('old-attempts.json',serialized(attempted)),('retimed-plans.json',serialized(retimed)),
                      ('qualification.json',serialized(qualifying))):retain(audit/name,data)
    retain(out,new_bytes)
    updated=deepcopy(state);updated['manifest_sha256']=new_sha
    epoch=dict(descriptor=descriptor,qualification=qualifying,manifest_sha256=new_sha,audit_dir=str(audit.relative_to(root)),
               retimed_plan_sha256={rid:r['plan_sha256'] for rid,r in retimed.items()})
    updated['physical_epoch']=epoch
    composite=rebind_composite(manifest,out,root,state,updated,audit)
    carry=rebind_epoch_carry(manifest,out,state,updated,historical)
    migration=dict(schema=SCHEMA,old_manifest_sha256=old_sha,new_manifest_sha256=new_sha,audit_dir=str(audit.relative_to(root)),
        report_step_us=STEP,old_clips=progress['clips'],unchanged_historical_ids=len(historical),retimed_plans=len(retimed),
        previous_failures=len(descriptor['prior_failure_sha256']),fault_cap=state.get('retry_clean_faults'),
        qualification_sha256=descriptor['qualification_sha256'],other_pool=other_receipt,
        composite_rebinding=composite,prior_carry_rebinding=carry)
    updated.setdefault('manifest_migrations',[]).append(migration);after=serialized(updated)
    retain(audit/'campaign-after.json',after)
    receipt=dict(schema=SCHEMA,status='prepared',migration=migration,ledger_before_sha256=sha(before_bytes),ledger_after_sha256=sha(after))
    retain(audit/'migration.json',serialized(receipt))
    validate_epoch(out,root,updated)
    if ledger.read_bytes()!=before_bytes:raise ValueError('campaign ledger changed during locked physical epoch migration')
    save(ledger,updated)
    if ledger.read_bytes()!=after:raise RuntimeError('physical epoch ledger serialization changed')
    # Exact quota remains unchanged. Only historical fault counting is reset
    # by the explicit independently qualified new physical epoch.
    final=campaign_progress(out,root,goal)
    if final['clips']!=progress['clips'] or not final['smoke']:raise RuntimeError('physical epoch changed physical admission coverage')
    save(audit/'migration.json',dict(receipt,status='committed'))
    return migration


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','run-root','out','plans-out','firmware-evidence'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--other-index',type=Path);p.add_argument('--other-manifest',type=Path);p.add_argument('--other-plans-dir',type=Path)
    p.add_argument('--additional-plans',type=Path,action='append',help='repeat for each unfinished cell: {park,skateboard,recordings:[{id,plan}]} fresh spares')
    p.add_argument('--replacement-plans',type=Path,help='explicit old unused ID -> fresh same-split {id,plan} for incompatible paths')
    p.add_argument('--prior-pilot-smoke',type=Path,nargs=2,metavar=('MANIFEST','ROOT'))
    a=p.parse_args();os.umask(0o077);a.run_root.mkdir(parents=True,exist_ok=True)
    with (a.run_root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=migrate(a.manifest,a.run_root,a.out,a.plans_out,a.firmware_evidence,other_index=a.other_index,
            other_manifest=a.other_manifest,other_plans_dir=a.other_plans_dir,replacement_path=a.replacement_plans,prior_pilot=a.prior_pilot_smoke,additional_path=a.additional_plans)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
