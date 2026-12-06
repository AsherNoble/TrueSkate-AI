#!/usr/bin/env python3
"""Explicitly extend a current unfinished recursive park/skateboard quota cell.

All existing manifest rows, raw captures, admitted receipts, quota/fault caps
and dispositions remain immutable. Fresh asymmetric IDs at the existing physical cadence are appended to
the selected cell before the next cell. An audited manifest/ledger migration
rebinds an already proven composite or carried smoke without changing its data.
"""
import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import tempfile

from collect_timed_pico_capture import file_hash,load,save,capture_plan
from extend_recursive_smoke_manifest import (retain,serialized,sha,requested_rows,source_identities,bulk_rows,PROFILE)
from run_timed_pico_campaign import read_campaign,smoke_source_binding
from supervise_recursive_bulk import campaign_progress,exact_cleanup
from trueskate_ai.collection.skateboards import PARKS,SLOTS,pilot_quotas,quotas
from build_recursive_pico_campaign import targets

SCHEMA='recursive-cell-manifest-extension-v1'
TERMINAL={'admitted','withheld independent timing evidence','no admitted episodes',
          'incomplete smoke; quality evidence only','post-smoke reanalysis; quality evidence only (quota filled)'}


def exact_old_attempts(root,rows,state):
    """Verify no ambiguous raw or prior attempted source changed before migration."""
    if state.get('pending_exports'):raise ValueError('settle ordered pending exports before extending manifest')
    ids={r['id'] for r in rows};records=state['recordings'];failures=state.get('capture_failures',{})
    if not (set(records)|set(failures)|set(state.get('incomplete_smoke',{}))|set(state.get('post_smoke_reanalyses',{})))<=ids:
        raise ValueError('ledger contains unknown old manifest ID')
    checked={}
    for row in rows:
        rid=row['id'];folder=root/rid;status=records.get(rid)
        if status=='quota filled':
            if folder.exists():raise ValueError('quota-filled old row unexpectedly contains raw evidence: '+rid)
            checked[rid]=dict(status=status);continue
        if not folder.exists():
            if status is not None:raise ValueError('old attempted row is missing its retained raw evidence: '+rid)
            continue
        if rid in failures:
            proof=folder/'retry-recovery'/'proof.json'
            if ((folder/'capture.json').exists() or file_hash(proof)!=failures[rid]['proof_sha256']
                    or load(proof)['status']!='clean-failed-capture'):
                raise ValueError('old failed capture recovery proof differs: '+rid)
            checked[rid]=dict(status=status,recovery_sha256=file_hash(proof),cleanup=exact_cleanup(folder));continue
        if not (folder/'capture.json').is_file() or status not in TERMINAL:
            raise ValueError('old physical attempt not independently finalized/reconciled: '+rid)
        source=Path(row['plan']);cap=load(folder/'capture.json')
        expected=capture_plan(source,cadence=True) if cap.get('frame_witness_source')=='game-display-cadence' else load(source)
        if load(folder/'plan.json')!=expected:raise ValueError('old attempted physical plan changed: '+rid)
        if expected.get('timing_parent_sha256')==file_hash(source) and file_hash(folder/'source-plan.json')!=file_hash(source):
            raise ValueError('old attempted compact source plan changed: '+rid)
        binding=smoke_source_binding(folder)
        proof=load(folder/'clock-evidence.json')
        if (status=='withheld independent timing evidence' and proof['status']!='withheld') or (status=='admitted' and proof['status']!='passed'):
            raise ValueError('old finalized timing status differs: '+rid)
        incomplete=state.get('incomplete_smoke',{}).get(rid)
        if incomplete and incomplete['source_sha256']!=binding:raise ValueError('old incomplete smoke raw binding changed: '+rid)
        post=state.get('post_smoke_reanalyses',{}).get(rid)
        if post:
            from reanalyze_withheld_pico_capture import validate_post_reanalysis
            validate_post_reanalysis(root,rid,post)
        checked[rid]=dict(status=status,source_sha256=binding,source_plan_sha256=file_hash(source))
        if status=='admitted':checked[rid]['admission_sha256']=file_hash(folder/'admission.json')
    return checked


def other_pool(state,other_index,other_manifest,other_plans_dir,is_pilot):
    if is_pilot:
        if other_manifest:
            rows=read_campaign(Path(other_manifest));file=Path(other_manifest);kind='bulk-manifest'
            if quotas(load(file)['quotas'])!=quotas(targets('bulk')):raise ValueError('other manifest must be exact 550 bulk')
        elif other_index:
            rows=bulk_rows(other_index,other_plans_dir);file=Path(other_index);kind='bulk-index'
        else:raise ValueError('pilot extension requires other bulk index or manifest for cross-campaign leakage check')
    else:
        carry=state.get('prior_pilot_smoke')
        if not carry:raise ValueError('bulk extension requires existing exact prior pilot smoke')
        file=Path(carry['pilot_manifest']);rows=read_campaign(file);kind='actual-pilot-manifest'
        if other_manifest and Path(other_manifest).resolve()!=file.resolve():
            raise ValueError('other pilot manifest differs from the actual carried pilot')
    return rows,dict(kind=kind,sha256=file_hash(file),count=len(rows))


def rebind_composite(old_manifest,new_manifest,root,state,new_state,audit):
    old=state.get('composite_smoke')
    if not old:return None
    from qualify_composite_pilot_smoke import validate_composite
    validate_composite(old_manifest,root,old,state=state)
    old_audit=root/old['audit_dir'];new_audit=audit/'composite-smoke-binding'
    proof=dict(old,manifest_sha256=file_hash(new_manifest),audit_dir=str(new_audit.relative_to(root)))
    retain(new_audit/'ledger-before.json',(old_audit/'ledger-before.json').read_bytes())
    retain(new_audit/'proof-before.json',(old_audit/'proof.json').read_bytes())
    retain(new_audit/'proof.json',serialized(proof))
    new_state['composite_smoke']=proof
    validate_composite(new_manifest,root,proof,state=new_state)
    if proof['recordings']!=old['recordings']:raise RuntimeError('composite registered receipts changed during rebinding')
    return dict(before_sha256=sha(serialized(old)),after_sha256=sha(serialized(proof)))


def rebind_carry(old_manifest,new_manifest,state,new_state):
    old=state.get('prior_pilot_smoke')
    if not old:return None
    from prior_pilot_smoke import validate_binding,make_binding
    validate_binding(old_manifest,old)
    proof=make_binding(new_manifest,Path(old['pilot_manifest']),Path(old['pilot_root']),smoke_id=old.get('smoke_id'),deep=False)
    if old.get('smoke_kind')!='composite' and 'alignment_profile' not in old.get('material',{}):
        proof['material'].pop('alignment_profile',None)
    changes={'bulk_manifest_sha256','bulk_plan_sha256'}
    if ({k:v for k,v in old.items() if k not in changes}!={k:v for k,v in proof.items() if k not in changes}
            or any(proof['bulk_plan_sha256'].get(rid)!=digest for rid,digest in old['bulk_plan_sha256'].items())):
        raise ValueError('prior completed pilot smoke or old bulk plan binding changed')
    new_state['prior_pilot_smoke']=proof
    return dict(before_sha256=sha(serialized(old)),after_sha256=sha(serialized(proof)))


def extend(manifest,root,out,park,slot,*,plans=None,rows_path=None,other_index=None,other_manifest=None,other_plans_dir=None):
    manifest,root,out=map(lambda p:Path(p).resolve(),(manifest,root,out))
    if manifest==out:raise ValueError('extension requires new manifest filename preserving original')
    ledger=root/'campaign.json';before_bytes=ledger.read_bytes();state=json.loads(before_bytes)
    old_bytes=manifest.read_bytes();old_sha=sha(old_bytes)
    old=load(manifest);prior_rows=read_campaign(manifest);goal=quotas(old['quotas'])
    pilot=goal==quotas(pilot_quotas())
    if not pilot and goal!=quotas(targets('bulk')):raise ValueError('only exact authorized 50 pilot or 550 bulk may extend')
    key=(park,slot)
    target_rows=[r for r in prior_rows if (r['park'],r['skateboard'])==key]
    if key not in goal or not target_rows:raise ValueError('target cell absent from authorized manifest')
    epoch=old.get('physical_epoch')
    from trueskate_ai.control import pico_timed_path as timed
    fresh=requested_rows(plans,rows_path,target_rows[0],minimum=1,expected_step=5000 if epoch else timed.STEP_US)
    ids=[r['id'] for r in fresh]
    if state['manifest_sha256']!=old_sha:
        if not out.is_file():raise ValueError('campaign already bound to another manifest')
        new_sha=file_hash(out)
        matches=[r for r in state.get('manifest_migrations',[]) if r.get('schema')==SCHEMA and r['old_manifest_sha256']==old_sha and r['new_manifest_sha256']==new_sha]
        if state['manifest_sha256']!=new_sha or len(matches)!=1:raise ValueError('campaign already bound to another manifest')
        row=matches[0];audit=root/row['audit_dir'];receipt=load(audit/'migration.json')
        if (row['new_ids']!=ids or row['new_plan_sha256']!={r['id']:file_hash(Path(r['plan'])) for r in fresh}
                or file_hash(audit/'manifest-before.json')!=old_sha or file_hash(audit/'manifest-after.json')!=new_sha
                or file_hash(audit/'old-attempts.json')!=row['old_attempts_sha256']
                or file_hash(audit/'campaign-before.json')!=receipt['ledger_before_sha256']
                or file_hash(audit/'campaign-after.json')!=receipt['ledger_after_sha256'] or receipt['migration']!=row):
            raise ValueError('retained cell extension transaction differs')
        if receipt['status']=='prepared':
            if file_hash(ledger)!=receipt['ledger_after_sha256']:raise ValueError('interrupted extension ledger differs')
            campaign_progress(out,root,goal)
            save(audit/'migration.json',dict(receipt,status='committed'))
        elif receipt['status']!='committed':raise ValueError('unknown extension transaction state')
        if epoch:
            from physical_profile_epoch import validate_epoch
            validate_epoch(out,root,state)
        return row
    progress=campaign_progress(manifest,root,goal)
    if not progress['smoke'] or progress['stop'] or progress['complete']:
        raise ValueError('extension needs established smoke, unfinished quota and unchanged non-exhausted hardware fault cap')
    actual={(q['park'],q['skateboard']):q['clips'] for q in state['quota_progress']}
    current=next((k for k in goal if actual[k]<goal[k]),None)
    if key!=current:raise ValueError('extension target is not the actual current unfinished quota cell')
    attempted=exact_old_attempts(root,prior_rows,state)
    old_ids={r['id'] for r in prior_rows}
    if len(set(ids))!=len(ids) or old_ids&set(ids) or any((root/rid).exists() for rid in ids):
        raise ValueError('fresh extension ID overlaps old manifest or retained physical evidence')
    if epoch:
        from physical_profile_epoch import validate_epoch
        positive=validate_epoch(manifest,root,state)
        qualifier=positive['qualification']
        if any(r['id']==qualifier['stock_smoke_id'] or load(Path(r['plan']))['seed']==qualifier['stock_seed'] for r in fresh):
            raise ValueError('isolated physical qualification recording/source cannot enter the campaign')
        existing_splits={load(Path(r['plan']))['split'] for r in target_rows}
        if any(load(Path(r['plan']))['split'] not in existing_splits for r in fresh):
            raise ValueError('fresh physical epoch extension changes existing cell split assignments')
    insert=max(i for i,r in enumerate(prior_rows) if (r['park'],r['skateboard'])==key)+1
    result=dict(old,recordings=old['recordings'][:insert]+fresh+old['recordings'][insert:])
    new_bytes=serialized(result);new_sha=sha(new_bytes)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent,suffix='.json') as temp:
        temp.write(new_bytes);temp.flush();checked=read_campaign(Path(temp.name))
    if [r for r in checked if r['id'] in old_ids]!=prior_rows or quotas(result['quotas'])!=goal:
        raise ValueError('extension changed prior row order, resolved source or quota')
    other,other_receipt=other_pool(state,other_index,other_manifest,other_plans_dir,pilot)
    source_identities(checked+other)
    audit=root/'manifest-migrations'/f'{old_sha[:16]}-{new_sha[:16]}'
    for name,data in (('manifest-before.json',old_bytes),('manifest-after.json',new_bytes),('campaign-before.json',before_bytes),
                      ('old-attempts.json',serialized(attempted))):retain(audit/name,data)
    retain(out,new_bytes)
    new_state=deepcopy(state);new_state['manifest_sha256']=new_sha
    composite=rebind_composite(manifest,out,root,state,new_state,audit)
    carry=rebind_carry(manifest,out,state,new_state)
    row=dict(schema=SCHEMA,old_manifest_sha256=old_sha,new_manifest_sha256=new_sha,park=park,skateboard=slot,
             old_cell_clips=actual[key],cell_quota=goal[key],profile=PROFILE,new_ids=ids,
             new_plan_sha256={r['id']:file_hash(Path(r['plan'])) for r in fresh},other_pool=other_receipt,
             old_attempts_sha256=file_hash(audit/'old-attempts.json'),audit_dir=str(audit.relative_to(root)),
             composite_rebinding=composite,prior_carry_rebinding=carry)
    if epoch:
        row['physical_epoch_extension']=True
        from physical_profile_epoch import extend_epoch_binding
        new_state['physical_epoch']=extend_epoch_binding(positive,row)
    new_state.setdefault('manifest_migrations',[]).append(row)
    after_bytes=serialized(new_state);retain(audit/'campaign-after.json',after_bytes)
    receipt=dict(schema=SCHEMA,status='prepared',migration=row,ledger_before_sha256=sha(before_bytes),ledger_after_sha256=sha(after_bytes))
    retain(audit/'migration.json',serialized(receipt))
    if epoch:
        validate_epoch(out,root,new_state)
    if ledger.read_bytes()!=before_bytes:raise ValueError('campaign ledger changed during locked extension')
    save(ledger,new_state)
    if ledger.read_bytes()!=after_bytes:raise RuntimeError('extension ledger bytes differ')
    final=campaign_progress(out,root,goal)
    if final['clips']!=progress['clips'] or final['smoke']!=progress['smoke'] or final['stop']!=progress['stop']:
        raise RuntimeError('extension changed actual quota or smoke')
    save(audit/'migration.json',dict(receipt,status='committed'))
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('manifest','run-root','out'):p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--park',choices=PARKS,required=True);p.add_argument('--skateboard',type=int,choices=SLOTS,required=True)
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--plans',nargs='+',type=Path);inputs.add_argument('--rows',type=Path)
    other=p.add_mutually_exclusive_group();other.add_argument('--other-index',type=Path);other.add_argument('--other-manifest',type=Path)
    p.add_argument('--other-plans-dir',type=Path)
    a=p.parse_args();os.umask(0o077)
    with (a.run_root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=extend(a.manifest,a.run_root,a.out,a.park,a.skateboard,plans=a.plans,rows_path=a.rows,
                      other_index=a.other_index,other_manifest=a.other_manifest,other_plans_dir=a.other_plans_dir)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
