"""Exact positive physical qualification for an explicit 5 ms collection epoch.

No hardware operations. The ordinary game-frame/USB/touch/episode contracts
remain unchanged and Model 1's query grid remains 2 ms.
"""
from pathlib import Path
import math

from collect_timed_pico_capture import file_hash,load,verify_plan
from extend_recursive_smoke_manifest import serialized,sha
from trueskate_ai.control import pico_timed_path as timed

SCHEMA='recursive-physical-profile-epoch-v1'
STEP=5000
LAYOUTS={(0,),(1,),(2,),(0,1),(0,2),(1,2)}


def hex_digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value.lower())


def qualification(summary_path,*,deep=True):
    """Validate actual complete 5ms receiver and independently registered stock smoke."""
    from supervise_recursive_bulk import restore_verified
    from prior_pilot_smoke import stock_capture,smoke_material
    from xr2_timed_paths.export_game_labels import receiver_capabilities,source_contacts
    summary_path=Path(summary_path).resolve();summary=load(summary_path)
    if (summary.get('qualified') is not True or summary.get('report_step_us')!=STEP
            or not hex_digest(summary.get('candidate_sha256')) or not hex_digest(summary.get('original_sha256'))
            or summary['candidate_sha256']==summary['original_sha256']
            or summary.get('original_full_restore_verified') is not True):
        raise ValueError('physical fallback qualification or exact original full restore is not positive')
    fields=('prepared','install_log','restore_log','restore_receipt','restore_clock','receiver','stock_smoke')
    paths={name:(summary_path.parent/summary[name]).resolve() for name in fields}
    prepared=load(paths['prepared'])
    prepared_sha=prepared.get('sha256',prepared.get('candidate_sha256',prepared.get('bin_sha256')))
    prepared_size=prepared.get('bytes',prepared.get('size',prepared.get('bin_bytes',prepared.get('candidate_bytes'))))
    if prepared_sha!=summary['candidate_sha256'] or type(prepared_size) is not int or prepared_size<=0:
        raise ValueError('prepared isolated candidate binary identity differs')
    install=paths['install_log'].read_text(errors='replace').lower();restore=paths['restore_log'].read_text(errors='replace').lower()
    if ('verified' not in install or summary['candidate_sha256'].lower() not in install or 'verified' not in restore):
        raise ValueError('candidate install or verified original restore log is missing')
    restored=restore_verified(paths['restore_receipt'],paths['restore_clock'])
    receiver=paths['receiver'];raw=paths['stock_smoke']
    profiles=receiver_capabilities(receiver,direct=True,expected_report_step_us=STEP)
    if set(profiles)!=LAYOUTS:
        raise ValueError('5ms moving receiver lacks all six calibrated contact layouts')
    for layout,profile in profiles.items():
        tracks={str(i) for i in layout}
        if (profile.get('ok') is not True or not tracks<=set(profile.get('direct_motion',{}))
                or not tracks<=set(profile.get('max_speed',{}))):
            raise ValueError('5ms moving receiver lacks positive direct motion on every layout track')
    cap,plan=stock_capture(raw,STEP);verify_plan(plan)
    admission=load(raw/'admission.json');scene=load(raw/'scene.json');clock=load(raw/'clock-evidence.json')
    if (admission.get('schema')!='pico-timed-capture-admission-v1' or admission['status']!='admitted'
            or not admission['episodes'] or (raw/clock['receiver']).resolve()!=receiver):
        raise ValueError('fresh 5ms stock smoke has no actual ordinary independently admitted clip with this receiver')
    entry=dict(id=admission['id'],plan=str(raw/'plan.json'),park=scene['park']['park'],skateboard=scene['skateboard']['id'])
    material=smoke_material(raw,entry,admission,expected_step=STEP)
    actual=source_contacts(load(raw/'receipts.json'),plan)
    delivered=sorted({c['finger'] for c in actual})
    supported=sorted({c['track'] for c in load(raw/'labels.json')['contacts']})
    if delivered!=[0,1,2] or not supported or not set(supported)<=set(delivered):
        raise ValueError('5ms stock smoke must deliver actual index, middle and spin contacts with nonempty independent support')
    if deep:
        from assemble_timed_pico_corpus import registered
        proof=registered(raw,entry,plan)
        if proof['bundle_digest']!=admission['bundle_digest']:
            raise ValueError('5ms stock smoke did not reproduce ordinary independent bundle')
    return dict(schema=SCHEMA,summary=str(summary_path),summary_sha256=file_hash(summary_path),report_step_us=STEP,
        trajectory_version=timed.VERSION_5MS,candidate_sha256=summary['candidate_sha256'],original_sha256=summary['original_sha256'],
        prepared_bytes=prepared_size,firmware_files={k:dict(path=str(paths[k]),sha256=file_hash(paths[k])) for k in fields[:5]},
        restored=restored,receiver=str(receiver),receiver_profiles={','.join(map(str,k)):v for k,v in sorted(profiles.items())},
        stock_smoke=str(raw),stock_smoke_id=admission['id'],stock_seed=plan['seed'],stock_admission_sha256=file_hash(raw/'admission.json'),stock_episodes=admission['episodes'],
        delivered_tracks=delivered,supported_tracks=supported,stock_material=material)


def extend_epoch_binding(previous,row):
    """Append fresh source bindings without creating a new hardware epoch."""
    if (row.get('physical_epoch_extension') is not True
            or previous['manifest_sha256']!=row['old_manifest_sha256']
            or set(row['new_plan_sha256'])!=set(row['new_ids'])
            or len(row['new_ids'])!=len(set(row['new_ids']))
            or set(row['new_ids'])&(set(previous['retimed_plan_sha256'])|set(previous['descriptor']['historical_ids']))):
        raise ValueError('invalid same-epoch append-only physical source extension')
    return dict(previous,manifest_sha256=row['new_manifest_sha256'],
        retimed_plan_sha256=previous['retimed_plan_sha256']|row['new_plan_sha256'],
        extensions=[*previous.get('extensions',[]),row])


def _validate_epoch_extensions(root,proof,state):
    """Reproduce the exact original epoch and every subsequent append transaction."""
    origin=root/proof['audit_dir'];receipt=load(origin/'migration.json')
    if (receipt['schema']!=SCHEMA or receipt['status']!='committed'
            or file_hash(origin/'campaign-after.json')!=receipt['ledger_after_sha256']):
        raise ValueError('retained original physical epoch transaction differs')
    current=load(origin/'campaign-after.json')['physical_epoch']
    if current.get('extensions') or current['manifest_sha256']!=file_hash(origin/'manifest-after.json'):
        raise ValueError('invalid original physical epoch binding')
    original_hash=current['manifest_sha256']
    for row in proof['extensions']:
        audit=root/row['audit_dir']
        if not audit.resolve().is_relative_to(root):
            raise ValueError('physical epoch extension audit escapes run root')
        receipt=load(audit/'migration.json')
        if (receipt['schema']!='recursive-cell-manifest-extension-v1'
                or receipt['status'] not in ('prepared','committed') or receipt['migration']!=row
                or row not in state.get('manifest_migrations',[])
                or file_hash(audit/'manifest-before.json')!=row['old_manifest_sha256']
                or file_hash(audit/'manifest-after.json')!=row['new_manifest_sha256']
                or file_hash(audit/'old-attempts.json')!=row['old_attempts_sha256']
                or file_hash(audit/'campaign-before.json')!=receipt['ledger_before_sha256']
                or file_hash(audit/'campaign-after.json')!=receipt['ledger_after_sha256']):
            raise ValueError('same physical epoch extension retained audit differs')
        before,after=load(audit/'manifest-before.json'),load(audit/'manifest-after.json')
        old_rows=before['recordings'];new_rows=after['recordings'];ids=set(row['new_ids'])
        if row.get('insertion_mode')=='continuous-before-unused-v1':
            from extend_recursive_continuous_manifest import smoke_evidence, insert_continuous
            saved_smoke=row['continuous_smoke']
            if smoke_evidence(saved_smoke['raw'],current['qualification']['receiver'],deep=False)!=saved_smoke:
                raise ValueError('continuous physical smoke evidence changed')
            from run_timed_pico_campaign import CONTINUOUS_CLIP_CAPS
            if row['continuous_clip_cap'] not in CONTINUOUS_CLIP_CAPS:
                raise ValueError('invalid explicit continuous cap')
            attempted=load(audit/'old-attempts.json')
            lookup={r['id']:r for r in new_rows if r['id'] in ids}
            assigned={}
            for entry in row['insertions']:
                cell=(entry['park'],entry['skateboard'])
                if cell in assigned:raise ValueError('duplicate continuous condition insertion')
                assigned[cell]=[lookup[rid] for rid in entry['new_ids']]
            reproduced,insertions=insert_continuous(old_rows,attempted,assigned)
            if (after!=dict(before,recordings=reproduced) or insertions!=row['insertions']
                    or [r['id'] for group in assigned.values() for r in group]!=row['new_ids']
                    or any(r['id'] in ids for r in old_rows)):
                raise ValueError('continuous extension changed existing rows or quota/condition')
        else:
            cell=(row['park'],row['skateboard'])
            cell_rows=[i for i,r in enumerate(old_rows) if (r['park'],r['skateboard'])==cell]
            pos=max(cell_rows)+1
            fresh=new_rows[pos:pos+len(ids)]
            if (after!=dict(before,recordings=old_rows[:pos]+fresh+old_rows[pos:])
                    or [r['id'] for r in fresh]!=row['new_ids'] or any((r['park'],r['skateboard'])!=cell for r in fresh)
                    or any(r['id'] in ids for r in old_rows)
                    or any({k:v for k,v in r.items() if k not in ('plan','id')}!=
                        {k:v for k,v in old_rows[cell_rows[0]].items() if k not in ('plan','id')} for r in fresh)):
                raise ValueError('same physical epoch extension changed existing rows or quota/condition')
        previous=load(audit/'campaign-before.json');updated=load(audit/'campaign-after.json')
        next_proof=extend_epoch_binding(current,row)
        changing={'manifest_sha256','physical_epoch','manifest_migrations','composite_smoke','prior_pilot_smoke'}
        if row.get('insertion_mode')=='continuous-before-unused-v1':
            changing.add('continuous_clips_per_recording')
            cap=row['continuous_clip_cap']
            if (previous.get('continuous_clips_per_recording',cap)!=cap or updated.get('continuous_clips_per_recording')!=cap
                    or state.get('continuous_clips_per_recording')!=cap):
                raise ValueError('continuous extension cannot change its established clip cap')
            promotion=row.get('promoted_smoke')
            if promotion:
                from trueskate_ai.collection.skateboards import quotas
                goals=quotas(before['quotas'])
                old_progress={(q['park'],q['skateboard']):q['clips'] for q in previous['quota_progress']}
                cell=next((k for k in goals if old_progress[k]<goals[k]),None)
                rid=promotion['id'];count=promotion['clips'];entry=lookup[rid]
                raw=root/rid
                if (cell!=(promotion['park'],promotion['skateboard']) or cell!=(entry['park'],entry['skateboard'])
                        or rid!=saved_smoke['id'] or rid in previous['recordings']
                        or not 1<=count==len(saved_smoke['episodes'])<=goals[cell]-old_progress[cell]
                        or promotion['source_plan_sha256']!=row['new_plan_sha256'][rid]
                        or row['insertions'][0]['new_ids'][0]!=rid
                        or smoke_evidence(raw,current['qualification']['receiver'],deep=False)!=promotion['target_proof']
                        or {k:v for k,v in promotion['target_proof'].items() if k!='raw'}!=
                           {k:v for k,v in saved_smoke.items() if k!='raw'}
                        or state['recordings'].get(rid)!='admitted'):
                    raise ValueError('promoted continuous smoke differs from actual same-cell independent receipt')
                expected_records=dict(previous['recordings'],**{rid:'admitted'})
                expected_quota=[dict(q,clips=q['clips']+count) if (q['park'],q['skateboard'])==cell else q
                                for q in previous['quota_progress']]
                if updated['recordings']!=expected_records or updated['quota_progress']!=expected_quota:
                    raise ValueError('continuous smoke promotion changed other dispositions or quota')
                changing.update(('recordings','quota_progress'))
        if (previous['physical_epoch']!=current or updated['physical_epoch']!=next_proof
                or previous['manifest_sha256']!=row['old_manifest_sha256'] or updated['manifest_sha256']!=row['new_manifest_sha256']
                or updated['manifest_migrations']!=[*previous.get('manifest_migrations',[]),row]
                or {k:v for k,v in previous.items() if k not in changing}!={k:v for k,v in updated.items() if k not in changing}):
            raise ValueError('same physical epoch extension changed dispositions, quota, or fault boundary')
        for field,mutable in (('prior_pilot_smoke',{'bulk_manifest_sha256','bulk_plan_sha256'}),
                              ('composite_smoke',{'manifest_sha256','audit_dir'})):
            old_binding,new_binding=previous.get(field),updated.get(field)
            if ((old_binding is None)!=(new_binding is None)
                    or old_binding is not None and {k:v for k,v in old_binding.items() if k not in mutable}!=
                    {k:v for k,v in new_binding.items() if k not in mutable}):
                raise ValueError('same physical epoch extension changed prior smoke material')
            if field=='prior_pilot_smoke' and old_binding and any(
                    new_binding['bulk_plan_sha256'].get(rid)!=digest for rid,digest in old_binding['bulk_plan_sha256'].items()):
                raise ValueError('same physical epoch extension changed prior carried source hashes')
        # The 5ms epoch did not change. All previously counted 5ms failures
        # remain counted, including those that predate this source extension.
        for rid,failure in previous.get('capture_failures',{}).items():
            if (state.get('capture_failures',{}).get(rid)!=failure
                    or file_hash(root/rid/'retry-recovery'/'proof.json')!=failure['proof_sha256']):
                raise ValueError('same physical epoch extension cannot erase prior hardware faults')
        if previous.get('retry_clean_faults') is not None and state.get('retry_clean_faults')!=previous['retry_clean_faults']:
            raise ValueError('same physical epoch extension cannot change previous hardware fault cap')
        current=next_proof
    if current!=proof or any(state.get(k)!=updated.get(k) for k in ('prior_pilot_smoke','composite_smoke')):
        raise ValueError('same physical epoch extension chain does not reproduce current proof and carried smoke')
    return original_hash


def validate_epoch(manifest,root,state):
    """Rehash immutable qualification, manifest and historical fault boundary."""
    manifest,root=Path(manifest).resolve(),Path(root).resolve();source=load(manifest)
    descriptor=source.get('physical_epoch');proof=state.get('physical_epoch')
    if not descriptor or not proof or descriptor!=proof.get('descriptor') or descriptor.get('schema')!=SCHEMA:
        raise ValueError('5ms collection requires explicit independently qualified physical epoch binding')
    if (proof['manifest_sha256']!=file_hash(manifest) or state['manifest_sha256']!=file_hash(manifest)
            or descriptor['report_step_us']!=STEP or descriptor['trajectory_version']!=timed.VERSION_5MS
            or descriptor['qualification_sha256']!=sha(serialized(proof['qualification']))):
        raise ValueError('physical epoch manifest or qualification identity differs')
    if qualification(Path(proof['qualification']['summary']),deep=False)!=proof['qualification']:
        raise ValueError('positive physical epoch qualification evidence changed')
    audit=root/proof['audit_dir']
    if not audit.resolve().is_relative_to(root):raise ValueError('physical epoch audit escapes run root')
    original_hash=_validate_epoch_extensions(root,proof,state) if proof.get('extensions') else proof['manifest_sha256']
    if (file_hash(audit/'manifest-before.json')!=descriptor['source_manifest_sha256']
            or file_hash(audit/'manifest-after.json')!=original_hash or file_hash(audit/'campaign-before.json')!=descriptor['ledger_before_sha256']
            or load(audit/'qualification.json')!=proof['qualification']
            or file_hash(audit/'old-attempts.json')!=descriptor['old_attempts_sha256']):
        raise ValueError('physical epoch retained transaction evidence differs')
    historical=set(descriptor['historical_ids']);prior_failures=descriptor['prior_failure_sha256']
    old_state=load(audit/'campaign-before.json')
    if descriptor['prior_retry_clean_faults'] is not None and state.get('retry_clean_faults')!=descriptor['prior_retry_clean_faults']:
        raise ValueError('physical epoch cannot change the previous hardware fault cap')
    for rid,digest in prior_failures.items():
        if file_hash(root/rid/'retry-recovery'/'proof.json')!=digest:
            raise ValueError('physical epoch earlier fault recovery proof changed')
    if ({rid:value['proof_sha256'] for rid,value in old_state.get('capture_failures',{}).items()}!=prior_failures or
            any(state.get('capture_failures',{}).get(rid,{}).get('proof_sha256')!=digest for rid,digest in prior_failures.items())):
        raise ValueError('physical epoch cannot erase or change earlier hardware failures')
    rows=source['recordings'];ids={r['id'] for r in rows}
    if not historical<=ids or set(proof['retimed_plan_sha256'])!=ids-historical:
        raise ValueError('physical epoch historical or future plan identities changed')
    for row in rows:
        rid=row['id'];path=(manifest.parent/row['plan']).resolve();step=timed.physical_step(load(path),require_version=True)
        if rid not in historical and (step!=STEP or file_hash(path)!=proof['retimed_plan_sha256'][rid]):
            raise ValueError('unused future physical epoch plan differs from 5ms binding')
        if rid in historical and step!=timed.STEP_US:
            raise ValueError('earlier physical epoch source plan was rewritten')
    return proof
