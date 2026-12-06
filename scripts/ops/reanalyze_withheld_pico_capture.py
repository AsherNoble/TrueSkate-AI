#!/usr/bin/env python3
"""Explicit offline reanalysis of a completed, unadmitted post-smoke recording.

Only a previously withheld current-cell recording is eligible. Positive new
independent labels are derived, archived and published, but ordinary campaign
registration alone may count clips within the still available quota.
"""
import argparse
from copy import deepcopy
import os
import fcntl
import json
from pathlib import Path

from collect_timed_pico_capture import file_hash,load
from extend_recursive_smoke_manifest import retain,serialized,sha
from reanalyze_recursive_smoke import (SCHEMA,EXISTING_PROFILE,REPEAT_PROFILE,supported_profiles,
    recover_pending,qualify_candidate,snapshot,hashes,finalize)
from run_timed_pico_campaign import read_campaign,smoke_source_binding
from supervise_recursive_bulk import campaign_progress
from trueskate_ai.collection.skateboards import quotas
from xr2_timed_paths.frame_witness import cadence

SCOPE='post-smoke-withheld'
READY='independently reanalysed; ready for ordinary admission'


def validate_post_reanalysis(root,rid,saved):
    folder=root/rid;audit=root/saved['audit_dir']
    if not audit.resolve().is_relative_to(root.resolve()):raise ValueError('post-smoke reanalysis audit escapes campaign')
    receipt=load(audit/'reanalysis.json')
    if (receipt.get('schema')!=SCHEMA or receipt.get('scope')!=SCOPE or receipt.get('status')!='committed'
            or receipt['id']!=rid or receipt['new_source_sha256']!=saved['source_sha256']
            or receipt['new_eligible']!=saved['max_eligible_clips']
            or saved['max_eligible_clips']!=len(saved['eligible_episodes'])
            or saved['eligibility_profile']!=receipt['eligibility_profile']
            or smoke_source_binding(folder)!=saved['source_sha256']
            or file_hash(folder/cadence.MANIFEST)!=receipt['after_sha256'][cadence.MANIFEST]):
        raise ValueError('post-smoke reanalysis proof or exact source binding differs')
    return saved


def current_capacity(manifest,root,state,row):
    goals=quotas(load(manifest)['quotas'])
    progress=campaign_progress(manifest,root,goals)
    if not progress['smoke'] or progress['stop']:
        raise ValueError('post-smoke reanalysis requires a proven smoke and no hardware fault cap')
    actual=dict.fromkeys(goals,0)
    for q in state.get('quota_progress',[]):actual[q['park'],q['skateboard']]=q['clips']
    first=next((key for key in goals if actual[key]<goals[key]),None)
    key=row['park'],row['skateboard']
    if key!=first:raise ValueError('withheld recording is not in the current unfinished quota cell')
    remaining=goals[key]-actual[key]
    for pending in state.get('pending_exports',[]):
        if (pending['park'],pending['skateboard'])==key:remaining-=pending['reserved_clips']
    # Already audited but not yet registered reanalyses retain their finite
    # possible yield. Never crowd later immutable or pending reservations out.
    for other,record in state.get('post_smoke_reanalyses',{}).items():
        if state['recordings'].get(other)==READY and (record['park'],record['skateboard'])==key:
            remaining-=record['max_eligible_clips']
    return remaining


def reanalyze(manifest,root,profile,ids,*,repeat_short=False):
    manifest,root=Path(manifest).resolve(),Path(root).resolve();ledger=root/'campaign.json'
    if profile not in supported_profiles() or profile==EXISTING_PROFILE:
        raise ValueError('withheld reanalysis needs explicit new stock timing profile')
    if not ids or len(set(ids))!=len(ids):raise ValueError('distinct explicit withheld IDs required')
    if load(ledger)['manifest_sha256']!=file_hash(manifest):raise ValueError('campaign ledger has another manifest version')
    recover_pending(root)
    rows={row['id']:row for row in read_campaign(manifest)}
    if not set(ids)<=set(rows):raise ValueError('requested reanalysis ID is not in the finite manifest')
    report=[]
    for rid in ids:
        state=load(ledger);row=rows[rid];raw=root/rid
        prior=state.get('post_smoke_reanalyses',{}).get(rid)
        if prior:
            if state['recordings'].get(rid)=='admitted':raise ValueError('cannot reanalyse already admitted target')
            validate_post_reanalysis(root,rid,prior)
            report.append(dict(id=rid,status='unchanged',reason='already independently reanalysed'));continue
        if (state['recordings'].get(rid)!='withheld independent timing evidence' or
                rid in state.get('incomplete_smoke',{}) or any((raw/n).exists() for n in ('admission.json','admitted-bundle','sources.json'))):
            raise ValueError('target must be completed, independently withheld and never registered post-smoke raw')
        from prior_pilot_smoke import stock_capture
        from trueskate_ai.control import pico_timed_path as timed
        stock_capture(raw,timed.physical_step(load(raw/'plan.json'),require_version=True))
        old=load(raw/'clock-evidence.json')
        if old['status']!='withheld' or (raw/'labels.json').exists():raise ValueError('target has conflicting withheld proof')
        from trueskate_ai.model1.pico_clips import MARKERS
        if any((raw/m).exists() or (raw/'native.mp4').with_suffix(m).exists() for m in MARKERS):
            raise ValueError('withheld target has contamination marker')
        remaining=current_capacity(manifest,root,state,row)
        if remaining<=0:
            report.append(dict(id=rid,status='unchanged',reason='all remaining quota is already reserved'));continue
        cap=state.get('clips_per_recording',3)
        repeat=bool(repeat_short or state.get('repeat_short_windows'))
        if repeat and cap!=4:raise ValueError('repeat-short reanalysis needs existing four-clip cap')
        old_binding=smoke_source_binding(raw)
        print('reanalysing withheld',rid,flush=True)
        candidate=qualify_candidate(raw,root,old,profile,remaining,cap,repeat)
        if candidate['status']!='passed' or not candidate.get('eligible_episodes'):
            report.append(dict(id=rid,status='unchanged',reason=candidate.get('reason','no independently eligible clips')));continue
        count=len(candidate['eligible_episodes'])
        if count>remaining:raise ValueError('candidate exceeds actual unreserved quota')
        before=snapshot(raw);before['campaign.json']=ledger.read_bytes();after=dict(candidate['files'])
        old_sha,new_sha=sha(before['clock-evidence.json']),sha(after['clock-evidence.json'])
        audit=root/'smoke-reanalysis'/f'{rid}-{old_sha[:12]}-{new_sha[:12]}'
        record=dict(schema=SCHEMA,scope=SCOPE,id=rid,alignment_profile=profile,previous_eligible=0,new_eligible=count,
            previous_source_sha256=old_binding,new_source_sha256=candidate['source_sha256'],old_clock_sha256=old_sha,
            new_clock_sha256=new_sha,audit_dir=str(audit.relative_to(root)),eligibility_profile=REPEAT_PROFILE if repeat else 'historical-distinct-fallback')
        saved=dict(source_sha256=candidate['source_sha256'],eligible_episodes=candidate['eligible_episodes'],
            max_eligible_clips=count,park=row['park'],skateboard=row['skateboard'],audit_dir=record['audit_dir'],
            eligibility_profile=record['eligibility_profile'])
        updated=deepcopy(state);updated.setdefault('post_smoke_reanalyses',{})[rid]=saved;updated['recordings'][rid]=READY
        after['campaign.json']=serialized(updated)
        for side,values in (('before',before),('after',after)):
            for name,content in values.items():
                if content is not None:retain(audit/side/name,content)
        receipt=dict(record,status='prepared',before_sha256=hashes(before),after_sha256=hashes(after),raw_sha256=candidate['raw_sha256'])
        retain(audit/'reanalysis.json',serialized(receipt));finalize(root,audit)
        report.append(dict(id=rid,status='reanalysed; ready for ordinary admission',eligible=count,audit=str(audit.relative_to(root))))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--profile',choices=tuple(p for p in supported_profiles() if p!=EXISTING_PROFILE),required=True)
    p.add_argument('--id',action='append',required=True);p.add_argument('--repeat-short-windows',action='store_true')
    a=p.parse_args();os.umask(0o077)
    with (a.run_root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report=reanalyze(a.manifest,a.run_root,a.profile,a.id,repeat_short=a.repeat_short_windows)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
