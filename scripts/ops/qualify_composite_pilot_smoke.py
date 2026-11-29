#!/usr/bin/env python3
"""Explicitly qualify the pilot's three native lesson lengths across real captures.

The first Inbound/slot-0 condition is unchanged. Every selected clip goes
through the ordinary independent registration; only the unnecessary requirement
that all three lengths share one movie is replaced. The explicit order reserves
the independently valid long clip before earlier shorter deferred recordings.
"""
import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path

from collect_timed_pico_capture import file_hash,load,save
from extend_recursive_smoke_manifest import retain,serialized,sha
from trueskate_ai.collection.skateboards import PARKS,pilot_quotas,quotas
from trueskate_ai.control import pico_timed_path as timed

SCHEMA='recursive-composite-pilot-smoke-v1'
CONDITION=(PARKS[0],0)
LENGTHS={120,300,600}


def validate_composite(manifest,root,proof,*,state=None):
    """Recheck exact actual registered receipts rather than candidate episodes."""
    from prior_pilot_smoke import smoke_material
    from run_timed_pico_campaign import read_campaign
    manifest,root=Path(manifest).resolve(),Path(root).resolve()
    state=load(root/'campaign.json') if state is None else state
    source=load(manifest)
    if (proof.get('schema')!=SCHEMA or proof['manifest_sha256']!=file_hash(manifest)
            or state['manifest_sha256']!=file_hash(manifest) or quotas(source['quotas'])!=quotas(pilot_quotas())
            or proof['condition']!=dict(park=CONDITION[0],skateboard=CONDITION[1])
            or proof['report_step_us']!=timed.STEP_US or proof['trajectory_version']!=timed.VERSION
            or proof['frame_witness_source']!='game-display-cadence' or proof['episode_lengths']!=sorted(LENGTHS)):
        raise ValueError('composite smoke does not bind the exact pilot condition and stock 2ms mode')
    rows={row['id']:row for row in read_campaign(manifest)}
    items=proof['recordings'];ids=[r['id'] for r in items]
    if len(items)<2 or len(set(ids))!=len(ids) or not set(ids)<=set(rows):
        raise ValueError('composite smoke needs distinct actual pilot recordings')
    actual=set();count=0
    for item in items:
        rid=item['id'];entry=rows[rid];folder=root/rid
        if (entry['park'],entry['skateboard'])!=CONDITION or state['recordings'].get(rid)!='admitted':
            raise ValueError('composite smoke recording is not admitted in first pilot condition')
        admission=load(folder/'admission.json')
        if (admission.get('schema')!='pico-timed-capture-admission-v1' or admission['status']!='admitted' or admission['id']!=rid
                or admission['episodes']!=item['episodes'] or file_hash(folder/'admission.json')!=item['admission_sha256']
                or smoke_material(folder,entry,admission)!=item['material']):
            raise ValueError('actual composite smoke registration or source bytes changed: '+rid)
        actual.update(n for _,n in admission['episodes']);count+=len(admission['episodes'])
    if (actual!=LENGTHS or count!=proof['clips'] or count>quotas(pilot_quotas())[CONDITION]
            or 600 not in {n for _,n in items[0]['episodes']}):
        raise ValueError('composite smoke lacks actual long-first mixed three-length coverage')
    audit=root/proof['audit_dir']
    if (not audit.resolve().is_relative_to(root) or file_hash(audit/'ledger-before.json')!=proof['ledger_before_sha256']
            or load(audit/'proof.json')!=proof):
        raise ValueError('composite smoke audit snapshots changed')
    return proof


def options(saved,cap):
    result={'clips_per_recording':cap} if cap!=3 else {}
    if saved.get('eligibility_profile')=='repeat-short-v1':result['repeat_short_windows']=True
    return result


def qualify(manifest,root,ids,*,selected_only_pack=False,frame_transform=None):
    from run_timed_pico_campaign import read_campaign,smoke_source_binding,choose_episodes,register
    from prior_pilot_smoke import smoke_material,stock_2ms_capture
    manifest,root=Path(manifest).resolve(),Path(root).resolve()
    ledger=root/'campaign.json';before=ledger.read_bytes();state=json.loads(before)
    if state.get('composite_smoke'):
        proof=validate_composite(manifest,root,state['composite_smoke'],state=state)
        if [r['id'] for r in proof['recordings']]!=ids:raise ValueError('composite smoke already bound to another recording order')
        return proof
    if (state['manifest_sha256']!=file_hash(manifest) or quotas(load(manifest)['quotas'])!=quotas(pilot_quotas())
            or any(v=='admitted' for v in state['recordings'].values())):
        raise ValueError('composite smoke requires original unadmitted exact 50-clip pilot')
    rows={r['id']:r for r in read_campaign(manifest)}
    incomplete=state.get('incomplete_smoke',{})
    if len(ids)<2 or len(set(ids))!=len(ids) or not set(ids)<=set(incomplete):
        raise ValueError('explicit distinct incomplete pilot recordings are required')
    selected_only_pack=bool(selected_only_pack or state.get('selected_only_pack'))
    frame_transform=frame_transform or state.get('frame_transform')
    cap=state.get('clips_per_recording',3);remaining=quotas(pilot_quotas())[CONDITION]
    planned=[];seen=set()
    for rid in ids:
        entry=rows[rid];folder=root/rid;saved=incomplete[rid]
        if (entry['park'],entry['skateboard'])!=CONDITION or smoke_source_binding(folder)!=saved['source_sha256']:
            raise ValueError('composite recording differs from its first-condition independent source binding')
        stock_2ms_capture(folder)
        if load(folder/'clock-evidence.json')['status']!='passed':raise ValueError('composite recording is not positively independently timed')
        chosen=choose_episodes(load(folder/'native_pts.json'),load(folder/'labels.json'),smoke=False,remaining=remaining,**options(saved,cap))
        if not chosen or len(chosen)>remaining or len(chosen)>len(saved['eligible_episodes']):
            raise ValueError('composite candidate exceeds independently audited eligible clips')
        planned.append(dict(id=rid,episodes=chosen,source_sha256=saved['source_sha256']))
        seen.update(n for _,n in chosen);remaining-=len(chosen)
    if seen!=LENGTHS or 600 not in {n for _,n in planned[0]['episodes']}:
        raise ValueError('explicit long-first candidates do not supply all three independent lengths')
    audit=root/'composite-smoke';audit.mkdir(exist_ok=True)
    retain(audit/'manifest.json',manifest.read_bytes());retain(audit/'ledger-before.json',before)
    intent=dict(schema=SCHEMA,manifest_sha256=file_hash(manifest),ledger_before_sha256=sha(before),planned=planned)
    if selected_only_pack:intent['selected_only_pack']=True
    if frame_transform:intent['frame_transform']=frame_transform
    intent_path=audit/'intent.json'
    if intent_path.exists() and load(intent_path)!=intent:
        # An interrupted pre-pack intent can explicitly choose a faster pixel
        # packing transform only before ANY immutable admission is finalized.
        # The source IDs, source bindings, quotas and exact planned episodes
        # cannot change. Preserve the old intent byte-for-byte.
        old_intent=load(intent_path)
        packing={'selected_only_pack','frame_transform'}
        if ({k:v for k,v in old_intent.items() if k not in packing}!=
                {k:v for k,v in intent.items() if k not in packing}
                or any((root/rid/name).exists() for rid in ids for name in ('admission.json','admitted-bundle'))):
            raise ValueError('existing composite intent or finalized registration cannot change')
        old_bytes=intent_path.read_bytes()
        retain(audit/f'intent-prior-{sha(old_bytes)[:16]}.json',old_bytes)
        save(intent_path,intent)
    else:retain(intent_path,serialized(intent))
    # Registration is the existing full independent admission path. Interruption
    # may leave an immutable packed receipt, which the same exact intent can
    # safely reverify on retry; no capture is ever actuated here.
    remaining=quotas(pilot_quotas())[CONDITION];items=[]
    for plan in planned:
        rid=plan['id'];entry=rows[rid];folder=root/rid
        opts=options(incomplete[rid],cap)
        if selected_only_pack:opts['selected_only_pack']=True
        if frame_transform:opts['frame_transform']=frame_transform
        actual=register(folder,entry,smoke=False,remaining=remaining,**opts)
        if actual['status']!='admitted' or actual['episodes']!=plan['episodes']:
            raise ValueError('registered composite episodes differ from independently checked planned selection')
        items.append(dict(id=rid,episodes=actual['episodes'],admission_sha256=file_hash(folder/'admission.json'),
                         material=smoke_material(folder,entry,actual)))
        remaining-=len(actual['episodes'])
    clips=sum(len(r['episodes']) for r in items)
    proof=dict(schema=SCHEMA,manifest_sha256=file_hash(manifest),condition=dict(park=CONDITION[0],skateboard=CONDITION[1]),
               report_step_us=timed.STEP_US,trajectory_version=timed.VERSION,frame_witness_source='game-display-cadence',
               episode_lengths=sorted(LENGTHS),clips=clips,recordings=items,audit_dir=str(audit.relative_to(root)),
               ledger_before_sha256=sha(before))
    updated=deepcopy(state);updated['composite_smoke']=proof
    if selected_only_pack:updated['selected_only_pack']=True
    if frame_transform:updated['frame_transform']=frame_transform
    for item in items:updated['recordings'][item['id']]='admitted'
    updated['quota_progress']=[dict(park=p,skateboard=b,clips=clips if (p,b)==CONDITION else 0)
                               for p,b in quotas(pilot_quotas())]
    retain(audit/'proof.json',serialized(proof));retain(audit/'ledger-after.json',serialized(updated))
    validate_composite(manifest,root,proof,state=updated)
    if ledger.read_bytes()!=before:raise ValueError('pilot ledger changed during composite registration')
    save(ledger,updated)
    return proof


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--recordings',nargs='+',required=True,help='explicit first-condition source IDs, long clip first')
    p.add_argument('--selected-only-pack','--selected-only',dest='selected_only_pack',action='store_true')
    p.add_argument('--frame-transform',choices=('full-rgb24-cv2-area-128x288-v1','pyav-area-rgb24-128x288-v1'))
    a=p.parse_args();os.umask(0o077)
    with (a.run_root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=qualify(a.manifest,a.run_root,a.recordings,selected_only_pack=a.selected_only_pack,frame_transform=a.frame_transform)
    print(json.dumps(dict(status='passed',clips=result['clips'],episode_lengths=result['episode_lengths'],
                          ids=[r['id'] for r in result['recordings']])))


if __name__=='__main__':main()
