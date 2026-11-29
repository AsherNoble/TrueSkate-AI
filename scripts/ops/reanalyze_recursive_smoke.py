#!/usr/bin/env python3
"""Reanalyse unadmitted incomplete smoke rows under an explicit new frame profile.

No capture, firmware, gesture or network action occurs. The original movie,
receipts, capture/cleanup and raw input bytes remain unchanged. A staged full
independent computation must raise the count of eligible real clips before the
new witness and labels can replace *unadmitted* derived metadata. Every change
has exact before/after snapshots and an interruption-recoverable audit receipt.
"""
import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile

from collect_timed_pico_capture import file_hash,load,save
from extend_recursive_smoke_manifest import retain,serialized,sha
from run_timed_pico_campaign import (InsufficientSmokeCoverage,choose_episodes,read_campaign,smoke_source_binding)
from xr2_timed_paths import export_game_labels as export
from xr2_timed_paths.frame_witness import cadence
from trueskate_ai.collection.skateboards import quotas

SCHEMA='recursive-smoke-reanalysis-v1'
EXISTING_PROFILE='existing-proof'
REPEAT_PROFILE='repeat-short-v1'
MUTABLE=(cadence.MANIFEST,'labels.json','clock-evidence.json')  # clock proof published last


def physical_fingerprint(folder):
    """All retained raw bytes, except the three explicitly derived outputs."""
    result={}
    for path in sorted(folder.rglob('*')):
        if path.is_symlink(): raise ValueError('external/symlink raw capture evidence')
        if not path.is_file(): continue
        name=str(path.relative_to(folder))
        if name in (*MUTABLE,'.clock-export.lock'):continue
        result[name]=file_hash(path)
    if not all(name in result for name in ('native.mp4','receipts.json','capture.json','cleanup.json','recording.json','export.json','native_pts.json','plan.json')):
        raise ValueError('incomplete raw capture evidence for same-recording reanalysis')
    return result


def snapshot(folder):
    return {name:(folder/name).read_bytes() if (folder/name).is_file() else None for name in MUTABLE}


def hashes(values):return {name:sha(data) if data is not None else None for name,data in values.items()}


def replace(path,data):
    """Atomically publish an exact already retained byte stream."""
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as temp:
        staged=Path(temp.name)
        try:
            temp.write(data);temp.flush();os.fsync(temp.fileno());staged.replace(path)
        finally:staged.unlink(missing_ok=True)


def check_unadmitted(root,state):
    if any(status=='admitted' for status in state['recordings'].values()):
        raise ValueError('same-raw smoke reanalysis cannot rewrite any already admitted campaign')
    for rid in state['recordings']:
        if (root/rid/'admission.json').exists():
            raise ValueError('same-raw smoke reanalysis found already registered admission evidence')


def load_audit_bytes(audit,side,expected):
    values={}
    for name,digest in expected.items():
        path=audit/side/name
        data=path.read_bytes() if path.is_file() else None
        if (sha(data) if data is not None else None)!=digest:
            raise ValueError('reanalysis audit snapshot changed: '+side+'/'+name)
        values[name]=data
    return values


def finalize(root,audit):
    """Finish an exact prepared transaction, even after an interrupted rename."""
    receipt=load(audit/'reanalysis.json')
    if receipt['schema']!=SCHEMA or receipt['status'] not in ('prepared','committed'):
        raise ValueError('unknown reanalysis audit transaction')
    folder=root/receipt['id']; ledger=root/'campaign.json'
    if physical_fingerprint(folder)!=receipt['raw_sha256']:
        raise ValueError('raw capture bytes changed during reanalysis')
    old=load_audit_bytes(audit,'before',receipt['before_sha256'])
    new=load_audit_bytes(audit,'after',receipt['after_sha256'])
    current_ledger=sha(ledger.read_bytes())
    before_ledger,after_ledger=receipt['before_sha256']['campaign.json'],receipt['after_sha256']['campaign.json']
    if receipt['status']=='committed':
        # A later campaign invocation may have progressed the ledger. Never
        # rewrite it just because an old committed audit is still present.
        return receipt
    if current_ledger not in (before_ledger,after_ledger):
        raise ValueError('campaign ledger changed during prepared reanalysis')
    current_state=load(ledger)
    if receipt.get('scope')=='post-smoke-withheld':
        if (current_state['recordings'].get(receipt['id'])=='admitted' or
                any((folder/name).exists() for name in ('admission.json','admitted-bundle'))):
            raise ValueError('post-smoke reanalysis cannot replace a registered target')
    else:check_unadmitted(root,current_state)
    current=snapshot(folder)
    for name in MUTABLE:
        if current[name] not in (old[name],new[name]):
            raise ValueError('derived evidence changed outside prepared reanalysis: '+name)
        if new[name] is None:
            raise ValueError('positive reanalysis did not produce every derived output')
    for name in MUTABLE:
        if current[name]!=new[name]:replace(folder/name,new[name])
    if smoke_source_binding(folder)!=receipt['new_source_sha256']:
        raise ValueError('published reanalysis does not match exact newly checked source binding')
    if current_ledger!=after_ledger:replace(ledger,new['campaign.json'])
    if sha(ledger.read_bytes())!=after_ledger:raise RuntimeError('new campaign ledger bytes differ')
    receipt['status']='committed';save(audit/'reanalysis.json',receipt)
    return receipt


def recover_pending(root):
    audits=root/'smoke-reanalysis'
    if not audits.exists():return
    for path in sorted(audits.glob('*/reanalysis.json')):
        if load(path)['status']=='prepared':finalize(root,path.parent)


def receiver_path(raw,stage,path):
    source=(raw/path).resolve()
    if not source.is_dir():raise ValueError('original independently calibrated receiver is missing')
    # A historical receiver may live inside the capture directory; use its
    # unchanged staged equivalent so relative output provenance stays exact.
    return stage/source.relative_to(raw) if source.is_relative_to(raw) else source


def qualify_candidate(raw,root,old_proof,profile,remaining,clip_cap,repeat_short=False):
    """Compute from untouched source bytes with only new derived witness profile."""
    before=physical_fingerprint(raw)
    with tempfile.TemporaryDirectory(prefix='.smoke-reanalysis-stage-',dir=root) as name:
        stage=Path(name)
        shutil.copytree(raw,stage,copy_function=os.link,dirs_exist_ok=True,
            ignore=lambda directory,names: set(MUTABLE)|{'.clock-export.lock'} if Path(directory)==raw else set())
        manifest=load(raw/cadence.MANIFEST)
        same_profile=profile==EXISTING_PROFILE or manifest.get('alignment_profile')==profile
        if same_profile:
            if not repeat_short:return dict(status='unchanged',reason='profile already installed')
            if old_proof['status']!='passed':return dict(status='unchanged',reason='existing proof is not positive')
            (stage/cadence.MANIFEST).write_bytes((raw/cadence.MANIFEST).read_bytes())
        else:
            save(stage/cadence.MANIFEST,dict(manifest,alignment_profile=profile))
        if physical_fingerprint(stage)!=before:raise ValueError('staged raw evidence differs before compute')
        receiver=receiver_path(raw,stage,old_proof['receiver'])
        additional=[receiver_path(raw,stage,p) for p in old_proof.get('additional_receivers',[])]
        proof,labels=export.compute(stage,receiver,old_proof['max_time_us'],old_proof['max_position_error'],additional)
        if physical_fingerprint(raw)!=before or physical_fingerprint(stage)!=before:
            raise ValueError('raw capture changed during independent reanalysis')
        if proof['status']!='passed' or not labels:
            return dict(status='unchanged',reason=proof.get('reason','independent reanalysis withheld'))
        if (proof['video_sha256']!=before['native.mp4'] or proof['receipts_sha256']!=before['receipts.json']
                or proof['receiver']!=old_proof['receiver'] or proof.get('additional_receivers',[])!=old_proof.get('additional_receivers',[])):
            raise ValueError('reanalysis changed raw movie, receipt, or calibrated receiver identity')
        # If the old report reached receiver verification, it must be the
        # exact same calibrated input bytes. Otherwise compute independently
        # verifies the same already recorded receiver path for the first time.
        for key in ('receiver_raw_sha256','additional_receiver_raw_sha256'):
            if key in old_proof and proof.get(key)!=old_proof[key]:
                raise ValueError('original calibrated receiver bytes changed')
        proof_bytes,label_bytes=export.serialize(proof),export.serialize(labels)
        if same_profile and (proof_bytes!=(raw/'clock-evidence.json').read_bytes() or label_bytes!=(raw/'labels.json').read_bytes()):
            return dict(status='unchanged',reason='existing positive proof did not reproduce byte-identically')
        (stage/'clock-evidence.json').write_bytes(proof_bytes)
        (stage/'labels.json').write_bytes(label_bytes)
        pts=load(stage/'native_pts.json')
        candidates=choose_episodes(pts,labels,smoke=False,remaining=remaining,clips_per_recording=clip_cap,repeat_short_windows=repeat_short)
        try:
            full=choose_episodes(pts,labels,smoke=True)
        except InsufficientSmokeCoverage:
            full=[]
        return dict(status='passed',files=snapshot(stage),raw_sha256=before,
                    source_sha256=smoke_source_binding(stage),eligible_episodes=candidates,full_smoke=full)


def supported_profiles():
    return (cadence.ABSOLUTE_PROFILE,cadence.ABSOLUTE_EQUAL_PAIR_PROFILE,cadence.ABSOLUTE_BOOKENDS_PROFILE,
            cadence.BIDIRECTIONAL_PROFILE,EXISTING_PROFILE)


def reanalyze(manifest,root,profile,ids=None,*,repeat_short=False):
    manifest,root=Path(manifest).resolve(),Path(root).resolve()
    if (profile not in supported_profiles()
            or (profile==EXISTING_PROFILE and not repeat_short)):
        raise ValueError('unsupported explicit reanalysis profile')
    ledger=root/'campaign.json'
    if load(ledger)['manifest_sha256']!=file_hash(manifest):raise ValueError('campaign ledger has another manifest version')
    recover_pending(root)
    rows=read_campaign(manifest); remaining=quotas(load(manifest)['quotas'])
    state=load(ledger);check_unadmitted(root,state)
    if repeat_short and state.get('clips_per_recording')!=4:
        raise ValueError('repeat-short reanalysis requires existing four-clip cap')
    if any((root/row['id']/'admission.json').exists() for row in rows):
        raise ValueError('same-raw reanalysis found admission evidence in a manifest row')
    partial=state.get('incomplete_smoke',{})
    if ids is not None and (len(set(ids))!=len(ids) or not set(ids)<=set(partial)):
        raise ValueError('requested row is not an unadmitted incomplete smoke')
    picked=set(ids) if ids is not None else set(partial)
    report=[]
    reconsidered=any(r.get('reconsidered_smoke') for r in state.get('smoke_reanalyses',[]))
    for row in rows:
        rid=row['id']
        if rid not in picked:continue
        state=load(ledger);check_unadmitted(root,state)
        prior=state['incomplete_smoke'][rid]; raw=root/rid
        if (raw/'admission.json').exists() or smoke_source_binding(raw)!=prior['source_sha256']:
            raise ValueError('prior incomplete smoke raw binding differs: '+rid)
        from trueskate_ai.model1.pico_clips import MARKERS
        if any((raw/marker).exists() or (raw/'native.mp4').with_suffix(marker).exists()
               or (raw/'labels.json').with_suffix(marker).exists() for marker in MARKERS):
            raise ValueError('reanalysis cannot qualify contaminated source evidence: '+rid)
        if any((raw/name).exists() for name in ('admitted-bundle','sources.json')):
            raise ValueError('reanalysis cannot rewrite an existing packaged admission: '+rid)
        old_proof=load(raw/'clock-evidence.json')
        old_count=len(prior['eligible_episodes'])
        if old_proof['status']=='passed':
            old_candidates=choose_episodes(load(raw/'native_pts.json'),load(raw/'labels.json'),smoke=False,
                    remaining=remaining[row['park'],row['skateboard']],clips_per_recording=state.get('clips_per_recording',3),
                    repeat_short_windows=prior.get('eligibility_profile')==REPEAT_PROFILE)
            old_count=max(old_count,len(old_candidates))
        print('reanalysing',rid,flush=True)
        candidate=qualify_candidate(raw,root,old_proof,profile,remaining[row['park'],row['skateboard']],state.get('clips_per_recording',3),repeat_short)
        if candidate['status']!='passed':
            report.append(dict(id=rid,status='unchanged',reason=candidate['reason'],previous_eligible=old_count));continue
        count=len(candidate['eligible_episodes'])
        if count<=old_count:
            report.append(dict(id=rid,status='unchanged',reason='eligible clip count did not increase',previous_eligible=old_count,new_eligible=count));continue
        before=snapshot(raw);before['campaign.json']=ledger.read_bytes()
        after=dict(candidate['files']); old_hash=sha(before['clock-evidence.json']); new_hash=sha(after['clock-evidence.json'])
        audit=root/'smoke-reanalysis'/f'{rid}-{old_hash[:12]}-{new_hash[:12]}'
        use_smoke=bool(candidate['full_smoke']) and not reconsidered
        record=dict(schema=SCHEMA,id=rid,alignment_profile=profile,previous_eligible=old_count,new_eligible=count,
                    reconsidered_smoke=use_smoke,previous_source_sha256=prior['source_sha256'],new_source_sha256=candidate['source_sha256'],
                    old_clock_sha256=old_hash,new_clock_sha256=new_hash,audit_dir=str(audit.relative_to(root)),
                    eligibility_profile=REPEAT_PROFILE if repeat_short else 'historical-distinct-fallback')
        new_state=deepcopy(state)
        new_state.setdefault('smoke_reanalyses',[]).append(record)
        if use_smoke:
            del new_state['incomplete_smoke'][rid]
            new_state['recordings'][rid]='same-raw independent three-length smoke eligible'
            reconsidered=True
        else:
            new_state['incomplete_smoke'][rid]=dict(prior,source_sha256=candidate['source_sha256'],
                                                    eligible_episodes=candidate['eligible_episodes'],
                                                    eligibility_profile=REPEAT_PROFILE if repeat_short else 'historical-distinct-fallback')
        after['campaign.json']=serialized(new_state)
        for side,values in (('before',before),('after',after)):
            for name,content in values.items():
                if content is not None:retain(audit/side/name,content)
        receipt=dict(record,status='prepared',before_sha256=hashes(before),after_sha256=hashes(after),raw_sha256=candidate['raw_sha256'])
        retain(audit/'reanalysis.json',serialized(receipt))
        finalized=finalize(root,audit)
        report.append(dict(id=rid,status='reanalysed',previous_eligible=old_count,new_eligible=count,
                           reconsidered_smoke=use_smoke,audit=finalized['audit_dir']))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--profile',choices=supported_profiles(),required=True)
    p.add_argument('--repeat-short-windows',action='store_true',help='audit additional exact short clips; existing-proof requires byte-identical labels and proof')
    p.add_argument('--id',action='append',help='repeat for specific incomplete smoke IDs; default all')
    args=p.parse_args();os.umask(0o077)
    with (args.run_root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report=reanalyze(args.manifest,args.run_root,args.profile,args.id,repeat_short=args.repeat_short_windows)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
