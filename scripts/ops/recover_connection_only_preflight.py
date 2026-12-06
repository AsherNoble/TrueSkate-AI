#!/usr/bin/env python3
"""Archive a proven never-dispatched connection-only failure for one fresh retry.

No phone or board command. Any recorder, scene, gesture, screenshot or other
nonconnection evidence refuses this route and requires ordinary reconciliation.
"""
import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import re

from collect_timed_pico_capture import file_hash,load,save,verify_plan
from extend_recursive_smoke_manifest import retain,serialized,sha

SCHEMA='recursive-connection-only-preflight-recovery-v1'
DISPOSITION='incomplete preflight; preserve evidence and verify fresh selector state before retry'


def connection_only(folder):
    """Positive structural evidence that the collector never entered _run_capture."""
    if not folder.is_dir() or folder.is_symlink():raise ValueError('missing real failed preflight folder')
    result={}
    directories=0
    for path in sorted(folder.iterdir()):
        if re.fullmatch(r'connection-[0-9]+',path.name) and path.is_dir() and not path.is_symlink():
            directories+=1;result[path.name]={'kind':'directory'}
            for log in sorted(path.iterdir()):
                if log.name not in ('tunnel.log','wda.log') or not log.is_file() or log.is_symlink():
                    raise ValueError('nonconnection evidence in failed raw; ordinary reconciliation required')
                result[str(log.relative_to(folder))]=dict(kind='file',bytes=log.stat().st_size,sha256=file_hash(log))
        elif path.name=='events.jsonl' and path.is_file() and not path.is_symlink():
            events=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if any(event.get('event') not in ('connection-started','connection-failed','stopped')
                    or set(event)-{'event','host_s','error'} for event in events):
                raise ValueError('nonconnection event in failed raw; ordinary reconciliation required')
            result[path.name]=dict(kind='file',bytes=path.stat().st_size,sha256=file_hash(path))
        else:raise ValueError('nonconnection evidence in failed raw; ordinary reconciliation required: '+path.name)
    if not directories:raise ValueError('no owned connection-only attempt directory')
    return result


def validate_record(root,record):
    audit=(root/record['audit_dir']).resolve()
    if not audit.is_relative_to(root.resolve()):raise ValueError('preflight retry audit escapes campaign')
    proof=load(audit/'recovery.json')
    if (proof.get('schema')!=SCHEMA or proof['record']!=record or proof['status'] not in ('prepared','committed')
            or file_hash(audit/'campaign-before.json')!=record['ledger_before_sha256']
            or file_hash(audit/'campaign-after.json')!=proof['ledger_after_sha256']
            or connection_only(audit/'raw')!=record['folder_evidence']):
        raise ValueError('archived connection-only preflight recovery differs')
    if record.get('failure_log_sha256') and file_hash(audit/'failure.log')!=record['failure_log_sha256']:
        raise ValueError('archived connection failure log differs')
    return proof


def recover(manifest,root,rid,*,failure_log=None):
    manifest,root=Path(manifest).resolve(),Path(root).resolve()
    ledger=root/'campaign.json';before=ledger.read_bytes();state=json.loads(before)
    if state['manifest_sha256']!=file_hash(manifest):raise ValueError('campaign ledger manifest differs')
    matches=[r for r in load(manifest)['recordings'] if r['id']==rid]
    if len(matches)!=1 or not re.fullmatch(r'[A-Za-z0-9_-]+',rid):raise ValueError('one exact manifest recording ID required')
    source=(manifest.parent/matches[0]['plan']).resolve()
    plan_sha=file_hash(source);verify_plan(load(source))
    carry=state.get('prior_pilot_smoke',{})
    if carry.get('bulk_plan_sha256',{}).get(rid,plan_sha)!=plan_sha:
        raise ValueError('connection-only retry source plan changed')
    folder=root/rid
    previous=[r for r in state.get('preflight_retry_recoveries',[]) if r['id']==rid]
    if not folder.exists() and rid not in state['recordings'] and previous:
        record=previous[-1];proof=validate_record(root,record)
        if proof['status']=='prepared':
            if file_hash(ledger)!=proof['ledger_after_sha256']:raise ValueError('interrupted ledger differs')
            save(root/record['audit_dir']/'recovery.json',dict(proof,status='committed'))
        return record
    if (state['recordings'].get(rid)!=DISPOSITION or rid in state.get('capture_failures',{})
            or rid in state.get('incomplete_smoke',{}) or rid in state.get('post_smoke_reanalyses',{})
            or any(r['id']==rid for r in state.get('pending_exports',[]))):
        raise ValueError('recording is not an unexecuted connection-only preflight disposition')
    audit=root/'preflight-recoveries'/f'{rid}-{sha(before)[:16]}'
    archived=audit/'raw'
    if folder.exists():
        if archived.exists():raise ValueError('both original and archived preflight folders exist')
        material=connection_only(folder)
    elif archived.is_dir():
        material=connection_only(archived)
    else:raise ValueError('failed preflight folder is absent without exact archived recovery')
    log_bytes=Path(failure_log).read_bytes() if failure_log else None
    if log_bytes is not None and b'Network is unreachable' not in log_bytes:
        raise ValueError('supplied failure log does not contain the reported network outage')
    record=dict(schema=SCHEMA,id=rid,manifest_sha256=file_hash(manifest),source_plan_sha256=plan_sha,
                previous_disposition=DISPOSITION,ledger_before_sha256=sha(before),
                audit_dir=str(audit.relative_to(root)),folder_evidence=material,
                failure_log_sha256=sha(log_bytes) if log_bytes is not None else None)
    updated=deepcopy(state);del updated['recordings'][rid]
    updated.setdefault('preflight_retry_recoveries',[]).append(record)
    after=serialized(updated)
    proof=dict(schema=SCHEMA,status='prepared',record=record,ledger_after_sha256=sha(after))
    for name,data in (('campaign-before.json',before),('campaign-after.json',after),('recovery.json',serialized(proof))):
        retain(audit/name,data)
    if log_bytes is not None:retain(audit/'failure.log',log_bytes)
    if folder.exists():folder.rename(archived)
    validate_record(root,record)
    if ledger.read_bytes()!=before:raise ValueError('campaign ledger changed during exclusive preflight recovery')
    save(ledger,updated)
    if ledger.read_bytes()!=after:raise RuntimeError('preflight recovery ledger differs')
    save(audit/'recovery.json',dict(proof,status='committed'))
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--id',required=True);p.add_argument('--failure-log',type=Path)
    a=p.parse_args();os.umask(0o077)
    with (a.run_root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=recover(a.manifest,a.run_root,a.id,failure_log=a.failure_log)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
