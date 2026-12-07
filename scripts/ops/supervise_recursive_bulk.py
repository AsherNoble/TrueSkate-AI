#!/usr/bin/env python3
"""Durable finite post-pilot supervisor; physical actions are explicit callbacks.

Supply a private JSON plan on the rig. Diagnostic and bulk callback argv lists
receive literal placeholders (see usage). They own device/firmware access and
must obey their bounded minutes. The supervisor never kills a recorder or
flashes firmware, and never replays a previously attempted recording ID.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import uuid

from build_recursive_pico_campaign import build, targets
from collect_timed_pico_capture import file_hash, load, save
from trueskate_ai.collection.skateboards import PARKS, quotas, pilot_quotas

SCHEMA='recursive-bulk-supervisor-v1'


class CampaignQuotaReconciliation(ValueError):
    """A running campaign is rebuilding quota progress from immutable receipts."""


def restore_verified(receipt,clock):
    row=load(receipt)
    probe=load(clock)
    summary=probe.get('summary',probe)
    if (row.get('restored') is not True or summary.get('status')!='passed'
            or ('received' in summary and summary['received']!=8)
            or ('armed' in summary and summary['armed'] is not False)):
        raise ValueError('original firmware restoration and disarmed clock probe not verified')
    return dict(receipt_sha256=file_hash(receipt),clock_sha256=file_hash(clock))


def campaign_progress(manifest,root,expected):
    source=load(manifest)
    if (source['schema']!='pico-timed-capture-campaign-v1' or quotas(source['quotas'])!=expected):
        raise ValueError('campaign manifest does not contain exact authorized quotas')
    rows={row['id']:row for row in source['recordings']}
    if len(rows)!=len(source['recordings']) or any((r['park'],r['skateboard']) not in expected for r in rows.values()):
        raise ValueError('duplicate or unexpected campaign condition')
    actual=dict.fromkeys(expected,0)
    ledger=root/'campaign.json'
    if not ledger.exists():
        return dict(clips=0,complete=False,recordings=0,smoke=False,stop=None)
    state=load(ledger)
    if state['manifest_sha256']!=file_hash(manifest) or not set(state['recordings'])<=set(rows):
        raise ValueError('campaign ledger does not bind the expected finite manifest')
    from prior_pilot_smoke import is_bulk,validate_binding
    bulk=is_bulk(expected)
    smoke=False
    if bulk:
        if state.get('prior_pilot_smoke'):
            validate_binding(manifest,state['prior_pilot_smoke'])
            smoke=True
        elif state['recordings']:
            raise ValueError('bulk campaign lacks its verified carried pilot smoke binding')
    if not bulk and state.get('round_epoch'):
        from recursive_round import validate_binding as validate_round
        validate_round(manifest,root,state)
        smoke=True
    if not bulk and state.get('composite_smoke'):
        from qualify_composite_pilot_smoke import validate_composite
        validate_composite(manifest,root,state['composite_smoke'],state=state)
        smoke=True
    for rid,status in state['recordings'].items():
        if status!='admitted': continue
        folder=root/rid; row=rows[rid]
        receipt=load(folder/'admission.json')
        if (receipt.get('schema')!='pico-timed-capture-admission-v1' or receipt['status']!='admitted'
                or receipt['id']!=rid or load(folder/'capture.json')['status']!='captured'):
            raise ValueError('campaign admission receipt does not reproduce: '+rid)
        for name,key in (('clock-evidence.json','clock_evidence_sha256'),('labels.json','labels_sha256'),('receipts.json','receipts_sha256')):
            if receipt[key]!=file_hash(folder/name):
                raise ValueError('campaign admission evidence changed: '+rid+'/'+name)
        clock=load(folder/'clock-evidence.json')
        if clock['status']!='passed' or clock['video_sha256']!=receipt['video_sha256']:
            raise ValueError('campaign admission has no positive independent clock: '+rid)
        episodes=receipt['episodes']
        from run_timed_pico_campaign import recording_clip_cap,overlap_policy
        from trueskate_ai.idm.timed_dataset import episode_selection,validate_episode_spans
        cap=recording_clip_cap(state,row) if state.get('continuous_clips_per_recording') is not None or state.get('continuous_overlap_selection') else 4
        policy=overlap_policy(state,row)
        selection=episode_selection(receipt)
        if (not 1<=len(episodes)<=cap or (selection is not None)!=(policy is not None)
                or selection and selection['stride_frames'] not in policy['strides']):
            raise ValueError('campaign admission has invalid native episode selection policy: '+rid)
        validate_episode_spans(receipt,max(a+n for a,n in episodes))
        if not bulk:smoke|=len(episodes)==3 and {n for _,n in episodes}=={120,300,600}
        actual[row['park'],row['skateboard']]+=len(episodes)
    progress_rows=state.get('quota_progress',[])
    progress={(r['park'],r['skateboard']):r['clips'] for r in progress_rows}
    if (len(progress)!=len(progress_rows) or any(type(n) is not int or n<0 for n in progress.values())
            or any(actual[k]>expected[k] for k in actual)):
        raise ValueError('campaign quota ledger disagrees with actual admitted receipts')
    if (progress and progress!=actual) or (not progress and any(actual.values())):
        # On resume the finite runner rebuilds its progress in manifest order;
        # older admitted statuses remain durable while the partial count is
        # rewritten. A concurrent observer must not interpret that temporary
        # mismatch as a terminal failure before the firmware owner returns.
        raise CampaignQuotaReconciliation('campaign quota ledger disagrees with actual admitted receipts')
    epoch_failures=set()
    if state.get('physical_epoch') or source.get('physical_epoch'):
        from physical_profile_epoch import validate_epoch
        epoch=validate_epoch(manifest,root,state)
        epoch_failures=set(epoch['descriptor']['prior_failure_sha256'])
    if state.get('software_predispatch_failures'):
        from reclassify_idle_navigation_predispatch import validated_software_faults
        epoch_failures.update(validated_software_faults(root,state))
    # Campaign may return zero after a deliberate hardware or smoke cap.
    # An outer wrapper must not start it repeatedly and bypass that decision.
    consecutive=0
    for rid in rows:
        if rid in state.get('capture_failures',{}) and rid not in epoch_failures: consecutive+=1
        elif (root/rid/'capture.json').is_file(): consecutive=0
    stop=None
    if state.get('retry_clean_faults') and consecutive>=state['retry_clean_faults']:
        stop='consecutive hardware fault cap'
    if not smoke and state.get('smoke_attempts_cap') and len(state.get('incomplete_smoke',{}))>=state['smoke_attempts_cap']:
        stop='initial smoke attempt cap'
    complete=actual==expected and smoke
    return dict(clips=sum(actual.values()),complete=complete,recordings=len(state['recordings']),smoke=smoke,stop=stop)


def exact_cleanup(folder):
    """A returned diagnostic can be retried only if no recorder started, or its own export is proven."""
    if not (folder/'start-intent.json').exists():
        if (folder/'recording.json').exists() or (folder/'native.mp4').exists():
            raise ValueError('diagnostic recorder evidence exists without a saved start intent')
        return dict(kind='no-start-intent')
    uid=uuid.UUID(load(folder/'recording.json')['uuid'])
    start=load(folder/'start-intent.json')
    intent=load(folder/'cleanup-intent.json')
    export=load(folder/'export.json')
    movie=folder/'native.mp4'
    if (uuid.UUID(export['uuid'])!=uid or uuid.UUID(intent['uuid'])!=uid or intent['sha256']!=export['sha256']
            or start.get('attachment_directory') not in ('Attachments','tmp/Attachments')
            or intent['directory']!=start['attachment_directory']
            or export['bytes']!=movie.stat().st_size or export['sha256']!=file_hash(movie)
            or load(folder/'attachments-before.json')['remaining_uuids'] or load(folder/'cleanup.json')['remaining_uuids']
            or not (folder/'native-clock.json').is_file() or not (folder/'native_pts.json').is_file()):
        raise ValueError('diagnostic owned recorder cleanup not verified')
    events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
    if not any(row['event']=='verified-export' and uuid.UUID(row['uuid'])==uid for row in events):
        raise ValueError('missing exact strict diagnostic native export event')
    return dict(kind='exact-owned-export-clean',recording_uuid=str(uid),export_sha256=file_hash(folder/'export.json'),
                cleanup_sha256=file_hash(folder/'cleanup.json'),intent_sha256=file_hash(folder/'cleanup-intent.json'))


def qualification(attempt_root,park,reference):
    folder=attempt_root/f'park-{PARKS.index(park):02d}'
    status=load(attempt_root/'diagnostic-status.json')
    row=load(attempt_root/'park-inputs.json')
    if (status.get('complete') is not True or status.get('passed')!=[park] or status.get('errors') or set(row)!={park}
            or Path(row[park]['park_reference']).resolve()!=reference or
            Path(row[park]['display_cadence_qualification']).resolve()!=folder.resolve()):
        raise ValueError('diagnostic callback did not independently complete the requested park')
    checked=load(folder/'qualification.json')
    clean=exact_cleanup(folder)
    if (clean['kind']!='exact-owned-export-clean' or checked['park']!=park
            or checked['reference_sha256']!=file_hash(reference) or uuid.UUID(checked['recording_uuid'])!=uuid.UUID(clean['recording_uuid'])
            or checked['display_sha256']!=file_hash(folder/'switch-instruments'/'display.ktrace')
            or checked['hitches']<2 or checked['matched_frames']<4):
        raise ValueError('diagnostic qualification identity, reference or display trace differs')
    return row[park],dict(qualification_sha256=file_hash(folder/'qualification.json'),cleanup=clean)


def prequalified_input(path,park,row,reference,cache,qualify):
    """Independent replay of an already captured, exactly cleaned diagnostic."""
    if set(row)!={'park_reference','display_cadence_qualification'}:
        raise ValueError('prequalified park input must identify a single reference and raw diagnostic')
    resolved={k:str((path.parent/v).resolve()) for k,v in row.items()}
    if Path(resolved['park_reference'])!=reference:
        raise ValueError('prequalified park reference differs from the configured independent reference')
    raw=Path(resolved['display_cadence_qualification'])
    clean=exact_cleanup(raw)
    if clean['kind']!='exact-owned-export-clean':
        raise ValueError('prequalified moving diagnostic has no completed exact native export')
    proof=qualify(raw,park=park,reference=reference,cache_dir=cache)
    if (proof['park']!=park or proof['reference_sha256']!=file_hash(reference)
            or uuid.UUID(proof['recording_uuid'])!=uuid.UUID(clean['recording_uuid'])
            or proof['display_sha256']!=file_hash(raw/'switch-instruments'/'display.ktrace')
            or proof['hitches']<2 or proof['matched_frames']<4):
        raise ValueError('prequalified moving diagnostic does not bind the requested park, recording and trace')
    if (raw/'qualification.json').exists() and load(raw/'qualification.json')!=proof:
        raise ValueError('stored positive diagnostic qualification differs from independent recheck')
    return resolved,dict(qualification=proof,cleanup=clean,source=resolved)


def render(template,values,required):
    if (not isinstance(template,list) or not template or any(not isinstance(x,str) or not x for x in template)
            or any(not any('{'+k+'}' in x for x in template) for k in required)):
        raise ValueError('callback argv must explicitly use '+', '.join(required))
    command=[]
    for item in template:
        for key,value in values.items(): item=item.replace('{'+key+'}',str(value))
        command.append(item)
    return command


def callback(command,log):
    with log.open('xb') as f:
        # Never terminate this process on timeout: it owns recorder cleanup
        # and original firmware restoration. It receives a deadline-bounded
        # acquisition interval and must finish its own finally/rollback.
        return subprocess.run(command,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode


class Supervisor:
    def __init__(self,config,path):
        self.config=config
        self.base=Path(path).resolve().parent
        if config.get('schema')!=SCHEMA:
            raise ValueError('invalid recursive supervisor schema')
        self.root=self.path('root')
        self.bulk=self.path('bulk_root')
        self.pause=self.path('pause_file') if 'pause_file' in config else self.bulk/'PAUSE'
        if self.pause!=self.bulk/'PAUSE':
            raise ValueError('campaign pause must be the same bulk_root/PAUSE observed by the collector')
        self.deadline=float(config['deadline_epoch_s'])
        self.reserve=float(config.get('restore_reserve_seconds',300))
        self.chunk=min(480,int(config.get('campaign_chunk_minutes',480)))
        self.retry=int(config.get('diagnostic_retries',2))
        self.max_invocations=int(config.get('max_campaign_invocations',8))
        if (not math.isfinite(self.deadline) or not 120<=self.reserve<=1800 or not 5<=self.chunk<=480
                or not 0<=self.retry<=2 or not 1<=self.max_invocations<=20):
            raise ValueError('invalid supervisor bounded deadline, chunk or retry budget')
        self.root.mkdir(parents=True,exist_ok=True)
        (self.root/'logs').mkdir(exist_ok=True)
        self.state_path=self.root/'supervisor.json'
        identity=hashlib.sha256(json.dumps({k:v for k,v in config.items() if k!='deadline_epoch_s'},sort_keys=True).encode()).hexdigest()
        self.state=load(self.state_path) if self.state_path.exists() else dict(schema=SCHEMA,config_sha256=identity,
                       diagnostics={},invocations=[],status='waiting-pilot')
        if self.state['config_sha256']!=identity:
            raise ValueError('supervisor configuration changed; use a new root for a distinct task')
        self.state['deadline_epoch_s']=self.deadline
        self.store()

    def path(self,key):
        return (self.base/self.config[key]).resolve()

    def store(self,**update):
        self.state.update(update)
        save(self.state_path,self.state)

    def minutes(self,minimum):
        if self.pause.exists(): return 0
        n=min(self.chunk,int((self.deadline-time.time()-self.reserve)//60))
        return n if n>=minimum else 0

    def stop(self,reason,*,blocked=False):
        self.store(status='blocked' if blocked else 'stopped',reason=reason)
        return self.state

    def wait_pilot(self):
        manifest,root=self.path('pilot_manifest'),self.path('pilot_root')
        receipt,clock=self.path('pilot_restore_receipt'),self.path('pilot_restore_clock')
        while True:
            if receipt.exists():
                restore=restore_verified(receipt,clock)
                # Read after the terminal restoration receipt, never reuse a
                # possibly partial progress snapshot made during collection.
                progress=campaign_progress(manifest,root,quotas(pilot_quotas()))
                if not progress['complete'] or progress['clips']!=50:
                    raise ValueError('pilot wrapper restored but did not admit the exact 50 clip quota')
                self.store(pilot=progress,pilot_restore=restore,status='qualifying-parks',reason=None)
                return True
            try:
                progress=campaign_progress(manifest,root,quotas(pilot_quotas()))
            except CampaignQuotaReconciliation as exc:
                if receipt.exists():
                    # The owner's terminal receipt appeared while reading;
                    # loop into a fresh strict post-restoration check.
                    continue
                self.store(status='reconciling-pilot',reason=str(exc))
            else:
                self.store(status='waiting-pilot',pilot=progress,reason=None)
                if receipt.exists():continue
                if progress['stop']:
                    raise ValueError('pilot stopped at '+progress['stop'])
            if not self.minutes(5):
                return False
            time.sleep(min(15,max(1,self.deadline-time.time()-self.reserve)))

    def park_inputs(self):
        from xr2_timed_paths.frame_witness.cadence import qualify_diagnostic
        inbound=self.path('inbound_inputs')
        original=load(inbound)[PARKS[0]]
        entry={k:str((inbound.parent/original[k]).resolve()) for k in ('park_reference','display_cadence_qualification')}
        reference,raw=map(Path,(entry['park_reference'],entry['display_cadence_qualification']))
        cache=self.path('qualification_cache') if 'qualification_cache' in self.config else None
        qualified=qualify_diagnostic(raw,park=PARKS[0],reference=reference,cache_dir=cache)
        self.store(inbound_qualification=qualified)
        result={PARKS[0]:entry}
        refs_path=self.path('references')
        refs=load(refs_path)
        prior_inputs_path=self.path('prequalified_park_inputs') if 'prequalified_park_inputs' in self.config else None
        prior_inputs=load(prior_inputs_path) if prior_inputs_path else {}
        if not isinstance(prior_inputs,dict) or not set(prior_inputs)<=set(PARKS[1:]):
            raise ValueError('prequalified inputs must be a subset of the four remaining parks')
        paths=[(prior_inputs_path.parent/row['display_cadence_qualification']).resolve() for row in prior_inputs.values()]
        if len(set(paths))!=len(paths) or raw in paths:
            raise ValueError('one raw moving diagnostic cannot qualify two park inputs')
        prequalified=self.state.setdefault('prequalified_parks',{})
        if not set(prequalified)<=set(prior_inputs):
            raise ValueError('previously verified prequalified park input disappeared')
        seen={str(uuid.UUID(qualified['recording_uuid']))} if 'recording_uuid' in qualified else set()
        for park in PARKS[1:]:
            row=refs[park]; ref=(refs_path.parent/(row['park_reference'] if isinstance(row,dict) else row)).resolve()
            if not ref.is_file(): raise ValueError('missing independently identified park reference: '+park)
            attempts=self.state['diagnostics'].setdefault(park,[])
            found=False
            for history in attempts:
                attempt=Path(history['root'])
                if history['status']=='passed':
                    resolved,proof=qualification(attempt,park,ref)
                    if proof!=history['proof']: raise ValueError('previous park qualification changed')
                    result[park]=resolved;found=True;break
                if history['status']=='running':
                    # An interrupted supervisor can recover only a positive,
                    # terminal distinct-park diagnostic (no blind retry).
                    try:
                        resolved,proof=qualification(attempt,park,ref)
                    except (OSError,ValueError,KeyError) as exc:
                        raise RuntimeError('diagnostic callback interruption or unverified cleanup; reconcile before resuming') from exc
                    history.update(status='passed',proof=proof,recovered_terminal_receipt=True)
                    self.store(); result[park]=resolved; found=True; break
                if history['status']!='failed-clean':
                    raise RuntimeError('diagnostic callback interruption or unverified cleanup; reconcile before resuming')
                raw_attempt=attempt/f'park-{PARKS.index(park):02d}'
                if exact_cleanup(raw_attempt)!=history['cleanup']:
                    raise ValueError('failed diagnostic cleanup evidence changed')
            if found:
                uid=str(uuid.UUID(proof['cleanup']['recording_uuid']))
                if uid in seen:raise ValueError('moving diagnostic recording UUID reused between parks')
                seen.add(uid)
                if park in prior_inputs:
                    supplied=(prior_inputs_path.parent/prior_inputs[park]['display_cadence_qualification']).resolve()
                    if Path(result[park]['display_cadence_qualification']).resolve()!=supplied:
                        raise ValueError('prequalified input differs from already completed supervisor diagnostic')
                continue
            if park in prior_inputs:
                resolved,proof=prequalified_input(prior_inputs_path,park,prior_inputs[park],ref,cache,qualify_diagnostic)
                uid=str(uuid.UUID(proof['qualification']['recording_uuid']))
                if uid in seen:raise ValueError('prequalified diagnostic recording UUID reused between parks')
                seen.add(uid)
                if park in prequalified and prequalified[park]!=proof:
                    raise ValueError('previously independently verified prequalified diagnostic changed')
                prequalified[park]=proof
                self.store(status='qualifying-parks',active_park=park)
                result[park]=resolved
                continue
            while len(attempts)<=self.retry:
                minutes=min(60,self.minutes(5))
                if not minutes: return None
                serial=len(attempts)+1
                attempt=self.root/f'park-{PARKS.index(park):02d}-attempt-{serial:02d}'
                if attempt.exists(): raise RuntimeError('untracked diagnostic attempt already exists')
                log=self.root/'logs'/f'park-{PARKS.index(park):02d}-attempt-{serial:02d}.log'
                values=dict(park=park,attempt_root=attempt,minutes=minutes,pause_file=self.pause,reference=ref)
                cmd=render(self.config['diagnostic_command'],values,('park','attempt_root','minutes','pause_file'))
                saved=dict(root=str(attempt),status='running',started_epoch_s=time.time())
                attempts.append(saved); self.store(status='qualifying-parks',active_park=park)
                code=callback(cmd,log)
                saved['returncode']=code
                if code==0:
                    resolved,proof=qualification(attempt,park,ref)
                    uid=str(uuid.UUID(proof['cleanup']['recording_uuid']))
                    if uid in seen:raise ValueError('moving diagnostic recording UUID reused between parks')
                    seen.add(uid)
                    saved.update(status='passed',proof=proof);self.store()
                    result[park]=resolved;found=True;break
                raw_attempt=attempt/f'park-{PARKS.index(park):02d}'
                # Return of the actual callback proves it is no longer running.
                # A missing UUID with a saved start intent is never auto-retried.
                saved.update(status='failed-clean',cleanup=exact_cleanup(raw_attempt));self.store()
            if not found: raise RuntimeError('bounded diagnostic attempts exhausted for '+park)
        return result

    def bulk_manifest(self,inputs):
        path=self.root/'bulk-manifest.json'
        index=load(self.path('schedule_index'))
        plans=self.path('plans_dir') if 'plans_dir' in self.config else None
        expected=build(index,inputs,'bulk',plans)
        pilot_ids={r['id'] for r in load(self.path('pilot_manifest'))['recordings']}
        if sum(quotas(expected['quotas']).values())!=550 or pilot_ids&{r['id'] for r in expected['recordings']}:
            raise ValueError('bulk manifest is not disjoint exact 550-clip remainder')
        if 'bulk_manifest_override' in self.config:
            from physical_profile_epoch import validate_epoch
            path=self.path('bulk_manifest_override')
            source=load(path);state=load(self.bulk/'campaign.json')
            validate_epoch(path,self.bulk,state)
            if quotas(source['quotas'])!=quotas(expected['quotas']) or pilot_ids&{r['id'] for r in source['recordings']}:
                raise ValueError('physical epoch bulk manifest changes exact quotas or pilot recording identity')
            for row in source['recordings']:
                if any(Path(row[k]).resolve()!=Path(v).resolve() for k,v in inputs[row['park']].items()):
                    raise ValueError('physical epoch bulk manifest differs from verified park qualification')
        elif path.exists():
            if load(path)!=expected: raise ValueError('saved bulk manifest differs from qualified park inputs')
        else: save(path,expected)
        save(self.root/'park-inputs.json',inputs)
        return path

    def collect(self,manifest):
        expected=quotas(targets('bulk'))
        self.bulk.mkdir(parents=True,exist_ok=True)
        attempts=self.state['invocations']
        for row in attempts:
            if row['status']!='returned':
                # A terminal restoration proves there is no further firmware
                # transaction, but a lost callback exit status cannot authorize
                # more physical runs. An already complete corpus is acceptable.
                if not campaign_progress(manifest,self.bulk,expected)['complete']:
                    raise RuntimeError('interrupted bulk callback; reconcile original firmware before resume')
                receipt,clock=Path(row['restore_receipt']),Path(row['restore_clock'])
                row.update(status='returned',restoration=restore_verified(receipt,clock),recovered_terminal_receipt=True)
                self.store()
            if restore_verified(Path(row['restore_receipt']),Path(row['restore_clock']))!=row['restoration']:
                raise ValueError('previous bulk original firmware restoration receipt changed')
        while True:
            progress=campaign_progress(manifest,self.bulk,expected)
            self.store(status='collecting-bulk',bulk=progress)
            if progress['complete']:
                if progress['clips']!=550: raise ValueError('incorrect completed bulk total')
                if not attempts:
                    raise ValueError('completed bulk corpus has no supervisor-bound original firmware restore receipt')
                self.store(status='complete',clips=600,reason='exact 50 pilot + 550 bulk quotas admitted')
                return self.state
            if progress['stop']: return self.stop(progress['stop'],blocked=True)
            if len(attempts)>=self.max_invocations: return self.stop('bounded bulk callback cap',blocked=True)
            minutes=self.minutes(2)
            if not minutes: return self.stop('PAUSE or deadline before new bounded campaign')
            serial=len(attempts)+1
            receipt=self.root/f'bulk-{serial:02d}-restore.json';clock=self.root/f'bulk-{serial:02d}-restored-clock.json'
            if receipt.exists() or clock.exists(): raise RuntimeError('untracked restoration receipt already exists')
            cmd=render(self.config['campaign_command'],dict(manifest=manifest,capture_root=self.bulk,minutes=minutes,
                         pause_file=self.pause,restore_receipt=receipt,restore_clock=clock,
                         pilot_manifest=self.path('pilot_manifest'),pilot_root=self.path('pilot_root')),
                       ('manifest','capture_root','minutes','restore_receipt','restore_clock'))
            row=dict(status='running',started_epoch_s=time.time(),restore_receipt=str(receipt),restore_clock=str(clock))
            attempts.append(row);self.store()
            code=callback(cmd,self.root/'logs'/f'bulk-{serial:02d}.log')
            row.update(status='returned',returncode=code,restoration=restore_verified(receipt,clock)); self.store()
            after=campaign_progress(manifest,self.bulk,expected)
            self.store(bulk=after)
            if code: return self.stop(f'bulk callback failed ({code}); original firmware restored',blocked=True)
            if after['complete']: continue
            if after['stop']: return self.stop(after['stop'],blocked=True)
            if (after['clips'],after['recordings'])==(progress['clips'],progress['recordings']):
                return self.stop('bulk callback made no campaign progress',blocked=True)

    def run(self):
        if self.state['status']=='blocked':
            # Older observer builds could terminally block on precisely this
            # live counter mismatch, before authorizing any physical callback.
            # Re-enter only the passive pilot observation; a restored pilot
            # still must pass the new strict receipt and quota check.
            if (self.state.get('reason')=='campaign quota ledger disagrees with actual admitted receipts'
                    and not any(self.state.get('diagnostics',{}).values())
                    and not self.state.get('invocations') and 'pilot_restore' not in self.state):
                self.store(status='reconciling-pilot',previous_observer_block=self.state['reason'])
            else:
                raise RuntimeError('supervisor blocked: '+self.state.get('reason','inspect callback receipts'))
        if not self.wait_pilot(): return self.stop('PAUSE or deadline while awaiting restored pilot')
        inputs=self.park_inputs()
        if inputs is None: return self.stop('PAUSE or deadline between park diagnostics')
        manifest=self.bulk_manifest(inputs)
        return self.collect(manifest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True,help='private config with explicit paths and callback argv templates')
    args=p.parse_args()
    config=load(args.config)
    root=(args.config.resolve().parent/config['root']).resolve()
    os.umask(0o077)
    root.mkdir(parents=True,exist_ok=True)
    with (root/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        supervisor=Supervisor(config,args.config)
        try:
            result=supervisor.run()
        except BaseException as exc:
            supervisor.stop(str(exc),blocked=True)
            raise
        print(json.dumps(dict(status=result['status'],reason=result.get('reason'),bulk=result.get('bulk')),indent=2))
        raise SystemExit(0 if result['status'] in ('complete','stopped') else 2)


if __name__=='__main__':
    main()
