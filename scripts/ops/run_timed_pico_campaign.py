#!/usr/bin/env python3
"""Capture listed timed schedules and register only independently admitted native recordings.

Input JSON is a finite list under "recordings". Each row has id, plan, park,
park_reference, and optional deck/deck_reference. Relative paths are relative
to that JSON. The operator supplies the independent clock evidence and canonical
timed labels as clock-evidence.json and labels.json in each physical run directory.
The first run must pass all three episode lengths before later captures. Runs
with existing evidence are never actuated again on resume.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from collect_timed_pico_capture import cadence_options, capture_plan, file_hash, load, save, verify_plan
from xr2_timed_paths.replaykit.receive import operator_wait_seconds
from trueskate_ai.collection.skateboards import validate_slot, condition, PARKS, quotas, verify_selection

HERE = Path(__file__).resolve().parent
# A failed take's predecessor is finalized by the deferred worker 0.5-2 min
# after the failure; in-batch recovery waits (read-only) at most this long.
PREDECESSOR_WAIT_S = 300


def read_campaign(manifest):
    manifest = Path(manifest).resolve()
    source = load(manifest)
    from campaign_plan_preflight_cache import open_cache
    plan_cache=open_cache()
    rows = source['recordings']
    if source.get('schema') != 'pico-timed-capture-campaign-v1' or not isinstance(rows,list) or not rows:
        raise ValueError('expected finite timed recording campaign')
    ids = set()
    seed_families = {}
    proposals = set()
    out = []
    for item in rows:
        rid = item['id']
        if (not isinstance(rid,str) or len(rid)>80 or not rid
                or not all(c.isascii() and (c.isalnum() or c in '-_') for c in rid) or rid in ids):
            raise ValueError('invalid or duplicate recording ID')
        ids.add(rid)
        row = dict(item)
        if not row.get('park') or bool(row.get('deck')) != bool(row.get('deck_reference')):
            raise ValueError('missing park or unmatched named deck reference')
        if 'skateboard' in row:
            validate_slot(row['skateboard'])
            if row['park'] not in PARKS or row.get('deck') or not row.get('park_reference'):
                raise ValueError('new capture requires a supported park and integer skateboard')
        for key in ('plan','park_reference','deck_reference','display_cadence_qualification'):
            if row.get(key):
                row[key]=str((manifest.parent/row[key]).resolve())
        if plan_cache is None:
            plan=load(Path(row['plan']));verify_plan(plan)
        else:
            raw=Path(row['plan']).read_bytes();plan=json.loads(raw)
            plan_cache.verify(raw,plan,verify_plan)
        schedule_id = (plan['split'],plan['seed'])
        if schedule_id in proposals:
            raise ValueError('duplicate plan seed in the same split')
        proposals.add(schedule_id)
        for s in plan['sequences']:
            if s['origin'] == 'human-derived' and seed_families.setdefault(s['seed_family'],plan['split']) != plan['split']:
                raise ValueError('human source family leaks across capture splits')
        out.append(row)
    if any('skateboard' in row for row in out):
        if not all('skateboard' in row for row in out):
            raise ValueError('new and legacy capture rows must use separate campaigns')
        targets = quotas(source['quotas'])
        keys = [(row['park'], row['skateboard']) for row in out]
        if list(dict.fromkeys(keys)) != list(targets) or keys != sorted(keys, key=list(targets).index):
            raise ValueError('campaign must provide plans in each complete quota block')
    if plan_cache is not None:plan_cache.flush()
    return out


class InsufficientSmokeCoverage(ValueError):
    """Independent evidence is good but the first three episode lengths do not fit."""


def repeat_short_options(limit):
    """Prefer the original 4-clip mix, then any 600, then most valid mixed short clips."""
    options=[]
    if limit==4:options.append({600:1,300:1,120:2})
    for long in (1,0):
        for count in range(limit,max(1,long)-1,-1):
            other=count-long
            if other<0:continue
            pairs=[(middle,other-middle) for middle in range(other+1)]
            pairs.sort(key=lambda pair:(-(pair[0]>0 and pair[1]>0),-pair[0]))
            for middle,short in pairs:
                quota={n:k for n,k in ((600,long),(300,middle),(120,short)) if k}
                if quota and quota not in options:options.append(quota)
    return options


CONTINUOUS_PROFILE='compact-42s-continuous-stock-v1'
CONTINUOUS_CLIP_CAPS=tuple(range(8,13))
OVERLAP_CLIP_CAPS=tuple(range(13,21))


def continuous_profile(plan):
    """The plan's continuous stock profile (42 s, or a long 2-/3-minute profile), else None."""
    from trueskate_ai.collection.pico_training_schedule import CONTINUOUS_PROFILES
    profile=plan.get('timing_profile')
    return profile if profile in CONTINUOUS_PROFILES else None


def scaled_cap(base,profile):
    """Campaign caps are stated per 42 s recording; long profiles scale them by duration."""
    from trueskate_ai.collection.pico_training_schedule import LONG_CONTINUOUS_PROFILES,COMPACT_DURATION_MS
    if profile not in LONG_CONTINUOUS_PROFILES:return base
    return base*LONG_CONTINUOUS_PROFILES[profile][0]//COMPACT_DURATION_MS


def dense_caps(profile):
    return {scaled_cap(c,profile) for c in CONTINUOUS_CLIP_CAPS}


def overlap_caps(profile):
    return {scaled_cap(c,profile) for c in OVERLAP_CLIP_CAPS}


def all_dense_caps():
    from trueskate_ai.collection.pico_training_schedule import CONTINUOUS_PROFILES
    return set().union(*(dense_caps(p) for p in CONTINUOUS_PROFILES))


def entry_dense_cap(cap,entry):
    """A dense continuous cap of this entry's own plan profile.

    Each profile's dense and overlap caps are disjoint, but across profiles
    they overlap (95 s dense 18-28 against 42 s overlap 13-20), so the test
    never uses the union. A 42 s plan keeps main's CONTINUOUS_CLIP_CAPS test."""
    return cap in all_dense_caps() and cap in dense_caps(continuous_profile(load(Path(entry['plan']))))


def dense_episode_options(limit, native_frames):
    """Maximize genuine disjoint count, then prefer mixed native lengths.

    The oracle still checks every candidate window; this orders quota
    multisets only and never changes episode labels or time bounds.
    """
    for count in range(limit,0,-1):
        possibilities=[]
        # At most one long lesson per movie is sufficient for diversity,
        # and prevents a few recordings from using up all long clips.
        for long in (0,1):
            for medium in range(count-long+1):
                short=count-long-medium
                if short<0:continue
                quota={n:k for n,k in ((600,long),(300,medium),(120,short)) if k}
                if sum(n*k for n,k in quota.items())<=native_frames:
                    possibilities.append(quota)
        possibilities.sort(key=lambda q:(-len(q),-int(600 in q),-sum(n*k for n,k in q.items())))
        yield from possibilities


_TAKE_MARGIN={}


def take_margin_s(entry):
    """No take starts with less than its recording length + 5 s left (65 s for one-minute plans)."""
    plan=entry.get('plan')
    if plan is None:return 65
    if plan not in _TAKE_MARGIN:
        from trueskate_ai.collection.pico_training_schedule import recording_seconds
        try:
            profile=load(Path(plan)).get('timing_profile')
        except (OSError,ValueError):
            profile=None  # unreadable plans fail later at capture_plan/verify_plan
        _TAKE_MARGIN[plan]=5+recording_seconds(profile)
    return _TAKE_MARGIN[plan]


def overlap_policy(state,entry):
    config=state.get('continuous_overlap_selection')
    if config is None:return None
    if (config.get('strides') not in ([60,30,15],[60],[30],[15]) or type(config.get('cap')) is not int
            or not 13<=config['cap']<=20 or not isinstance(config.get('historical_ids'),list)):
        raise ValueError('invalid explicit prospective overlap policy')
    if entry['id'] in config['historical_ids']:return None
    return config if continuous_profile(load(Path(entry['plan']))) else None


def recording_clip_cap(state,entry):
    base=state.get('clips_per_recording',3)
    policy=overlap_policy(state,entry)
    if policy:return scaled_cap(policy['cap'],continuous_profile(load(Path(entry['plan']))))
    continuous=state.get('continuous_clips_per_recording')
    if continuous is None:return base
    if continuous not in CONTINUOUS_CLIP_CAPS:raise ValueError('invalid explicit continuous clip cap')
    profile=continuous_profile(load(Path(entry['plan'])))
    return scaled_cap(continuous,profile) if profile else base


def choose_episodes(pts,labels,*,smoke,remaining=None,clips_per_recording=3,repeat_short_windows=False):
    from itertools import combinations
    from trueskate_ai.idm.timed_dataset import select_episodes
    if clips_per_recording not in (3,4,*all_dense_caps()):
        raise ValueError('expected explicit historical or continuous clip cap')
    if smoke:
        try:
            return select_episodes(pts,labels,{600:1,300:1,120:1})
        except ValueError as exc:
            if 'cannot supply all requested' in str(exc) or 'too few native frames' in str(exc):
                raise InsufficientSmokeCoverage(str(exc)) from exc
            raise
    limit=min(clips_per_recording,remaining if remaining is not None else clips_per_recording)
    if clips_per_recording in all_dense_caps():
        if not repeat_short_windows:raise ValueError('continuous clip cap requires dense nonoverlapping selection')
        from trueskate_ai.idm.timed_dataset import select_episode_options
        return select_episode_options(pts,labels,dense_episode_options(limit,len(pts)))
    if repeat_short_windows:
        if clips_per_recording!=4:raise ValueError('repeated short windows require explicit four-clip cap')
        from trueskate_ai.idm.timed_dataset import select_episode_options
        return select_episode_options(pts,labels,repeat_short_options(limit))
    options=[]
    if limit==4:
        options.append({600:1,300:1,120:2})
    for size in range(min(3,limit),0,-1):
        options.extend(dict.fromkeys(lengths,1) for lengths in combinations((600,300,120),size))
    for option in options:
        try:
            return select_episodes(pts,labels,option)
        except ValueError as exc:
            if 'cannot supply all requested' not in str(exc) and 'too few native frames' not in str(exc):
                raise
    return []


def register(out, entry, *, smoke, remaining=None, clips_per_recording=3,repeat_short_windows=False,selected_only_pack=False,frame_transform=None,overlap_strides=None):
    """Rebuild/check a one-recording actual bundle from its physical evidence."""
    from trueskate_ai.idm.timed_dataset import load_bundle, pack,choose_overlap_profile,episode_selection
    from trueskate_ai.collection import native_decode_cache
    capture = load(out/'capture.json')
    if capture.get('status') != 'captured':
        raise ValueError('acquisition did not finish successfully')
    cadence=capture.get('frame_witness_source')=='game-display-cadence'
    original=Path(entry['plan'])
    expected_plan=capture_plan(original,cadence=True) if cadence else load(original)
    if cadence and expected_plan.get('timing_parent_sha256')==file_hash(original):
        if file_hash(out/'source-plan.json')!=file_hash(original):
            raise ValueError('cadence compact timing source differs from the campaign')
    if load(out/'plan.json') != expected_plan:
        raise ValueError('saved plan differs from campaign source')
    profile=continuous_profile(expected_plan) if cadence else None
    if overlap_strides is not None and (smoke or clips_per_recording not in overlap_caps(profile)):
        raise ValueError('overlap requires explicit prospective non-smoke cap 13..20 per 42 s of plan')
    if (clips_per_recording in all_dense_caps() or overlap_strides is not None) and not profile:
        raise ValueError('higher clip cap is only for explicit continuous stock source')
    if clips_per_recording in all_dense_caps() and overlap_strides is None and clips_per_recording not in dense_caps(profile):
        raise ValueError('continuous clip cap does not match the plan duration')
    scene = load(out/'scene.json')
    board_key = 'skateboard' if 'skateboard' in entry else 'deck'
    expected_board = condition(entry)[board_key]
    if scene['park']['park'] != entry['park'] or scene[board_key]['id'] != expected_board:
        raise ValueError('park or deck does not match campaign configuration')
    if (scene['park']['screenshot_sha256'] != file_hash(out/'before.png')
            or scene['park']['reference_sha256'] != file_hash(Path(entry['park_reference']))
            or (board_key == 'deck' and entry.get('deck_reference') and
                scene[board_key].get('reference_sha256') != file_hash(Path(entry['deck_reference'])))):
        raise ValueError('scene reference changed since capture')
    if board_key == 'skateboard':
        verify_selection(out,scene,entry['park'],expected_board)
    for stage in ('preflight','postflight'):
        if load(out/f'clock-{stage}.json')['summary']['status']!='passed':
            raise ValueError('missing successful board clock probe')
    proof = load(out/'export.json')
    if not (out/'raw-acquisition.json').is_file() and proof['sha256'] != file_hash(out/'native.mp4'):
        raise ValueError('native export or exact cleanup is unverified')
    from campaign_deferred_cleanup import verify_capture_cleanup
    verify_capture_cleanup(out)
    receipts_hash = file_hash(out/'receipts.json')
    clock_hash = file_hash(out/'clock-evidence.json')
    labels = load(out/'labels.json')
    source = labels['source']
    if (source.get('admission')!='passed' or source.get('kind')!='pico-usb-completion'
            or source.get('video_sha256')!=proof['sha256'] or source.get('receipts_sha256')!=receipts_hash
            or source.get('clock_evidence_sha256')!=clock_hash):
        raise ValueError('label evidence is unverified or belongs to a different capture')
    clock = load(out/'clock-evidence.json')
    if (clock.get('schema') != 'pico-independent-video-clock-v1' or clock.get('status')!='passed'
            or clock.get('receipts_sha256')!=receipts_hash or clock.get('video_sha256')!=proof['sha256']):
        raise ValueError('independent timing report is missing or belongs to a different capture')
    labels_hash = file_hash(out/'labels.json')
    bundle = out/'admitted-bundle'
    selection=None
    if bundle.exists():
        from xr2_timed_paths.export_game_labels import verify_export
        verify_export(out)
        digest, records = load_bundle(bundle/'bundle.json')
        if (len(records)!=1 or records[0][0]['id'] != entry['id'] or
                file_hash(bundle/records[0][0]['labels'])!=labels_hash):
            raise ValueError('stored bundle differs from admitted evidence')
        episodes=records[0][0]['episodes']
        selection=episode_selection(records[0][0])
        if (selection is not None)!=(overlap_strides is not None) or (selection and selection['stride_frames'] not in overlap_strides):
            raise ValueError('stored bundle episode selection profile differs from explicit prospective policy')
    else:
        pts = load(out/'native_pts.json')
        # Every selected clip must pass the unchanged independent admission.
        if overlap_strides is not None:
            episodes,selection=choose_overlap_profile(pts,labels,min(clips_per_recording,remaining if remaining is not None else clips_per_recording),overlap_strides)
        else:
            episodes=choose_episodes(pts,labels,smoke=smoke,remaining=remaining,
                                     clips_per_recording=clips_per_recording,repeat_short_windows=repeat_short_windows)
        if not episodes:
            native_decode_cache.discard(out)
            return dict(status='no admitted episodes',id=entry['id'])
        row=dict(id=entry['id'],group=entry['id'],split=capture['split'],park=entry['park'],
                 **{board_key: expected_board},video='native.mp4',receipts='receipts.json',
                 clock_evidence='clock-evidence.json',labels='labels.json',episodes=episodes)
        if selection:row['episode_selection']=selection
        if entry.get('retain_recut_frames') is True and selected_only_pack:
            from trueskate_ai.idm.timed_recut import recut_episodes
            from trueskate_ai.idm.timed_dataset import episode_union
            recut, _, _ = recut_episodes(pts, labels, episodes, selection)
            row['recut_frame_intervals'] = episode_union(recut, merge_adjacent=True)
        save(out/'sources.json',dict(recordings=[row]))
        pack_options={'selected_only':True} if selected_only_pack else {}
        if frame_transform is not None:pack_options['frame_transform']=frame_transform
        digest = pack(out/'sources.json',bundle,**pack_options)
    if remaining is not None and len(episodes)>remaining:
        raise ValueError('admitted episodes exceed the remaining cell quota')
    if len(episodes)>clips_per_recording:
        raise ValueError('admitted episodes exceed the configured per-recording cap')
    if smoke and (len(episodes)!=3 or {n for _,n in episodes}!={120,300,600}):
        raise InsufficientSmokeCoverage('smoke must admit real native 120-, 300- and 600-frame episodes')
    result=dict(schema='pico-timed-capture-admission-v1',status='admitted',id=entry['id'],
                video_sha256=proof['sha256'],receipts_sha256=receipts_hash,clock_evidence_sha256=clock_hash,
                labels_sha256=labels_hash,bundle_digest=digest,episodes=episodes)
    if selection:result['episode_selection']=selection
    receipt = out/'admission.json'
    if receipt.exists():
        if load(receipt) != result:
            raise ValueError("stored admission differs from the original registered capture or packed bytes")
    else:
        save(receipt,result)
    # Packed and admitted: no later pass reads this recording's recorded decode.
    native_decode_cache.discard(out)
    return result


def matching_receivers(folder,receivers):
    """Choose only physical-cadence-matched receiver evidence for a new proof."""
    from trueskate_ai.control import pico_timed_path as timed
    if not receivers:return []
    step=timed.physical_step(load(folder/'plan.json'),require_version=True)
    matching=[Path(path).resolve() for path in receivers if timed.physical_step(load(Path(path)/'plan.json'))==step]
    if not matching:raise ValueError('no independently calibrated receiver matches capture physical cadence')
    return matching


def export_pending(folder, receivers):
    """Publish independent labels once. A withheld clock report never admits."""
    labels=folder/'labels.json'
    clock=folder/'clock-evidence.json'
    if clock.exists() and load(clock).get('status')=='withheld':
        if labels.exists():
            raise ValueError('withheld clock evidence conflicts with labels')
        return False
    if not labels.is_file() or not clock.is_file():
        if not receivers:
            return None
        from xr2_timed_paths.export_game_labels import publish
        first,*additional=matching_receivers(folder,receivers)
        proof=publish(folder,first,5000,.02,additional)
        if proof['status']!='passed':
            return False
    return True


def smoke_source_binding(folder):
    """A rejected smoke acquisition must have finished and cleaned its exact recorder."""
    if load(folder/'capture.json')['status']!='captured':
        raise ValueError('initial failed smoke was not a completed acquisition')
    export=load(folder/'export.json')
    if (uuid.UUID(export['uuid'])!=uuid.UUID(load(folder/'recording.json')['uuid']) or
            export['bytes']!=(folder/'native.mp4').stat().st_size or
            not (folder/'raw-acquisition.json').is_file() and export['sha256']!=file_hash(folder/'native.mp4')):
        raise ValueError('initial failed smoke has unverified recording export or cleanup')
    from campaign_deferred_cleanup import verify_capture_cleanup
    verify_capture_cleanup(folder)
    for stage in ('preflight','postflight'):
        if load(folder/f'clock-{stage}.json')['summary']['status']!='passed':
            raise ValueError('initial failed smoke lacks successful disarmed clock probes')
    clock=load(folder/'clock-evidence.json')
    if (clock['status'] not in ('passed','withheld') or clock['video_sha256']!=export['sha256'] or
            clock['receipts_sha256']!=file_hash(folder/'receipts.json')):
        raise ValueError('initial failed smoke timing report differs from source')
    files=['capture.json','export.json','cleanup.json','recording.json','clock-evidence.json','receipts.json']
    if (folder/'raw-acquisition.json').exists():files.extend(('raw-acquisition.json','native-finalization.json'))
    if clock['status']=='passed':
        files.append('labels.json')
    elif (folder/'labels.json').exists():
        raise ValueError('withheld initial smoke conflicts with labels')
    return {name:file_hash(folder/name) for name in files}


def row_cadence(args, entry):
    """A finite multi-park manifest can name a separate moving diagnostic per park."""
    from types import SimpleNamespace
    prior=entry.get('display_cadence_qualification')
    if prior:
        options=SimpleNamespace(**vars(args))
        options.display_cadence_qualification=Path(prior)
        return cadence_options(options)
    return cadence_options(args)



def physical_completion(folder,*,allow_deferred=False):
    """Only an independently completed capture or exact durable stopped raw."""
    capture=folder/'capture.json'
    if capture.is_file():
        if load(capture).get('status')!='captured':raise ValueError('incomplete physical capture receipt')
        return 'captured'
    acquisition=folder/'raw-acquisition.json'
    if acquisition.is_file():
        if not allow_deferred:raise ValueError('deferred raw needs its explicit bounded native export route')
        from collect_timed_pico_capture import validate_raw_acquisition
        validate_raw_acquisition(folder)
        return 'deferred'
    return None


FINAL_NON_ADMITTED={'no admitted episodes','withheld independent timing evidence',
                    'incomplete smoke; quality evidence only','post-smoke reanalysis; quality evidence only (quota filled)'}


def reconcile_historical_empty_pending(root,rows,state,manifest):
    """Repair the old worker-pack bug using exact committed migration evidence.

    Only a formerly finalized empty recording, whose raw/clock/source bytes
    still reproduce its retained disposition, may leave the accidental queue.
    A genuine pending capture or actual admission is never removed.
    """
    from campaign_admitted_resume import _migration_attempts
    current={r['id']:r for r in rows}
    kept=[];repairs=[]
    for reserved in state.get('pending_exports',[]):
        rid=reserved['id'];historical=None
        if state['recordings'].get(rid)=='awaiting ordered independent admission':
            for migration in reversed(state.get('manifest_migrations',[])):
                if migration.get('insertion_mode')!='continuous-before-unused-v1':continue
                audit=(root/migration['audit_dir']).resolve()
                if not audit.is_relative_to(root.resolve()):raise ValueError('pending repair audit escapes campaign')
                row,attempts,before=_migration_attempts(str(audit),migration['old_attempts_sha256'],
                    migration['old_manifest_sha256'],migration['new_manifest_sha256'])
                if row!=migration:raise ValueError('pending repair migration binding differs')
                candidate=attempts.get(rid)
                if candidate and candidate.get('status')=='no admitted episodes' and before['recordings'].get(rid)=='no admitted episodes':
                    historical=(migration,candidate);break
        if historical is None:
            kept.append(reserved);continue
        migration,candidate=historical;folder=root/rid;entry=current[rid]
        marker=folder/'worker-registration.json'
        if ((folder/'admission.json').exists() or (folder/'admitted-bundle').exists()
                or marker.exists() and load(marker).get('status')!='defer-to-main'
                or candidate['source_plan_sha256']!=file_hash(Path(entry['plan']))
                or load(folder/'clock-evidence.json')['status']!='passed'
                or smoke_source_binding(folder)!=candidate['source_sha256']):
            raise ValueError('historical empty pending repair evidence differs; retain reservation')
        state['recordings'][rid]='no admitted episodes'
        repairs.append(dict(id=rid,removed_reservation=reserved,restored_disposition='no admitted episodes',
            migration_audit=migration['audit_dir'],source_sha256=candidate['source_sha256'],
            manifest_sha256=file_hash(manifest),worker_marker_sha256=file_hash(marker) if marker.is_file() else None))
    if repairs:
        state['pending_exports']=kept
        state.setdefault('pending_reconciliations',[]).extend(repairs)
    return repairs


def record_clean_failure(state, rid, proof):
    """Charge a proven, permanently withheld capture to the consecutive fault cap."""
    failures = state['capture_failures']
    if (rid in failures or load(proof)['status'] != 'clean-failed-capture'
            or state['recordings'].get(rid) == 'admitted'
            or any(row['id'] == rid for row in state.get('pending_exports', []))):
        raise RuntimeError('missing, repeated or conflicting failed-capture proof')
    failures[rid] = dict(status='permanently withheld', proof_sha256=file_hash(proof))
    state['recordings'][rid] = 'failed capture; recovered clean; permanently withheld'


def run(args):
    cache_dir=getattr(args,'plan_preflight_cache',None)
    if cache_dir is not None:
        from campaign_plan_preflight_cache import ENV
        os.environ[ENV]=str(Path(cache_dir).resolve())
    rows = read_campaign(args.manifest)
    args.out.mkdir(parents=True,exist_ok=True)
    identity = file_hash(args.manifest)
    ledger = args.out/'campaign.json'
    state = load(ledger) if ledger.exists() else dict(manifest_sha256=identity,recordings={})
    if state['manifest_sha256']!=identity:
        raise ValueError('campaign manifest changed')
    save(ledger,state)
    quota_targets = quotas(load(args.manifest).get('quotas', []))
    progress = dict.fromkeys(quota_targets, 0)
    from trueskate_ai.control import pico_timed_path as timed
    from physical_profile_epoch import validate_epoch
    source_manifest=load(args.manifest)
    epoch=state.get('physical_epoch');prior_epoch_failures=set()
    if epoch or source_manifest.get('physical_epoch'):
        epoch=validate_epoch(args.manifest,args.out,state)
        prior_epoch_failures=set(epoch['descriptor']['prior_failure_sha256'])
    elif quota_targets:
        from build_recursive_pico_campaign import targets
        from trueskate_ai.collection.skateboards import pilot_quotas
        # Isolated explicitly bounded qualification is still possible; the
        # authorized 50/550 production campaigns cannot silently retime.
        if quota_targets in (quotas(pilot_quotas()),quotas(targets('bulk'))) and any(
                timed.physical_step(load(Path(row['plan'])),require_version=True)!=timed.STEP_US for row in rows):
            raise ValueError('5ms production collection requires explicit positive physical epoch migration')
    round_epoch=state.get('round_epoch')
    if round_epoch:
        # A later round's own image, receiver and isolated three-length smoke.
        from recursive_round import validate_binding as validate_round
        validate_round(args.manifest,args.out,state)
    if state.get('software_predispatch_failures'):
        from reclassify_idle_navigation_predispatch import validated_software_faults
        prior_epoch_failures.update(validated_software_faults(args.out,state))
    count=0
    consecutive_faults=0
    requested_retry_limit=getattr(args,'retry_clean_faults',0)
    retry_limit=state.get('retry_clean_faults',requested_retry_limit)
    if requested_retry_limit and requested_retry_limit!=retry_limit:
        raise ValueError('cannot alter an established consecutive fault cap on resume')
    if retry_limit:
        state['retry_clean_faults']=retry_limit
        save(ledger,state)
    failures=state.setdefault('capture_failures',{}) if retry_limit or 'capture_failures' in state else {}
    from prior_pilot_smoke import is_bulk,make_binding,validate_binding,stock_capture
    requested_prior=getattr(args,'prior_pilot_smoke',None)
    carried=state.get('prior_pilot_smoke')
    if requested_prior or carried or is_bulk(quota_targets):
        if not is_bulk(quota_targets):
            raise ValueError('prior pilot smoke carry-forward is only for the exact 550-clip bulk manifest')
        if carried:
            if requested_prior and [str(Path(p).resolve()) for p in requested_prior]!=[carried['pilot_manifest'],carried['pilot_root']]:
                raise ValueError('cannot replace the established prior pilot smoke source')
            validate_binding(args.manifest,carried)
        else:
            if not requested_prior:
                raise ValueError('bulk collection requires --prior-pilot-smoke MANIFEST ROOT after completed pilot')
            if state['recordings'] or any((args.out/row['id']).exists() for row in rows):
                raise ValueError('cannot attach a prior smoke to an already attempted bulk campaign')
            if Path(requested_prior[1]).resolve()==args.out.resolve():
                raise ValueError('pilot and bulk capture roots must differ')
            carried=make_binding(args.manifest,*requested_prior)
            state['prior_pilot_smoke']=carried
            save(ledger,state)
        if not args.admission_only and (not getattr(args,'touch_anchors',False) or not getattr(args,'marker_helper',None)
                or getattr(args,'frame_witnesses',False) or getattr(args,'replaykit_config',None)):
            raise ValueError('carried smoke requires the same stock display and touch-anchor capture route')
    composite=state.get('composite_smoke')
    composite_ids=set()
    if composite:
        from qualify_composite_pilot_smoke import validate_composite,CONDITION
        validate_composite(args.manifest,args.out,composite,state=state)
        composite_ids={row['id'] for row in composite['recordings']}
        progress[CONDITION]=composite['clips']
    smoke_passed=bool(carried or composite or round_epoch)
    requested_smoke_cap=getattr(args,'smoke_attempts',0)
    smoke_cap=state.get('smoke_attempts_cap',requested_smoke_cap)
    if requested_smoke_cap and requested_smoke_cap!=smoke_cap:
        raise ValueError('cannot alter established initial smoke attempt cap on resume')
    if smoke_cap:
        state['smoke_attempts_cap']=smoke_cap
        if not quota_targets:
            raise ValueError('bounded smoke replacement requires explicit recursive quotas')
        save(ledger,state)
    smoke_records=state.setdefault('incomplete_smoke',{}) if smoke_cap else {}
    post_reanalyses=state.get('post_smoke_reanalyses',{})
    deferred=[]
    requested_clips=getattr(args,'clips_per_recording',None)
    clips_per_recording=state.get('clips_per_recording',requested_clips or 3)
    if requested_clips is not None and requested_clips!=clips_per_recording:
        raise ValueError('cannot alter an established per-recording cap on resume')
    state['clips_per_recording']=clips_per_recording
    requested_overlap=getattr(args,'continuous_overlap_stride',None)
    requested_overlap_cap=getattr(args,'continuous_overlap_cap',None)
    current_overlap=state.get('continuous_overlap_selection')
    if requested_overlap is not None or requested_overlap_cap is not None:
        if requested_overlap is None or requested_overlap_cap is None or not smoke_passed or not quota_targets:
            raise ValueError('overlap requires explicit prospective stride/cap and established exact smoke')
        strides=[60,30,15] if requested_overlap=='adaptive' else [int(requested_overlap)]
        if current_overlap:
            if current_overlap['strides']!=strides or current_overlap['cap']!=requested_overlap_cap:
                raise ValueError('cannot modify established prospective overlap policy')
        else:
            if state.get('pending_exports'):
                raise ValueError('settle pending captures before activation of new overlap policy')
            historical=[r['id'] for r in rows if r['id'] in state['recordings'] or (args.out/r['id']).exists()]
            state['continuous_overlap_selection']=dict(strides=strides,cap=requested_overlap_cap,historical_ids=historical)
    requested_continuous=getattr(args,'continuous_clips_per_recording',None)
    continuous=state.get('continuous_clips_per_recording',requested_continuous)
    if requested_continuous is not None and requested_continuous!=continuous:
        raise ValueError('cannot alter established prospective continuous clip cap')
    if continuous is not None:
        if continuous not in CONTINUOUS_CLIP_CAPS or not smoke_passed or not quota_targets:
            raise ValueError('continuous clip cap needs already established exact smoke and explicit quotas')
        if not any(continuous_profile(load(Path(r['plan']))) for r in rows):
            raise ValueError('continuous clip cap needs explicit new continuous source plans')
        state['continuous_clips_per_recording']=continuous
    selected_only=bool(state.get('selected_only_pack') or getattr(args,'selected_only_pack',False))
    if selected_only:state['selected_only_pack']=True
    frame_transform=getattr(args,'frame_transform',None) or state.get('frame_transform')
    if frame_transform:state['frame_transform']=frame_transform
    repeat_short=bool(state.get('repeat_short_windows') or getattr(args,'repeat_short_windows',False))
    if repeat_short:
        if clips_per_recording!=4:raise ValueError('repeated short windows require explicit four-clip cap')
        state['repeat_short_windows']=True
    save(ledger,state)
    fast_resume=bool(getattr(args,'fast_admitted_resume',False))
    if fast_resume and (not smoke_passed or not quota_targets):
        raise ValueError('fast admitted resume only after established exact campaign smoke')
    last_capture=None
    receivers=getattr(args,'receiver',None)
    if epoch and receivers and Path(epoch['qualification']['receiver']).resolve() not in {Path(p).resolve() for p in receivers}:
        raise ValueError('new physical epoch must use its independently qualified 5ms receiver')
    if round_epoch and receivers and Path(round_epoch['receiver']).resolve() not in {Path(p).resolve() for p in receivers}:
        raise ValueError('round campaign must use its independently qualified receiver')
    pending_limit=getattr(args,'pending_exports',0)
    if pending_limit and (receivers or not quota_targets):
        raise ValueError('capture-ahead needs explicit quotas and external, not rig-local, export')
    pending=[]
    deferred_native=bool(getattr(args,'defer_native_export',False))
    if deferred_native and (not 2<=pending_limit<=24 or not smoke_passed or not quota_targets):
        raise ValueError('deferred native export requires bounded post-smoke external raw/proof reservations')
    if pending_limit>4 and not deferred_native:
        raise ValueError('large proof backlog requires separate exact deferred native stage')
    worker_pack=bool(getattr(args,'pending_worker_pack',False))
    if worker_pack and (not 2<=pending_limit<=24 or not smoke_passed or not quota_targets):
        raise ValueError('worker pack requires bounded post-smoke external pending route')
    cross_cell=bool(getattr(args,'pending_cross_cell',False))
    defer_exhausted=bool(getattr(args,'defer_exhausted_cells',False))
    if defer_exhausted and (not smoke_passed or not quota_targets or pending_limit and not cross_cell):
        raise ValueError('exhausted-cell continuation requires established exact quotas and cross-cell pending order')
    if cross_cell and (not 2<=pending_limit<=24 or not smoke_passed or not quota_targets):
        raise ValueError('cross-cell capture-ahead requires bounded post-smoke external reservations')
    if pending_limit>4 and not cross_cell:raise ValueError('large proof backlog requires explicit cross-cell reservation route')
    if worker_pack and reconcile_historical_empty_pending(args.out,rows,state,args.manifest):
        save(ledger,state)
    previous_pending=state.get('pending_exports',[])
    row_order={r['id']:i for i,r in enumerate(rows)}
    unseen={}
    if cross_cell:
        if len(previous_pending)>pending_limit or len({r['id'] for r in previous_pending})!=len(previous_pending):
            raise ValueError('saved cross-cell pending reservation limit differs')
        for saved in previous_pending:
            rid=saved['id'];entry=rows[row_order[rid]];key=(entry['park'],entry['skateboard'])
            if ((saved['park'],saved['skateboard'])!=key or type(saved['reserved_clips']) is not int
                    or not 1<=saved['reserved_clips']<=recording_clip_cap(state,entry)
                    or physical_completion(args.out/rid,allow_deferred=deferred_native) is None
                    or state['recordings'].get(rid)!='awaiting ordered independent admission'):
                raise ValueError('saved cross-cell pending reservation is not a completed named raw capture')
            unseen[rid]=saved
    elif len({(r['park'],r['skateboard']) for r in previous_pending})>1:
        raise ValueError('settle existing cross-cell reservations using the same bounded capture-ahead policy')

    def persist_pending():
        # Unvisited later raw remains reserved during an earlier-cell deficit.
        state['pending_exports']=sorted([*pending,*unseen.values()],key=lambda r:row_order[r['id']])

    def reserved_for(key):
        return sum(r['reserved_clips'] for r in pending if (r['park'],r['skateboard'])==key)

    cell_rows={key:[r['id'] for r in rows if (r.get('park'),r.get('skateboard'))==key] for key in quota_targets}
    def exhausted(key):
        reserved_ids={r['id'] for r in [*pending,*unseen.values()]}
        return all(rid in reserved_ids or rid in failures or state['recordings'].get(rid) in FINAL_NON_ADMITTED
                   or state['recordings'].get(rid) in ('admitted','quota filled')
                   for rid in cell_rows[key])
    def permit_prior_deficits(key,*,include_reservations):
        earlier=list(quota_targets)[:list(quota_targets).index(key)]
        gaps=[cell for cell in earlier if progress[cell]+(reserved_for(cell) if include_reservations else 0)<quota_targets[cell]]
        if not gaps:return True
        if not defer_exhausted or any(not exhausted(cell) for cell in gaps):return False
        # This is a live deficit record, not an admission nor a permanently
        # skipped condition. Fresh manifest spares will be visited in their
        # original cell on every subsequent run.
        known={(r['park'],r['skateboard']):r for r in state.get('deferred_cells',[])}
        for cell in gaps:
            known[cell]=dict(park=cell[0],skateboard=cell[1],actual_clips=progress[cell],
                reserved_clips=reserved_for(cell),target_clips=quota_targets[cell],
                exhausted_source_ids=cell_rows[cell])
        updated=[known[k] for k in quota_targets if k in known]
        if updated!=state.get('deferred_cells'):
            state['deferred_cells']=updated;save(ledger,state)
        return True

    if pending_limit or 'pending_exports' in state:
        persist_pending()
        save(ledger,state)
    deadline=time.monotonic()+60*args.minutes
    for index,entry in enumerate(rows):
        rid=entry['id']
        visited_reservation=None
        folder=args.out/rid
        smoke=not smoke_passed
        key = (entry['park'], entry['skateboard']) if 'skateboard' in entry else None
        remaining = quota_targets[key] - progress[key] if key else None
        entry_cap=recording_clip_cap(state,entry)
        post_saved=post_reanalyses.get(rid)
        if post_saved:
            from reanalyze_withheld_pico_capture import validate_post_reanalysis
            if not smoke_passed or not key:raise ValueError('post-smoke reanalysis outside established quota campaign')
            validate_post_reanalysis(args.out,rid,post_saved)
            if remaining==0 and not (folder/'admission.json').exists():
                state['recordings'][rid]='post-smoke reanalysis; quality evidence only (quota filled)'
                save(ledger,state)
                continue
        if rid in composite_ids:
            # Reserve the already registered long-first composite before any
            # older deferred rows can consume this cell's remaining quota.
            last_capture=folder;consecutive_faults=0
            continue
        if pending and key!=(pending[0]['park'],pending[0]['skateboard']) and not cross_cell:
            # Stop at the cell boundary until actual admitted counts are known.
            if folder.exists():
                raise RuntimeError('later quota has a capture while prior quota admission is pending')
            return
        if cross_cell and key:
            existing_known=rid in failures or (folder/'capture.json').is_file() or (folder/'raw-acquisition.json').is_file()
            if not (defer_exhausted and existing_known) and not permit_prior_deficits(key,include_reservations=True):
                # Never actuate a later unstarted source while a prior cell
                # still has untouched eligible rows. But scan past it to
                # already-acquired later raw for independent per-cell admission.
                if defer_exhausted:continue
                return
            # Remove from the in-memory unvisited set for local capacity
            # accounting, but leave the durable reservation visible to the
            # workers until its replacement or terminal disposition commits.
            # A crash during receipt verification must not orphan this row.
            visited_reservation=unseen.pop(rid,None)

        def reserve_pending():
            # The first smoke never reaches this branch. Reserve all possible
            # later clips, not just the three historically distinct lengths.
            row_cap=post_saved['max_eligible_clips'] if post_saved else entry_cap
            reserved=min(row_cap,remaining-(reserved_for(key) if cross_cell else sum(row['reserved_clips'] for row in pending)))
            if reserved<=0:
                raise RuntimeError('existing captures exceed the unadmitted quota reservation')
            result=dict(id=rid,park=key[0],skateboard=key[1],reserved_clips=reserved)
            if state['recordings'].get(rid)=='admitted' or state['recordings'].get(rid) in FINAL_NON_ADMITTED:
                raise RuntimeError('finalized recording cannot become a pending reservation')
            if cross_cell and len(pending)+len(unseen)>=pending_limit:
                raise RuntimeError('completed raw exceeds configured global pending proof backlog')
            pending.append(result)
            persist_pending()
            state['recordings'][rid]='awaiting ordered independent admission'
            save(ledger,state)
            return True
        if rid in failures:
            # A recovered failed row is permanently non-admitted. Do not
            # re-actuate it, even when resuming with a larger attempt budget.
            proof=folder/'retry-recovery'/'proof.json'
            if (folder/'capture.json').exists() or not proof.is_file() or file_hash(proof)!=failures[rid]['proof_sha256']:
                raise RuntimeError(f'{rid} failed-capture recovery proof differs')
            # The exact earlier fault receipts remain durable, but the
            # independently qualified physical epoch starts a new counter.
            if rid not in prior_epoch_failures:consecutive_faults+=1
            last_capture=None
            if retry_limit and consecutive_faults>=retry_limit:
                return
            continue
        if rid in smoke_records:
            saved=smoke_records[rid]
            if smoke_source_binding(folder)!=saved['source_sha256']:
                raise RuntimeError('previous incomplete smoke source differs')
            last_capture=folder
            consecutive_faults=0
            if smoke_passed:
                # An explicit same-raw reanalysis can establish the first
                # three-length smoke earlier than a previously evaluated
                # incomplete row. Those later raw rows remain non-replayed
                # and can now be independently admitted within the quota.
                if not key or not remaining or not saved['eligible_episodes']:
                    state['recordings'][rid]='incomplete smoke; quality evidence only'
                else:
                    options={'clips_per_recording':clips_per_recording} if clips_per_recording!=3 else {}
                    if saved.get('eligibility_profile')=='repeat-short-v1':options['repeat_short_windows']=True
                    if selected_only:options['selected_only_pack']=True
                    if frame_transform:options['frame_transform']=frame_transform
                    promoted=register(folder,entry,smoke=False,remaining=remaining,**options)
                    state['recordings'][rid]=promoted['status']
                    if promoted['status']=='admitted':
                        progress[key]+=len(promoted['episodes'])
                        state['quota_progress']=[dict(park=p,skateboard=b,clips=n) for (p,b),n in progress.items()]
                save(ledger,state)
                continue
            deferred.append((entry,folder,saved))
            if len(deferred)>=smoke_cap:
                return
            continue

        def defer_smoke(reason):
            if not smoke_cap or not smoke or not key:
                return False
            binding=smoke_source_binding(folder)
            candidates=[]
            if load(folder/'clock-evidence.json')['status']=='passed':
                candidates=choose_episodes(load(folder/'native_pts.json'),load(folder/'labels.json'),
                    smoke=False,remaining=remaining,clips_per_recording=clips_per_recording)
            saved=dict(reason=reason,source_sha256=binding,eligible_episodes=candidates)
            smoke_records[rid]=saved
            deferred.append((entry,folder,saved))
            state['recordings'][rid]='independently evaluated; awaiting three-length smoke'
            save(ledger,state)
            return len(deferred)<smoke_cap

        if key and remaining == 0:
            if folder.exists():
                raise RuntimeError('unexpected capture after quota was filled')
            state['recordings'][rid] = 'quota filled'
            save(ledger,state)
            continue
        def admit_capture():
            nonlocal last_capture, smoke_passed, consecutive_faults
            if load(folder/'capture.json').get('status')!='captured':
                raise ValueError('acquisition did not finish successfully')
            if carried or epoch or round_epoch:stock_capture(folder,timed.physical_step(load(Path(entry['plan'])),require_version=True))
            last_capture=folder
            consecutive_faults=0
            disposition=state['recordings'].get(rid)
            ordered_pending=any((r['park'],r['skateboard'])==key for r in pending) if defer_exhausted else bool(pending)
            if pending_limit and ordered_pending:
                # A historical terminal non-admission is not a new raw
                # reservation. Never overwrite an actual prior admission.
                if disposition in FINAL_NON_ADMITTED:return True
                if disposition=='admitted':
                    raise RuntimeError('existing actual admission precedes an unresolved ordered reservation')
                return reserve_pending()
            ready=export_pending(folder,receivers)
            if (worker_pack and ready is True and disposition!='admitted' and disposition not in FINAL_NON_ADMITTED
                    and not (folder/'worker-registration.json').is_file()):
                return reserve_pending()
            if ready is not True:
                if pending_limit and ready is None and not smoke:
                    return reserve_pending()
                state['recordings'][rid]=('withheld independent timing evidence' if ready is False
                                         else 'awaiting independent timing evidence and execution labels')
                if visited_reservation is not None:persist_pending()
                save(ledger,state)
                # The first recording must pass the existing smoke. An explicit
                # automatic-export campaign may continue past later withheld
                # recordings, but they contribute no clips and no labels.
                if ready is False and smoke and smoke_cap:
                    return defer_smoke('independent timing withheld')
                return bool(ready is False and (receivers or pending_limit or defer_exhausted) and not smoke)
            options={'clips_per_recording':entry_cap} if entry_cap!=3 else {}
            if (repeat_short or entry_dense_cap(entry_cap,entry)) and not smoke:options['repeat_short_windows']=True
            overlap=overlap_policy(state,entry)
            if overlap:options['overlap_strides']=overlap['strides']
            if selected_only:options['selected_only_pack']=True
            if frame_transform:options['frame_transform']=frame_transform
            if key:
                options['remaining']=min(remaining,post_saved['max_eligible_clips']) if post_saved else remaining
            if post_saved:
                options.pop('repeat_short_windows',None)
                if post_saved['eligibility_profile']=='repeat-short-v1':options['repeat_short_windows']=True
            try:
                admission=None
                if fast_resume and state['recordings'].get(rid)=='admitted' and not smoke:
                    from campaign_admitted_resume import read as resume_read,bootstrap as resume_bootstrap
                    admission=resume_read(args.out,folder,entry,remaining=options.get('remaining'),cap=entry_cap)
                    if admission is None:
                        admission=resume_bootstrap(args.out,folder,entry,state,remaining=options.get('remaining'),cap=entry_cap)
                if admission is None and worker_pack and state['recordings'].get(rid)!='admitted':
                    from campaign_worker_registration import consume
                    admission=consume(args.manifest,args.out,folder,entry,state,remaining=remaining,cap=entry_cap)
                if admission is not None:
                    selection=admission.get('episode_selection')
                    if (selection is not None)!=(overlap is not None) or selection and selection['stride_frames'] not in overlap['strides']:
                        admission=None
                if admission is None:
                    admission=register(folder,entry,smoke=smoke,**options)
                    if fast_resume and admission['status']=='admitted':
                        from campaign_admitted_resume import write as resume_write
                        resume_write(args.out,folder,entry,admission)
            except InsufficientSmokeCoverage:
                if not smoke or not smoke_cap:
                    raise
                return defer_smoke('no complete three-length smoke')
            state['recordings'][rid]=admission['status']
            if smoke:
                smoke_passed=(admission['status']=='admitted')
                if not smoke_passed:
                    save(ledger,state)
                    return False
            if key and admission['status']=='admitted':
                progress[key] += len(admission['episodes'])
                if defer_exhausted and progress[key]==quota_targets[key] and state.get('deferred_cells'):
                    state['deferred_cells']=[r for r in state['deferred_cells'] if (r['park'],r['skateboard'])!=key]
                if smoke:
                    # Only after a real three-length smoke passes can earlier
                    # independently valid partial episodes contribute. Recheck
                    # each old recording using the ordinary admission path.
                    for old,old_folder,saved in deferred:
                        old_key=(old['park'],old['skateboard'])
                        if old_key!=key:
                            raise RuntimeError('initial smoke replacement crossed a quota cell')
                        available=quota_targets[key]-progress[key]
                        if not saved['eligible_episodes'] or not available:
                            state['recordings'][old['id']]='incomplete smoke; quality evidence only'
                            continue
                        options={'clips_per_recording':clips_per_recording} if clips_per_recording!=3 else {}
                        if saved.get('eligibility_profile')=='repeat-short-v1':options['repeat_short_windows']=True
                        if selected_only:options['selected_only_pack']=True
                        if frame_transform:options['frame_transform']=frame_transform
                        promoted=register(old_folder,old,smoke=False,remaining=available,**options)
                        state['recordings'][old['id']]=promoted['status']
                        if promoted['status']=='admitted':
                            progress[key]+=len(promoted['episodes'])
                state['quota_progress'] = [dict(park=p,skateboard=b,clips=n) for (p,b),n in progress.items()]
            if visited_reservation is not None:persist_pending()
            save(ledger,state)
            return True
        completed_raw=physical_completion(folder,allow_deferred=deferred_native) if folder.exists() else None
        if completed_raw=='captured':
            if not admit_capture():
                if defer_exhausted and not smoke:continue
                if smoke or key:return
            continue
        if completed_raw=='deferred':
            # It is a known stopped physical acquisition, NOT an admitted
            # native movie. The external worker owns fetch/decode/cleanup.
            consecutive_faults=0
            last_capture=folder
            reserve_pending()
            continue
        def recover_clean_fault():
            nonlocal consecutive_faults,last_capture
            if not all((folder/name).is_file() for name in ('scene.json','scene-selection.json')):
                # No independent completed selection exists. The retry tool
                # cannot prove or restore it; preserve every screenshot/log.
                # Only an operator-verified fresh state and an archived failed
                # preflight can permit a fresh attempt at this manifest row.
                if any((folder/name).exists() for name in ('start-intent.json','recording.json','receipts.json')):
                    reason='incomplete selection with recorder evidence; reconcile exact UUID'
                else:
                    reason='incomplete preflight; preserve evidence and verify fresh selector state before retry'
                state['recordings'][rid]=reason
                save(ledger,state)
                raise RuntimeError(f'{rid}: {reason}')
            if (not retry_limit or not key or args.admission_only or (args.out/'PAUSE').exists()
                    or time.monotonic()+take_margin_s(entry)>deadline):
                return False
            if not all((args.selector_profile,args.selector_qualification,args.selector_state,args.rig_owner)):
                return False
            command=[sys.executable,str(HERE/'recover_timed_capture_retry.py'),
                     '--folder',str(folder),'--park',entry['park'],'--skateboard',str(entry['skateboard']),
                     '--selector-profile',str(args.selector_profile),'--selector-qualification',str(args.selector_qualification),
                     '--selector-state',str(args.selector_state),'--rig-owner',args.rig_owner,
                     '--pause-file',str(args.out/'PAUSE'),'--phone-ip',args.phone_ip,'--port',args.port,
                     '--tunnel-python',args.tunnel_python,'--predecessor-wait',str(max(0,min(PREDECESSOR_WAIT_S,deadline-time.monotonic()-take_margin_s(entry))))]
            if args.rsd: command.extend(('--rsd',*args.rsd))
            if args.runner: command.extend(('--runner',args.runner))
            if args.cleanup_python: command.extend(('--cleanup-python',args.cleanup_python))
            if args.attachment_directory: command.extend(('--attachment-directory',args.attachment_directory))
            subprocess.run(command,check=True)
            proof=folder/'retry-recovery'/'proof.json'
            record_clean_failure(state, rid, proof)
            save(ledger,state)
            consecutive_faults+=1
            last_capture=None  # the next capture performs the full qualified route
            return True
        if folder.exists():
            if not recover_clean_fault():
                raise RuntimeError(f'{rid} has partial capture evidence; recover exact UUID before continuing')
            if consecutive_faults>=retry_limit:
                return
            continue
        if cross_cell and key and reserved_for(key)>=remaining:
            # This spare is not quota-filled yet: earlier proof may come up
            # short. Skip untouched rows provisionally without recording a
            # permanent disposition, and move to the next condition once.
            continue
        if args.admission_only or count>=args.max_captures or time.monotonic()+take_margin_s(entry)>deadline or (args.out/'PAUSE').exists():
            if defer_exhausted:continue
            return
        if cross_cell:
            if len(pending)+len(unseen)>=pending_limit:
                if defer_exhausted:continue
                return
        else:
            if pending and (len(pending)>=pending_limit or sum(row['reserved_clips'] for row in pending)>=remaining):
                return
            if key and not permit_prior_deficits(key,include_reservations=False):
                raise RuntimeError('previous park/skateboard quota has not been filled; add more plans before advancing')
        prior=row_cadence(args,entry)
        if prior:
            capture_plan(Path(entry['plan']),cadence=True)
        command=[sys.executable,str(HERE/'collect_timed_pico_capture.py'),'--plan',entry['plan'],
                 '--out',str(folder),'--park',entry['park'],'--park-reference',entry['park_reference'],
                 '--phone-ip',args.phone_ip,'--port',args.port,'--tunnel-python',args.tunnel_python,
                 '--pause-file',str(args.out/'PAUSE')]
        if 'skateboard' in entry:
            if not args.selector_profile or not args.selector_qualification or not args.selector_state or not args.rig_owner:
                raise ValueError('new collection requires the qualified fixed selector, seeded state and rig owner')
            from fixed_scene_selector import qualified_profile
            qualified_profile(args.selector_profile, args.selector_qualification)
            command.extend(('--selector-profile',str(args.selector_profile),'--selector-qualification',str(args.selector_qualification),'--selector-state',str(args.selector_state),'--rig-owner',args.rig_owner))
            command.extend(('--skateboard',str(entry['skateboard'])))
            recovered_preflight=[r for r in state.get('preflight_retry_recoveries',[]) if r['id']==rid]
            if recovered_preflight:
                from recover_connection_only_preflight import validate_record
                recovered=recovered_preflight[-1]
                if (validate_record(args.out,recovered)['status']!='committed'
                        or recovered['source_plan_sha256']!=file_hash(Path(entry['plan']))):
                    raise ValueError('connection-only retry source or archived evidence changed')
                # Network failure happened before all motion. Re-establish
                # the exact deterministic full park and board selection.
            elif last_capture is not None and ((last_capture/'capture.json').is_file() or deferred_native):
                command.extend(('--previous-selection',str(last_capture)))
        elif entry.get('deck'):
            command.extend(('--deck',entry['deck'],'--deck-reference',entry['deck_reference']))
        if args.rsd: command.extend(('--rsd',*args.rsd))
        if deferred_native:
            if not prior:raise ValueError('deferred native route requires qualified stock cadence')
            def deferred_raw():
                found=[]
                for saved in [*pending,*unseen.values()]:
                    raw=args.out/saved['id']
                    if physical_completion(raw,allow_deferred=True)=='deferred':found.append(raw)
                return found
            outstanding=deferred_raw()
            wait_until=getattr(args,'native_capacity_wait_until',None)
            if len(outstanding)>1 and wait_until is not None:
                # Two stopped movies await the native worker's decode and exact
                # cleanup. Wait here (bounded by the batch's physical cutoff)
                # for one to finish instead of returning an empty callback;
                # the two-attachment cap itself is unchanged.
                while (len(outstanding)>1 and time.time()<wait_until and time.monotonic()+take_margin_s(entry)<=deadline
                       and not (args.out/'PAUSE').exists()):
                    time.sleep(1.)
                    if any((raw/'capture.json').is_file() for raw in outstanding):outstanding=deferred_raw()
                if time.monotonic()+take_margin_s(entry)>deadline or (args.out/'PAUSE').exists():
                    if defer_exhausted:continue
                    return
            if len(outstanding)>1:
                if defer_exhausted:continue
                return
            command.append('--defer-native-export')
            if outstanding:command.extend(('--previous-raw-acquisition',str(outstanding[0])))
        if getattr(args,'native_codec',None):command.extend(('--native-codec',args.native_codec))
        if args.touch_anchors: command.append('--touch-anchors')
        if getattr(args,'advisory_menu_check',False): command.append('--advisory-menu-check')
        if args.frame_witnesses: command.append('--frame-witnesses')
        if prior:
            command.extend(('--display-cadence-qualification',str(prior.resolve())))
            if getattr(args,'display_cadence_cache',None):
                command.extend(('--display-cadence-cache',str(args.display_cadence_cache.resolve())))
        if getattr(args,'replaykit_config',None):
            command.extend(('--replaykit-config',str(args.replaykit_config),
                            '--replaykit-qualification',str(args.replaykit_qualification),
                            '--operator-wait',str(args.operator_wait)))
            if args.in_app_picker: command.append('--in-app-picker')
            if getattr(args,'start_broadcast',None): command.extend(('--start-broadcast',str(args.start_broadcast)))
        if args.marker_helper: command.extend(('--marker-helper',args.marker_helper))
        if args.runner: command.extend(('--runner',args.runner))
        if args.cleanup_python: command.extend(('--cleanup-python',args.cleanup_python))
        if args.attachment_directory: command.extend(('--attachment-directory',args.attachment_directory))
        count+=1
        try:
            subprocess.run(command,check=True)
        except subprocess.CalledProcessError:
            if not folder.is_dir() or not recover_clean_fault():
                raise
            if consecutive_faults>=retry_limit:
                return
            continue
        state['recordings'][rid]='awaiting independent timing evidence and execution labels'
        save(ledger,state)
        # Optional autonomous export uses exactly the ordinary independent
        # timing exporter. It never substitutes an expectation for a receipt.
        if deferred_native and physical_completion(folder,allow_deferred=True)=='deferred':
            consecutive_faults=0
            last_capture=folder
            reserve_pending()
        elif receivers or pending_limit:
            if not admit_capture():
                return
        elif smoke or key:
            return


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--selector-profile',type=Path)
    p.add_argument('--selector-qualification',type=Path)
    p.add_argument('--selector-state',type=Path)
    p.add_argument('--rig-owner')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--max-captures',default=1,type=int)
    p.add_argument('--minutes',default=4.,type=float)
    p.add_argument('--receiver', action='append', type=Path, help='auto-export independent labels from this calibrated receiver (repeatable)')
    p.add_argument('--pending-exports',type=int,choices=range(1,25),default=0,metavar='1..24',
                   help='after admitted smoke, reserve bounded same-condition captures for an external CPU worker; never count pending clips')
    p.add_argument('--plan-preflight-cache',type=Path,help='exact local source preflight memo; actual dispatch still independently checks plan')
    p.add_argument('--defer-native-export',action='store_true',help='bounded external worker owns exact stopped native attachment retrieval and cleanup')
    p.add_argument('--pending-worker-pack',action='store_true',help='wait for exact ordinary registration from the bounded offline worker')
    p.add_argument('--native-capacity-wait-until',type=float,help='deferred native only: until this epoch, wait for the native worker to free one of two stopped attachments instead of returning')
    p.add_argument('--defer-exhausted-cells',action='store_true',help='continue later cells only when every source in a deficient prior cell is terminal or pending')
    p.add_argument('--pending-cross-cell',action='store_true',help='with two external export reservations, allow one later cell only when earlier residual is fully reserved')
    p.add_argument('--prior-pilot-smoke',type=Path,nargs=2,metavar=('PILOT_MANIFEST','PILOT_ROOT'),
                   help='carry only a completed exact recursive pilot smoke into its 550-clip bulk')
    p.add_argument('--smoke-attempts',type=int,choices=range(2,7),default=0,metavar='2..6',
                   help='bounded fresh IDs for complete but inadequate initial recordings; never admit before a three-length smoke')
    p.add_argument('--clips-per-recording',type=int,choices=(3,4),
                   help='opt in to fourth 120-frame episode if independent coverage permits; smoke stays exactly three')
    p.add_argument('--continuous-overlap-stride',choices=('adaptive','60','30','15'),help='prospective explicit overlap grid; adaptive chooses widest sufficient stride')
    p.add_argument('--continuous-overlap-cap',type=int,choices=range(13,21),help='prospective per-recording overlap quota, never exceeds exact cell residual')
    p.add_argument('--continuous-clips-per-recording',type=int,choices=CONTINUOUS_CLIP_CAPS,
                   help='prospective explicit continuous-stock profile only; retains all historical four-clip admissions')
    p.add_argument('--frame-transform',choices=('full-rgb24-cv2-area-128x288-v1','pyav-area-rgb24-128x288-v1'),
                   help='explicit RGB packing transform for new immutable bundles')
    p.add_argument('--selected-only-pack','--selected-only',dest='selected_only_pack',action='store_true',help='store exact RGB only at admitted native episode indices; retain full original PTS')
    p.add_argument('--repeat-short-windows',action='store_true',
                   help='after exact smoke, permit repeated independently valid 120/300 clips under four-clip cap')
    p.add_argument('--retry-clean-faults',type=int,choices=(2,3,4,5),default=0,
                   help='stop after this many consecutive failed acquisitions; retry only with fresh clean recorder/board/scene proof')
    p.add_argument('--fast-admitted-resume',action='store_true',help='previously fully registered local captures only; final corpus still independently verifies')
    p.add_argument('--admission-only',action='store_true',help='offline; never opens a connection')
    p.add_argument('--native-codec',choices=('h264','hevc'),help='explicit prospective native recorder codec; ordinary timing and density checks unchanged')
    p.add_argument('--phone-ip')
    p.add_argument('--port')
    p.add_argument('--tunnel-python')
    p.add_argument('--runner')
    p.add_argument('--marker-helper')
    p.add_argument('--touch-anchors',action='store_true',help='collect same-boot UIKit calibration outside the movie')
    p.add_argument('--advisory-menu-check',action='store_true',help='pass --advisory-menu-check to each capture')
    p.add_argument('--frame-witnesses',action='store_true',help='collect independent moving-game screenshots in this movie')
    p.add_argument('--replaykit-config',type=Path,help='private config from the installed ReplayKit extension')
    p.add_argument('--in-app-picker',action='store_true',help='open the authenticated extension picker in its signed helper')
    p.add_argument('--start-broadcast',type=Path,metavar='VERIFIED_SHEET_PNG',
                   help='tap Start Broadcast once on the verified selected XR2 Frame Witness sheet')
    p.add_argument('--operator-wait',default=90,type=operator_wait_seconds,help='seconds to wait for broadcast consent (1–1800)')
    p.add_argument('--replaykit-qualification',type=Path,help='raw prior moving ReplayKit diagnostic')
    p.add_argument('--display-cadence-cache',type=Path,
                   help='trusted local positive prior diagnostic cache directory')
    p.add_argument('--display-cadence-qualification',type=Path,
                   help='verified rolling-reentry recording and compact stock native display timing')
    p.add_argument('--cleanup-python')
    p.add_argument('--attachment-directory',choices=('Attachments','tmp/Attachments'))
    p.add_argument('--rsd',nargs=2)
    args=p.parse_args()
    try:
        cadence_options(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.receiver and not all(path.is_dir() for path in args.receiver):
        p.error('automatic export needs existing calibrated receiver folders')
    if args.pending_exports and args.receiver:
        p.error('capture-ahead is for an external CPU worker, not concurrent rig-local decoding')
    if not args.admission_only and not all((args.phone_ip,args.port,args.tunnel_python)):
        p.error('physical capture requires a phone IP, Pico UART and tunnel Python')
    if (args.touch_anchors or args.frame_witnesses) and not args.marker_helper:
        p.error('touch anchors and frame witnesses require a signed --marker-helper')
    if args.in_app_picker and not args.replaykit_config:
        p.error('the in-app picker needs ReplayKit')
    if args.start_broadcast and not args.in_app_picker:
        p.error('--start-broadcast requires --in-app-picker')
    if bool(args.replaykit_config) != bool(args.replaykit_qualification) or (args.replaykit_config and
            (args.frame_witnesses or not args.touch_anchors or not args.marker_helper)):
        p.error('ReplayKit requires its config, prior moving diagnostic, --touch-anchors and --marker-helper')
    if args.native_capacity_wait_until is not None and (not args.defer_native_export or args.admission_only):
        p.error('native capacity wait applies only to a physical deferred-native callback')
    if args.max_captures<1 or not 0<args.minutes<=480:
        p.error('expected a positive capture cap and at most the project eight-hour window')
    args.out=args.out.resolve()
    args.manifest=args.manifest.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    os.umask(0o077)
    with (args.out/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)


if __name__=='__main__':
    main()
