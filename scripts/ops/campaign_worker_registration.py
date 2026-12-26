"""Ordinary offline registration of a bounded pending raw by the single worker.

The worker performs full current label verification and RGB pack, writes
the exact ordinary admission, never edits campaign.json. The main callback
validates that same receipt and exact current evidence before counting clips.
"""
from pathlib import Path

from collect_timed_pico_capture import file_hash,load,save
from campaign_admitted_resume import (snapshot,write,verify_bundle_identity,code_identity,
                                      code_matches,semantic_hash,_legacy_root)

SCHEMA='recursive-pending-worker-registration-v1'
RECEIPT='worker-registration.json'


def resolved_entry(manifest,row):
    result=dict(row)
    for key in ('plan','park_reference','deck_reference','display_cadence_qualification'):
        if result.get(key):result[key]=str((manifest.parent/result[key]).resolve())
    return result


def options(state,entry,remaining):
    from run_timed_pico_campaign import recording_clip_cap,overlap_policy,entry_dense_cap
    cap=recording_clip_cap(state,entry)
    result=dict(smoke=False,remaining=remaining)
    if cap!=3:result['clips_per_recording']=cap
    if state.get('repeat_short_windows') or entry_dense_cap(cap,entry):result['repeat_short_windows']=True
    if state.get('selected_only_pack'):result['selected_only_pack']=True
    if state.get('frame_transform'):result['frame_transform']=state['frame_transform']
    overlap=overlap_policy(state,entry)
    if overlap:result['overlap_strides']=overlap['strides']
    return result


def pack_reserved(manifest,root,entry,state,reservation):
    from run_timed_pico_campaign import register,recording_clip_cap
    folder=root/entry['id'];marker=folder/RECEIPT
    if marker.exists():return load(marker)
    identity=file_hash(manifest);rid=entry['id']
    key=(entry['park'],entry['skateboard'])
    cap=recording_clip_cap(state,entry)
    pending=state.get('pending_exports',[])
    if (state['manifest_sha256']!=identity or state['recordings'].get(rid)!='awaiting ordered independent admission'
            or reservation not in pending or reservation['id']!=rid
            or (reservation['park'],reservation['skateboard'])!=key
            or type(reservation['reserved_clips']) is not int or not 1<=reservation['reserved_clips']<=cap
            or load(folder/'capture.json')['status']!='captured'):
        raise ValueError('worker pack requires exact named completed pending reservation')
    amount=reservation['reserved_clips'];opts=options(state,entry,amount)
    row=dict(schema=SCHEMA,manifest_sha256=identity,entry=entry,reservation=reservation,options=opts,
             capture_sha256=file_hash(folder/'capture.json'),worker_code=code_identity(),
             worker_module_sha256=file_hash(Path(__file__)))
    # A preceding same-cell reservation may later yield less than expected,
    # making more of this movie eligible. Do not freeze a small membership
    # prematurely. The ordinary main callback handles it after actual count.
    earlier=pending[:pending.index(reservation)]
    if (rid in state.get('post_smoke_reanalyses',{}) or
            amount<cap and any((r['park'],r['skateboard'])==key for r in earlier)):
        row.update(status='defer-to-main')
    else:
        result=register(folder,entry,**opts)
        if result['status']=='admitted':
            checked=snapshot(folder,entry,result)
            row.update(status='admitted',admission_sha256=file_hash(folder/'admission.json'),material=checked['material'])
        elif result['status']=='no admitted episodes':
            # Main cheaply reproduces the empty chooser; no packed data.
            row.update(status='defer-to-main')
        else:raise ValueError('unexpected worker registration result')
    if file_hash(folder/'capture.json')!=row['capture_sha256']:
        raise ValueError('completed raw changed during worker registration')
    save(marker,row)
    return row


def worker_module_matches(row):
    current=Path(__file__).resolve();expected=row['worker_module_sha256']
    if expected==file_hash(current):return True
    try:
        code=row['worker_code']
        old_root=Path(code['release_root']) if code.get('profile')=='admission-semantic-v1' else _legacy_root(code)[0]
        old=old_root/'scripts'/'ops'/current.name
        # Only packing and policy selection need match. Consumption now
        # positively re-checks exact material and bundle identity itself.
        functions=('resolved_entry','options','pack_reserved')
        return (file_hash(old)==expected and semantic_hash(old,only_functions=functions)==semantic_hash(current,only_functions=functions))
    except (OSError,ValueError,KeyError,TypeError,SyntaxError):return False


def manifest_lineage(state,old,new):
    """True when old == new, or the ledger's recorded manifest migrations lead from old to new.

    An audited migration (extension or re-plan) keeps every touched row verbatim;
    consume() still requires the receipt's row to equal the current row exactly."""
    if old==new:return True
    steps={m.get('old_manifest_sha256'):m.get('new_manifest_sha256') for m in state.get('manifest_migrations',[])}
    seen=set()
    while old in steps and old not in seen:
        seen.add(old);old=steps[old]
        if old==new:return True
    return False


def consume(manifest,root,folder,entry,state,*,remaining,cap):
    marker=folder/RECEIPT
    if not marker.is_file():return None
    row=load(marker);reservation=row['reservation'];rid=entry['id']
    amount=reservation['reserved_clips']
    if (row.get('schema')!=SCHEMA or not manifest_lineage(state,row['manifest_sha256'],file_hash(manifest))
            or state['manifest_sha256']!=file_hash(manifest) or row['entry']!=entry
            or row['capture_sha256']!=file_hash(folder/'capture.json')
            or reservation['id']!=rid or (reservation['park'],reservation['skateboard'])!=(entry['park'],entry['skateboard'])
            or not 1<=amount<=cap or row['options']!=options(state,entry,amount)):
        raise ValueError('offline worker registration differs from exact current source or policy')
    if row['status']=='defer-to-main':return None
    if row['status']!='admitted':raise ValueError('unknown offline worker registration status')
    admission=load(folder/'admission.json')
    if (state['recordings'].get(rid) not in ('awaiting ordered independent admission','admitted')
            or admission.get('schema')!='pico-timed-capture-admission-v1' or admission.get('status')!='admitted'
            or admission.get('id')!=rid or file_hash(folder/'admission.json')!=row['admission_sha256']
            or not 1<=len(admission['episodes'])<=min(amount,remaining)):
        raise ValueError('offline worker admission exceeds actual residual or differs')
    if not code_matches(row['worker_code'],code_identity()) or not worker_module_matches(row):
        # A completed ordinary worker registration survives a code update.
        # Do not trust the stale memo as a current proof: the main caller
        # falls back to full ordinary verify_export+existing bundle check,
        # with no repack or new physical action.
        return None
    checked=snapshot(folder,entry,admission)
    if checked['material']!=row['material']:raise ValueError('offline worker raw/packed evidence changed before quota admission')
    verify_bundle_identity(folder,entry,admission)
    write(root,folder,entry,admission,checked=checked)
    return admission
