"""Carry a completed recursive pilot's exact physical smoke into its 550-clip bulk.

This is a read-only qualification of the same first smoke, not a new admission
route. The bulk runner continues to use every ordinary per-recording check.
"""
from pathlib import Path
import uuid

from collect_timed_pico_capture import file_hash,load,capture_plan
from build_recursive_pico_campaign import targets
from trueskate_ai.collection.skateboards import PARKS,pilot_quotas,quotas,verify_selection
from trueskate_ai.control import pico_timed_path as timed

SCHEMA='recursive-prior-pilot-smoke-v1'


def is_bulk(quota_targets):return quota_targets==quotas(targets('bulk'))


def stock_capture(folder,expected_step):
    cap=load(folder/'capture.json'); plan=load(folder/'plan.json')
    if (cap.get('status')!='captured' or cap.get('frame_witness_source')!='game-display-cadence'
            or cap.get('touch_anchors') is not True or cap.get('frame_witnesses') is True
            or timed.physical_step(cap,require_version=True)!=expected_step
            or timed.physical_step(plan,require_version=True)!=expected_step):
        raise ValueError(f'carried smoke requires the same stock {expected_step//1000}ms physical capture mode')
    return cap,plan


def stock_2ms_capture(folder):
    return stock_capture(folder,timed.STEP_US)


def bulk_material(manifest,pilot_ids):
    source=load(manifest)
    if not is_bulk(quotas(source['quotas'])):
        raise ValueError('prior pilot smoke is only for the exact 550-clip bulk manifest')
    rows=source['recordings']; ids={r['id'] for r in rows}
    epoch=source.get('physical_epoch')
    historical=set(epoch.get('historical_ids',[])) if epoch else set()
    if len(ids)!=len(rows) or ids & pilot_ids:
        raise ValueError('pilot and bulk recording IDs must be disjoint')
    hashes={}
    for row in rows:
        path=(manifest.parent/row['plan']).resolve()
        step=timed.physical_step(load(path),require_version=True)
        expected=5000 if epoch and row['id'] not in historical else timed.STEP_US
        if not row.get('display_cadence_qualification') or step!=expected:
            raise ValueError(f'bulk plans must use the same qualified stock {expected//1000}ms capture route')
        hashes[row['id']]=file_hash(path)
    return hashes


def _verify_members(root,expected):
    result={}
    for name,digest in expected.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()) or file_hash(path)!=digest:
            raise ValueError('prior pilot smoke independent source bytes changed: '+name)
        result[name]=digest
    return result


def bound_alignment_profile(folder,clock):
    from xr2_timed_paths.frame_witness import cadence
    profile=load(folder/cadence.MANIFEST).get('alignment_profile')
    if clock['witness']['match'].get('alignment_profile')!=profile:
        raise ValueError('prior pilot smoke alignment profile differs from its reproduced witness')
    return profile


def smoke_material(folder,entry,admission,*,expected_step=timed.STEP_US):
    """Bind all consumed witness/clock/selection evidence and packed episode members."""
    from xr2_timed_paths.frame_witness import stock_cache
    cap,plan=stock_capture(folder,expected_step)
    source=Path(entry['plan'])
    if plan!=capture_plan(source,cadence=True):
        raise ValueError('prior pilot physical plan differs from its manifest')
    for metadata in (load(folder/'player.json'),load(folder/'receipts.json')['summary']):
        if (metadata.get('status')!='passed' or timed.physical_step(metadata,require_version=True)!=expected_step
                or metadata.get('timed_receipt_check',{}).get('matched') is not True):
            raise ValueError('prior pilot smoke lacks exact successful physical delivery receipts')
    clock=load(folder/'clock-evidence.json')
    profile=bound_alignment_profile(folder,clock)
    if (clock['status']!='passed' or clock['witness']['method']!='game-display-cadence'
            or not clock.get('touch_clock') or timed.physical_step(clock)!=expected_step):
        raise ValueError('prior pilot smoke lacks independent stock frame and touch evidence')
    raw=stock_cache.material(folder,clock['max_time_us'])['raw_sha256']
    for section in ('raw_clock_sha256','touch_anchor_raw_sha256'):
        raw.update(_verify_members(folder,clock[section]))
    receiver=(folder/clock['receiver']).resolve()
    external=[dict(path=str(receiver),sha256=_verify_members(receiver,clock['receiver_raw_sha256']))]
    additional=clock.get('additional_receivers',[])
    hashes=clock.get('additional_receiver_raw_sha256',[])
    if len(additional)!=len(hashes):raise ValueError('prior pilot receiver evidence count differs')
    for path,expected in zip(additional,hashes,strict=True):
        receiver=(folder/path).resolve()
        external.append(dict(path=str(receiver),sha256=_verify_members(receiver,expected)))
    names={'admission.json','labels.json','clock-evidence.json','cleanup.json','player.json','receipts.json',
           'native-clock.json','scene-selection.json','admitted-bundle/bundle.json','park-reference.png',
           'before.png','skateboard-reference.png'}
    if plan.get('timing_parent_sha256')==file_hash(source):
        if file_hash(folder/'source-plan.json')!=file_hash(source):raise ValueError('prior pilot compact source bytes differ')
        names.add('source-plan.json')
    selection=verify_selection(folder,load(folder/'scene.json'),entry['park'],entry['skateboard'])
    for kind in ('park','skateboard'):
        evidence=[selection[kind]['selected'],selection[kind]['gameplay'],selection[kind+'_retained']]
        evidence += [row['location'] for row in list(evidence) if 'location' in row]
        names.update(row['path'] for row in evidence)
    from campaign_deferred_cleanup import verify_capture_cleanup
    finalized=verify_capture_cleanup(folder)
    if (folder/'raw-acquisition.json').is_file():
        names.update(('raw-acquisition.json','native-finalization.json'))
        names.update(finalized['evidence'])
        names.update(load(folder/'raw-acquisition.json')['raw_sha256'])
    bundle=load(folder/'admitted-bundle'/'bundle.json')
    if any('skateboard' in row for row in bundle['recordings']):names.add('admitted-bundle/skateboards.json')
    record,=bundle['recordings']
    if record['id']!=entry['id'] or record['episodes']!=admission['episodes']:
        raise ValueError('prior pilot bundle episode membership differs')
    names.update('admitted-bundle/'+record[key] for key in ('frames','pts','labels'))
    for name in names:
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()):raise ValueError('prior pilot smoke source escapes recording')
        raw[name]=file_hash(path)
    if (raw['native.mp4']!=admission['video_sha256'] or raw['receipts.json']!=admission['receipts_sha256']
            or raw['clock-evidence.json']!=admission['clock_evidence_sha256'] or raw['labels.json']!=admission['labels_sha256']):
        raise ValueError('prior pilot smoke admission identity differs')
    return dict(source_plan_sha256=file_hash(source),raw_sha256=raw,receivers=external,alignment_profile=profile)


def make_binding(bulk_manifest,pilot_manifest,pilot_root,*,smoke_id=None,deep=True):
    from run_timed_pico_campaign import read_campaign
    from supervise_recursive_bulk import campaign_progress
    bulk_manifest,pilot_manifest,pilot_root=map(lambda p:Path(p).resolve(),(bulk_manifest,pilot_manifest,pilot_root))
    if bulk_manifest==pilot_manifest:raise ValueError('pilot and bulk manifests must differ')
    rows=read_campaign(pilot_manifest)
    pilot_ids={r['id'] for r in rows}
    bulk_hashes=bulk_material(bulk_manifest,pilot_ids)
    progress=campaign_progress(pilot_manifest,pilot_root,quotas(pilot_quotas()))
    if not progress['complete'] or progress['clips']!=50 or not progress['smoke']:
        raise ValueError('prior pilot has not admitted its exact 50 clips and full smoke')
    ledger=load(pilot_root/'campaign.json')
    if ledger.get('composite_smoke'):
        from qualify_composite_pilot_smoke import validate_composite
        composite=validate_composite(pilot_manifest,pilot_root,ledger['composite_smoke'],state=ledger)
        entries={r['id']:r for r in rows}
        if deep:
            from assemble_timed_pico_corpus import registered
            for item in composite['recordings']:
                entry=entries[item['id']];folder=pilot_root/item['id']
                verified=registered(folder,entry,load(Path(entry['plan'])))
                if verified['bundle_digest']!=load(folder/'admission.json')['bundle_digest']:
                    raise ValueError('prior composite smoke did not reproduce an independent registered bundle')
        return dict(schema=SCHEMA,smoke_kind='composite',pilot_manifest=str(pilot_manifest),pilot_root=str(pilot_root),
                    pilot_manifest_sha256=file_hash(pilot_manifest),pilot_ledger_sha256=file_hash(pilot_root/'campaign.json'),
                    bulk_manifest_sha256=file_hash(bulk_manifest),bulk_plan_sha256=bulk_hashes,pilot_clips=50,
                    smoke_ids=[r['id'] for r in composite['recordings']],episode_lengths=[120,300,600],
                    composite_smoke=composite,report_step_us=timed.STEP_US,trajectory_version=timed.VERSION,
                    frame_witness_source='game-display-cadence',touch_anchors=True)
    for entry in rows:
        rid=entry['id'];folder=pilot_root/rid
        if smoke_id is not None and rid!=smoke_id:continue
        if (entry['park'],entry['skateboard'])!=(PARKS[0],0) or ledger['recordings'].get(rid)!='admitted':continue
        admission=load(folder/'admission.json')
        if len(admission['episodes'])!=3 or {n for _,n in admission['episodes']}!={120,300,600}:continue
        material=smoke_material(folder,entry,admission)
        if deep:
            from assemble_timed_pico_corpus import registered
            verified=registered(folder,entry,load(Path(entry['plan'])))
            if verified['bundle_digest']!=admission['bundle_digest']:
                raise ValueError('prior exact smoke did not reproduce its independent registered bundle')
        return dict(schema=SCHEMA,pilot_manifest=str(pilot_manifest),pilot_root=str(pilot_root),
                    pilot_manifest_sha256=file_hash(pilot_manifest),pilot_ledger_sha256=file_hash(pilot_root/'campaign.json'),
                    bulk_manifest_sha256=file_hash(bulk_manifest),bulk_plan_sha256=bulk_hashes,pilot_clips=50,
                    smoke_id=rid,recording_uuid=str(uuid.UUID(load(folder/'recording.json')['uuid'])),
                    episode_lengths=[120,300,600],episodes=admission['episodes'],bundle_digest=admission['bundle_digest'],
                    report_step_us=timed.STEP_US,trajectory_version=timed.VERSION,frame_witness_source='game-display-cadence',
                    touch_anchors=True,material=material)
    raise ValueError('prior pilot has no exact registered first-cell three-length smoke')


def validate_binding(bulk_manifest,proof):
    if not isinstance(proof,dict) or proof.get('schema')!=SCHEMA:
        raise ValueError('missing valid carried pilot smoke binding')
    current=make_binding(bulk_manifest,Path(proof['pilot_manifest']),Path(proof['pilot_root']),smoke_id=proof.get('smoke_id'),deep=False)
    if proof.get('smoke_kind')!='composite' and 'alignment_profile' not in proof.get('material',{}):
        # Historical carry receipts already hash both profile metadata and the
        # independent witness. Preserve their exact serialized binding.
        current['material'].pop('alignment_profile',None)
    if current!=proof:raise ValueError('prior pilot smoke source, physical mode or manifest binding changed')
    return proof
