from pathlib import Path
from types import SimpleNamespace
import sys
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import prior_pilot_smoke as prior
import run_timed_pico_campaign as campaign
import supervise_recursive_bulk as supervisor
from collect_timed_pico_capture import file_hash,load,save
from build_recursive_pico_campaign import targets
from trueskate_ai.collection.skateboards import PARKS,quotas,pilot_quotas
from trueskate_ai.control import pico_timed_path as timed
from test_recursive_bulk_supervisor import manifest,admit


@pytest.fixture
def sources(tmp_path,monkeypatch):
    pilot_manifest=tmp_path/'pilot.json'; source=manifest('pilot')
    for row in source['recordings']:
        path=tmp_path/(row['id']+'-plan.json');save(path,dict(trajectory_version=timed.VERSION));row['plan']=str(path)
    save(pilot_manifest,source)
    pilot_root=tmp_path/'pilot';pilot_root.mkdir();admit(pilot_manifest,pilot_root)
    first=source['recordings'][0]['id'];folder=pilot_root/first
    receipt=load(folder/'admission.json');receipt['bundle_digest']='7'*64;save(folder/'admission.json',receipt)
    save(folder/'recording.json',dict(uuid=str(uuid.uuid4())))
    bulk_manifest=tmp_path/'bulk.json';bulk=manifest('bulk')
    for row in bulk['recordings']:
        path=tmp_path/(row['id']+'-plan.json');save(path,dict(trajectory_version=timed.VERSION));row['plan']=str(path)
        row['park_reference']='park.png';row['display_cadence_qualification']='qualified'
    save(bulk_manifest,bulk)
    monkeypatch.setattr(campaign,'read_campaign',lambda path:load(path)['recordings'])
    calls=[]
    def material(raw,entry,receipt):
        calls.append(raw)
        return dict(source_plan_sha256=file_hash(Path(entry['plan'])),raw_sha256={'receipt':file_hash(raw/'admission.json')})
    monkeypatch.setattr(prior,'smoke_material',material)
    import assemble_timed_pico_corpus as corpus
    monkeypatch.setattr(corpus,'registered',lambda *a:dict(bundle_digest='7'*64))
    return bulk_manifest,pilot_manifest,pilot_root,first,calls


def test_exact_full_pilot_binding_is_read_only_and_reproducible(sources):
    bulk,pilot,root,first,calls=sources
    old_manifest=pilot.read_bytes(); old_ledger=(root/'campaign.json').read_bytes()
    proof=prior.make_binding(bulk,pilot,root)
    assert proof['pilot_clips']==50 and proof['episode_lengths']==[120,300,600]
    assert proof['smoke_id']==first and proof['report_step_us']==2000 and proof['touch_anchors'] is True
    assert proof['pilot_manifest_sha256']==file_hash(pilot) and proof['bulk_manifest_sha256']==file_hash(bulk)
    assert prior.validate_binding(bulk,proof)==proof and len(calls)==2
    assert pilot.read_bytes()==old_manifest and (root/'campaign.json').read_bytes()==old_ledger
    # Even an innocuous changed source ledger is not the originally carried proof.
    state=load(root/'campaign.json');state['changed']=True;save(root/'campaign.json',state)
    with pytest.raises(ValueError,match='binding changed'):
        prior.validate_binding(bulk,proof)


def test_cannot_carry_incomplete_pilot_or_overlapping_bulk_ids(sources):
    bulk,pilot,root,first,_=sources
    original=load(bulk);changed=load(bulk);changed['recordings'][0]['id']=first;save(bulk,changed)
    with pytest.raises(ValueError,match='disjoint'):
        prior.make_binding(bulk,pilot,root)
    save(bulk,original)
    state=load(root/'campaign.json');state['recordings'][first]='withheld'
    state['quota_progress'][0]['clips']-=3;save(root/'campaign.json',state)
    with pytest.raises(ValueError,match='exact 50'):
        prior.make_binding(bulk,pilot,root)


def test_carry_rejects_changed_physical_cadence_or_missing_stock_input(sources):
    bulk,pilot,root,_,_=sources
    rows=load(bulk);source=Path(rows['recordings'][0]['plan'])
    save(source,dict(report_step_us=5000,trajectory_version=timed.VERSION_5MS))
    with pytest.raises(ValueError,match='same qualified stock 2ms'):
        prior.make_binding(bulk,pilot,root)
    folder=root/'physical';folder.mkdir()
    save(folder/'capture.json',dict(status='captured',frame_witness_source='game-display-cadence',touch_anchors=True,trajectory_version=timed.VERSION))
    save(folder/'plan.json',dict(trajectory_version=timed.VERSION))
    prior.stock_2ms_capture(folder)
    save(folder/'capture.json',dict(status='captured',frame_witness_source='game-display-cadence',touch_anchors=False,trajectory_version=timed.VERSION))
    with pytest.raises(ValueError,match='same stock 2ms'):
        prior.stock_2ms_capture(folder)


def test_bulk_first_recording_can_independently_admit_one_clip_with_carried_smoke(sources,monkeypatch,tmp_path):
    bulk,pilot,root,_,_=sources
    out=tmp_path/'bulk-runs';out.mkdir()
    proof=prior.make_binding(bulk,pilot,root)
    monkeypatch.setattr(prior,'make_binding',lambda *a,**kw:proof)
    monkeypatch.setattr(prior,'validate_binding',lambda *a:proof)
    import fixed_scene_selector
    monkeypatch.setattr(fixed_scene_selector,'qualified_profile',lambda *a:None)
    monkeypatch.setattr(campaign,'row_cadence',lambda *a:None)
    monkeypatch.setattr(campaign,'export_pending',lambda *a:True)
    captures=[]
    def physical(cmd,check):
        folder=Path(cmd[cmd.index('--out')+1]);folder.mkdir();captures.append(folder.name)
        save(folder/'capture.json',dict(status='captured',frame_witness_source='game-display-cadence',touch_anchors=True,trajectory_version=timed.VERSION))
        save(folder/'plan.json',dict(trajectory_version=timed.VERSION))
    monkeypatch.setattr(campaign.subprocess,'run',physical)
    admitted=[]
    def register(folder,entry,*,smoke,remaining):
        assert smoke is False
        admitted.append(entry['id']);return dict(status='admitted',episodes=[[0,120]])
    monkeypatch.setattr(campaign,'register',register)
    args=SimpleNamespace(out=out,manifest=bulk,minutes=100,max_captures=1,admission_only=False,
        prior_pilot_smoke=[pilot,root],receiver=['local'],phone_ip='phone',port='serial',tunnel_python='device-python',
        selector_profile='profile',selector_qualification='report',selector_state='state',rig_owner='owner',
        rsd=None,touch_anchors=True,frame_witnesses=False,marker_helper='helper',runner=None,cleanup_python=None,attachment_directory=None)
    campaign.run(args)
    state=load(out/'campaign.json')
    assert len(captures)==1 and admitted==captures and state['prior_pilot_smoke']==proof
    assert state['quota_progress'][0]['clips']==1


def test_supervisor_bulk_needs_carried_smoke_even_if_new_record_has_all_lengths(sources,tmp_path):
    bulk,pilot,root,_,_=sources
    out=tmp_path/'bulk-runs';out.mkdir();admit(bulk,out,limit=1)
    state=load(out/'campaign.json');state.pop('prior_pilot_smoke');save(out/'campaign.json',state)
    with pytest.raises(ValueError,match='lacks its verified carried'):
        supervisor.campaign_progress(bulk,out,quotas(targets('bulk')))


def test_prior_binding_uses_exact_witness_profile_including_equal_elapsed_pair(tmp_path):
    from xr2_timed_paths.frame_witness import cadence
    profile=cadence.ABSOLUTE_EQUAL_PAIR_PROFILE
    save(tmp_path/cadence.MANIFEST,dict(alignment_profile=profile))
    assert prior.bound_alignment_profile(tmp_path,{'witness':{'match':{'alignment_profile':profile}}})==profile
    with pytest.raises(ValueError,match='alignment profile differs'):
        prior.bound_alignment_profile(tmp_path,{'witness':{'match':{'alignment_profile':cadence.ABSOLUTE_PROFILE}}})
    save(tmp_path/cadence.MANIFEST,{})
    assert prior.bound_alignment_profile(tmp_path,{'witness':{'match':{}}}) is None


def test_completed_composite_pilot_can_carry_to_bulk_without_second_smoke(sources):
    from qualify_composite_pilot_smoke import SCHEMA as COMPOSITE
    from extend_recursive_smoke_manifest import sha
    bulk,pilot,root,first,_=sources
    second=load(pilot)['recordings'][1]['id']
    items=[]
    for rid,episodes in ((first,[[0,600],[600,120],[720,120]]),(second,[[0,300],[300,120],[420,120]])):
        folder=root/rid;entry=next(r for r in load(pilot)['recordings'] if r['id']==rid)
        receipt=load(folder/'admission.json');receipt.update(episodes=episodes,bundle_digest='7'*64);save(folder/'admission.json',receipt)
        items.append(dict(id=rid,episodes=episodes,admission_sha256=file_hash(folder/'admission.json'),
                          material=prior.smoke_material(folder,entry,receipt)))
    before=(root/'campaign.json').read_bytes();audit=root/'composite-smoke';audit.mkdir()
    (audit/'ledger-before.json').write_bytes(before)
    proof=dict(schema=COMPOSITE,manifest_sha256=file_hash(pilot),condition=dict(park=PARKS[0],skateboard=0),
        report_step_us=2000,trajectory_version=timed.VERSION,frame_witness_source='game-display-cadence',
        episode_lengths=[120,300,600],clips=6,recordings=items,audit_dir='composite-smoke',ledger_before_sha256=sha(before))
    save(audit/'proof.json',proof)
    state=load(root/'campaign.json');state['composite_smoke']=proof;save(root/'campaign.json',state)
    carried=prior.make_binding(bulk,pilot,root)
    assert carried['smoke_kind']=='composite' and carried['smoke_ids']==[first,second]
    assert carried['composite_smoke']==proof and prior.validate_binding(bulk,carried)==carried
