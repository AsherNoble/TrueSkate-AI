from copy import deepcopy
import json
from pathlib import Path
import sys
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import extend_recursive_smoke_manifest as migration
from collect_timed_pico_capture import capture_plan,file_hash,load,save
from compact_timed_pico_plan import compact_file
from run_timed_pico_campaign import smoke_source_binding
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.collection.skateboards import PARKS,SLOTS,pilot_quotas
from test_pico_training_schedule import parents


@pytest.fixture
def fixture(tmp_path):
    seeds=parents()
    for i,row in enumerate(seeds):
        row['roles']=['index','middle']
        row['role_details']=[dict(role_source='manual',geometry_status='as_proposed') for _ in range(2)]
        row['video_sha256']=str(i+1)*64
        row['source_collection']='fixture'
        row['seed_family']='family-'+str(i)
        row['source_split']='train'
    plan_dir=tmp_path/'plans';plan_dir.mkdir()
    chosen=0
    def original(name,split='train'):
        nonlocal chosen
        chosen+=1
        path=plan_dir/f'{name}.json'
        source=deepcopy(seeds)
        for item in source:item['split']=split
        plan=sched.make_schedule(1000+chosen,split,source,human_percent=50,reviewed_only=True,contact_profile='two-active')
        save(path,plan)
        return path
    rows=[]
    first_cell=6
    park_ref=tmp_path/'ref.png';park_ref.write_bytes(b'park')
    diagnostic=tmp_path/'diagnostic';diagnostic.mkdir()
    for slot in SLOTS:
        for i in range(first_cell if slot==0 else 1):
            rid='old-'+str(slot)+'-'+str(i)
            path=original(rid)
            rows.append(dict(id=rid,plan=str(path),park=PARKS[0],skateboard=slot,
                             park_reference=str(park_ref),display_cadence_qualification=str(diagnostic)))
    manifest=tmp_path/'pilot-v1.json';save(manifest,dict(schema='pico-timed-capture-campaign-v1',quotas=pilot_quotas(),recordings=rows))
    root=tmp_path/'runs';root.mkdir()
    incomplete={}; statuses={}
    for row in rows[:4]:
        rid=row['id'];folder=root/rid;folder.mkdir()
        source=Path(row['plan']); plan=capture_plan(source,cadence=True)
        save(folder/'plan.json',plan);(folder/'source-plan.json').write_bytes(source.read_bytes())
        save(folder/'capture.json',dict(status='captured',frame_witness_source='game-display-cadence'))
        uid=str(uuid.uuid4());(folder/'native.mp4').write_bytes(rid.encode());(folder/'receipts.json').write_bytes(b'receipt')
        save(folder/'recording.json',dict(uuid=uid)); save(folder/'export.json',dict(uuid=uid,bytes=len(rid),sha256=file_hash(folder/'native.mp4')))
        save(folder/'cleanup.json',dict(remaining_uuids=[]))
        save(folder/'clock-evidence.json',dict(status='withheld',video_sha256=file_hash(folder/'native.mp4'),receipts_sha256=file_hash(folder/'receipts.json')))
        for stage in ('preflight','postflight'):save(folder/f'clock-{stage}.json',dict(summary=dict(status='passed')))
        incomplete[rid]=dict(reason='independent timing withheld',source_sha256=smoke_source_binding(folder),eligible_episodes=[])
        statuses[rid]='independently evaluated; awaiting three-length smoke'
    ledger=root/'campaign.json';save(ledger,dict(manifest_sha256=file_hash(manifest),recordings=statuses,
          incomplete_smoke=incomplete,smoke_attempts_cap=4,retry_clean_faults=2,capture_failures={},clips_per_recording=4))
    fresh=[]
    for i in range(2):
        source=original(f'new-source-{i}'); out=plan_dir/f'asym-{i}.json';compact_file(source,out,profile=sched.ASYMMETRIC_PROFILE);fresh.append(out)
    return manifest,root,tmp_path/'pilot-v2.json',fresh,rows


def migrate(fixture):
    manifest,root,out,fresh,_=fixture
    return migration.migrate(manifest,root,out,plans=fresh,new_smoke_cap=6,profile=sched.ASYMMETRIC_PROFILE)


def test_new_manifest_preserves_exact_old_rows_and_raw_ledger_with_fresh_ids(fixture):
    manifest,root,out,fresh,rows=fixture
    old=manifest.read_bytes();ledger_before=(root/'campaign.json').read_bytes()
    result=migrate(fixture)
    data=load(out);new_ids=[p.stem for p in fresh]
    assert data['quotas']==load(manifest)['quotas']
    assert [r['id'] for r in data['recordings']]==[r['id'] for r in rows[:4]]+new_ids+[r['id'] for r in rows[4:]]
    assert [r for r in data['recordings'] if r['id'] not in new_ids]==rows
    ledger=load(root/'campaign.json');old_ledger=json.loads(ledger_before)
    assert ledger['manifest_sha256']==file_hash(out) and ledger['smoke_attempts_cap']==6
    assert ledger['incomplete_smoke']==old_ledger['incomplete_smoke'] and ledger['retry_clean_faults']==2
    assert manifest.read_bytes()==old
    audit=root/result['audit_dir']
    assert (audit/'manifest-before.json').read_bytes()==old
    assert (audit/'campaign-before.json').read_bytes()==ledger_before
    assert (audit/'manifest-after.json').read_bytes()==out.read_bytes()
    assert (audit/'campaign-after.json').read_bytes()==(root/'campaign.json').read_bytes()
    assert load(audit/'migration.json')['status']=='committed'
    assert migrate(fixture)==result


def test_migration_rejects_tampered_prior_smoke_binding(fixture):
    manifest,root,out,fresh,rows=fixture
    (root/rows[0]['id']/'native.mp4').write_bytes(b'not old movie')
    with pytest.raises(ValueError,match='unverified recording|raw binding'):
        migrate(fixture)
    assert not out.exists() and load(root/'campaign.json')['manifest_sha256']==file_hash(manifest)


def test_migration_cannot_reset_hardware_fault_cap(fixture):
    manifest,root,out,fresh,rows=fixture
    ledger=load(root/'campaign.json')
    for row in rows[4:6]:
        folder=root/row['id']/'retry-recovery';folder.mkdir(parents=True)
        proof=folder/'proof.json';save(proof,dict(status='clean-failed-capture'))
        ledger['capture_failures'][row['id']]=dict(proof_sha256=file_hash(proof),status='permanently withheld')
        ledger['recordings'][row['id']]='failed capture; recovered clean; permanently withheld'
    save(root/'campaign.json',ledger)
    with pytest.raises(ValueError,match='hardware fault cap'):
        migrate(fixture)
    assert not out.exists()


def test_migration_rejects_duplicate_seed_even_with_new_plan_id(fixture):
    manifest,root,out,fresh,rows=fixture
    plan=load(fresh[0]);plan['seed']=load(Path(rows[0]['plan']))['seed'];save(fresh[0],plan)
    with pytest.raises(ValueError,match='duplicate.*seed|duplicate plan seed'):
        migrate(fixture)
    assert not out.exists()


def test_migration_requires_explicit_new_timing_profile_and_two_new_ids(fixture):
    manifest,root,out,fresh,rows=fixture
    with pytest.raises(ValueError,match='asymmetric'):
        migration.migrate(manifest,root,out,plans=[Path(rows[4]['plan']),fresh[1]],new_smoke_cap=6,profile=sched.ASYMMETRIC_PROFILE)
    assert not out.exists()


def test_migration_checks_video_identity_even_if_family_name_changes(fixture):
    manifest,root,out,fresh,rows=fixture
    plan=load(fresh[0]);plan['split']='validation'
    for i,s in enumerate(plan['sequences']):
        if s['origin']=='human-derived':
            s['split']='validation';s['seed_family']='different-family-'+str(i)
    save(fresh[0],plan)
    with pytest.raises(ValueError,match='human source leaks'):
        migrate(fixture)
    assert not out.exists()
