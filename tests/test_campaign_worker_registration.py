from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import campaign_worker_registration as worker
import run_timed_pico_campaign as campaign
import run_timed_pico_capture_ahead as ahead
from collect_timed_pico_capture import save,load,file_hash
from trueskate_ai.collection.skateboards import PARKS


@pytest.fixture
def pending(tmp_path):
    root=tmp_path/'run';root.mkdir();manifest=tmp_path/'manifest.json';manifest.write_text('{}')
    folder=root/'next';folder.mkdir();save(folder/'capture.json',dict(status='captured'))
    save(folder/'clock-evidence.json',dict(status='passed'));save(folder/'labels.json',{})
    plan=tmp_path/'plan.json';save(plan,dict(timing_profile=campaign.CONTINUOUS_PROFILE))
    entry=dict(id='next',park=PARKS[0],skateboard=1,plan=str(plan),park_reference='ref')
    reservation=dict(id='next',park=PARKS[0],skateboard=1,reserved_clips=20)
    state=dict(manifest_sha256=file_hash(manifest),recordings={'next':'awaiting ordered independent admission'},
        pending_exports=[reservation],clips_per_recording=4,continuous_clips_per_recording=12,
        continuous_overlap_selection=dict(strides=[60,30,15],cap=20,historical_ids=[]),
        selected_only_pack=True,frame_transform='pyav-area-rgb24-128x288-v1')
    save(root/'campaign.json',state)
    return manifest,root,folder,entry,state,reservation


def test_worker_registers_exact_reservation_then_main_only_checks_bundle(pending,monkeypatch):
    manifest,root,folder,entry,state,reservation=pending
    called=[];checks=[]
    admission=dict(schema='pico-timed-capture-admission-v1',id='next',status='admitted',
        episodes=[[i*15,120] for i in range(12)],episode_selection=dict(profile='native-overlap-stride-v1',stride_frames=15))
    def register(raw,e,**opts):
        called.append(opts)
        assert opts['remaining']==20 and opts['clips_per_recording']==20 and opts['overlap_strides']==[60,30,15]
        assert opts['selected_only_pack'] and not opts['smoke']
        save(raw/'admission.json',admission)
        return admission
    monkeypatch.setattr(campaign,'register',register)
    checked=dict(material={'raw_sha':'exact'})
    monkeypatch.setattr(worker,'snapshot',lambda *a:checked)
    monkeypatch.setattr(worker,'code_identity',lambda:{'code':'same'})
    monkeypatch.setattr(worker,'verify_bundle_identity',lambda *a:checks.append('bundle'))
    monkeypatch.setattr(worker,'write',lambda *a,**kw:checks.append('memo'))
    before=(root/'campaign.json').read_bytes()
    assert ahead.ready(folder) and not ahead.ready(folder,require_pack=True)
    row=worker.pack_reserved(manifest,root,entry,state,reservation)
    assert row['status']=='admitted' and len(called)==1 and ahead.ready(folder,require_pack=True)
    assert (root/'campaign.json').read_bytes()==before
    assert worker.consume(manifest,root,folder,entry,state,remaining=20,cap=20)==admission
    assert checks==['bundle','memo'] and len(called)==1
    with pytest.raises(ValueError,match='residual'):worker.consume(manifest,root,folder,entry,state,remaining=11,cap=20)
    checked['material']={'raw_sha':'changed'}
    with pytest.raises(ValueError,match='changed'):worker.consume(manifest,root,folder,entry,state,remaining=20,cap=20)


def test_worker_defers_partially_reserved_later_same_cell(pending,monkeypatch):
    manifest,root,folder,entry,state,reservation=pending
    reservation['reserved_clips']=5
    state['pending_exports'].insert(0,dict(id='earlier',park=PARKS[0],skateboard=1,reserved_clips=15))
    monkeypatch.setattr(campaign,'register',lambda *a,**kw:pytest.fail('must defer unstable partial cell reservation'))
    monkeypatch.setattr(worker,'code_identity',lambda:{'code':'same'})
    row=worker.pack_reserved(manifest,root,entry,state,reservation)
    assert row['status']=='defer-to-main'
    assert worker.consume(manifest,root,folder,entry,state,remaining=8,cap=20) is None


def test_completed_worker_receipt_code_update_falls_back_to_full_ordinary_check(pending,monkeypatch):
    manifest,root,folder,entry,state,reservation=pending
    receipt=dict(schema='pico-timed-capture-admission-v1',id='next',status='admitted',episodes=[[0,120]])
    monkeypatch.setattr(worker,'code_identity',lambda:{'code':'old'})
    def register(raw,*a,**kw):
        save(raw/'admission.json',receipt);return receipt
    monkeypatch.setattr(campaign,'register',register)
    monkeypatch.setattr(worker,'snapshot',lambda *a:dict(material={'raw':'exact'}))
    worker.pack_reserved(manifest,root,entry,state,reservation)
    monkeypatch.setattr(worker,'code_identity',lambda:{'code':'new'})
    monkeypatch.setattr(worker,'verify_bundle_identity',lambda *a:pytest.fail('stale memo must fall back to ordinary register'))
    assert worker.consume(manifest,root,folder,entry,state,remaining=20,cap=20) is None
    assert load(folder/'admission.json')==receipt


def test_worker_registration_relocates_without_redecode_when_packing_is_same(pending,monkeypatch,tmp_path):
    manifest,root,folder,entry,state,reservation=pending
    old_root=tmp_path/'old-release';old_module=old_root/'scripts'/'ops'/Path(worker.__file__).name
    old_module.parent.mkdir(parents=True)
    old_source=Path(worker.__file__).read_text().replace('    marker=folder/RECEIPT\n','    previous_consumer = True\n    marker=folder/RECEIPT\n')
    old_module.write_text(old_source)
    new_identity=dict(profile='admission-semantic-v1',release_root='/new-release',files={},witness_code={})
    old_identity=dict(new_identity,release_root=str(old_root))
    receipt=dict(schema='pico-timed-capture-admission-v1',id='next',status='admitted',episodes=[[0,120]])
    def register(raw,*a,**kw):
        save(raw/'admission.json',receipt);return receipt
    monkeypatch.setattr(campaign,'register',register)
    monkeypatch.setattr(worker,'snapshot',lambda *a:dict(material={'raw':'exact'}))
    monkeypatch.setattr(worker,'code_identity',lambda:old_identity)
    row=worker.pack_reserved(manifest,root,entry,state,reservation)
    row['worker_module_sha256']=file_hash(old_module);save(folder/worker.RECEIPT,row)
    monkeypatch.setattr(worker,'code_identity',lambda:new_identity)
    checks=[]
    monkeypatch.setattr(worker,'verify_bundle_identity',lambda *a:checks.append('bundle'))
    monkeypatch.setattr(worker,'write',lambda *a,**kw:checks.append('memo'))
    assert worker.consume(manifest,root,folder,entry,state,remaining=20,cap=20)==receipt
    assert checks==['bundle','memo']
    old_module.write_text(old_source.replace('amount=reservation[\'reserved_clips\'];opts=options(state,entry,amount)','amount=1;opts=options(state,entry,amount)'))
    row['worker_module_sha256']=file_hash(old_module);save(folder/worker.RECEIPT,row)
    assert worker.consume(manifest,root,folder,entry,state,remaining=20,cap=20) is None


def test_receipt_survives_only_a_recorded_manifest_migration(pending,monkeypatch):
    manifest,root,folder,entry,state,reservation=pending
    admission=dict(schema='pico-timed-capture-admission-v1',id='next',status='admitted',episodes=[[0,120]])
    def register(raw,e,**opts):
        save(raw/'admission.json',admission);return admission
    monkeypatch.setattr(campaign,'register',register)
    monkeypatch.setattr(worker,'snapshot',lambda *a:dict(material={'raw_sha':'exact'}))
    monkeypatch.setattr(worker,'code_identity',lambda:{'code':'same'})
    monkeypatch.setattr(worker,'verify_bundle_identity',lambda *a:None)
    monkeypatch.setattr(worker,'write',lambda *a,**kw:None)
    worker.pack_reserved(manifest,root,entry,state,reservation)
    old=file_hash(manifest);manifest.write_text('{"replanned": true}');new=file_hash(manifest)
    state=dict(state,manifest_sha256=new)
    with pytest.raises(ValueError,match='differs'):worker.consume(manifest,root,folder,entry,state,remaining=20,cap=20)
    state['manifest_migrations']=[dict(old_manifest_sha256=old,new_manifest_sha256=new)]
    assert worker.consume(manifest,root,folder,entry,state,remaining=20,cap=20)==admission
    with pytest.raises(ValueError,match='differs'):
        worker.consume(manifest,root,folder,dict(entry,skateboard=2),state,remaining=20,cap=20)


def test_dense_cap_is_judged_against_the_entry_own_profile(pending,tmp_path):
    """A 42 s overlap cap of 18-20 equals a scaled 95 s/100 s dense cap. Only the
    entry's own profile decides, so 42 s receipts keep main's options."""
    from trueskate_ai.collection.pico_training_schedule import LONG_CONTINUOUS_PROFILES
    manifest,root,folder,entry,state,reservation=pending
    assert campaign.recording_clip_cap(state,entry)==20 and 20 in campaign.all_dense_caps()
    assert 'repeat_short_windows' not in worker.options(state,entry,5)
    dense=dict(state);dense.pop('continuous_overlap_selection')
    assert worker.options(dense,entry,5)['repeat_short_windows'] is True  # 42 s cap 12
    for profile in LONG_CONTINUOUS_PROFILES:
        plan=tmp_path/f'{profile}.json';save(plan,dict(timing_profile=profile))
        long=dict(entry,plan=str(plan))
        cap=campaign.recording_clip_cap(dense,long)
        assert campaign.entry_dense_cap(cap,long) and worker.options(dense,long,5)['repeat_short_windows'] is True
        overlap=campaign.recording_clip_cap(state,long)
        assert not campaign.entry_dense_cap(overlap,long) and 'repeat_short_windows' not in worker.options(state,long,5)
