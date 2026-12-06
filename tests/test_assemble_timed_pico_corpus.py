import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts/ops"))
import assemble_timed_pico_corpus as corpus
from trueskate_ai.model1.timed_contacts import SCHEMA
from trueskate_ai.model1.timed_dataset import BUNDLE_SCHEMA, TimedWindows, file_hash, load_bundle


def write(path, value):
    path.write_text(json.dumps(value))


def campaign(root, split, lengths):
    name = "unit-"+split
    folder = root/name
    saved = folder/"admitted-bundle"
    saved.mkdir(parents=True)
    pts = np.arange(sum(lengths))/60
    episodes, contacts = [], []
    start = 0
    for i,n in enumerate(lengths):
        episodes.append([start,n])
        down = round(pts[start+4]*1e6)
        contacts.append(dict(track=0, gesture_id=f"g{i}", down_us=down, up_us=down+30_000,
                             samples=[[down,.4,.5]], lift_xy=[.4,.5]))
        start += n
    sequences = [
        dict(sequence_id="human", origin="human-derived", source_split=split, seed_family=split,
             video_sha256=split, gesture_ids=["g0","not-in-admitted-window"]),
        dict(sequence_id="random", origin="procedural",gesture_ids=[c["gesture_id"] for c in contacts[1:]])]
    plan = dict(split=split,sequences=sequences)
    write(folder/"plan.json",plan)
    write(folder/"capture.json",dict(status="captured",split=split))
    raw = dict(kind="pico-usb-completion", admission="passed", park="Workshop", deck="deck",
               video_sha256=("1" if split=="train" else "2")*64, receipts_sha256="3"*64, clock_evidence_sha256="4"*64)
    labels = dict(schema=SCHEMA,timebase="native-video-us",source=raw,tracks_known=[True]*3,roles_known=[True,False],
                  contacts=contacts,valid_intervals_us=[[0,int(pts[-1]*1e6)+2000]])
    write(saved/"labels.json",labels)
    write(folder/"labels.json",labels)
    write(folder/"native_pts.json",pts.tolist())
    np.save(saved/"pts.npy",pts)
    images = np.lib.format.open_memmap(saved/"frames.npy",mode="w+",dtype=np.uint8,shape=(len(pts),288,128,3))
    images[0,0,0,0]=1 if split=="train" else 2
    del images
    row = dict(id=name,group=name,split=split,park="Workshop",deck="deck",episodes=episodes,
               frames="frames.npy",pts="pts.npy",labels="labels.json")
    write(saved/"bundle.json",dict(schema=BUNDLE_SCHEMA,recordings=[row]))
    identity,_ = load_bundle(saved/"bundle.json")
    write(folder/"admission.json",dict(schema="pico-timed-capture-admission-v1",status="admitted",id=name,
          episodes=episodes,labels_sha256=file_hash(folder/"labels.json"),bundle_digest=identity,
          **{k:raw[k] for k in ("video_sha256","receipts_sha256","clock_evidence_sha256")}))
    manifest = root/"manifest.json"
    write(manifest,dict(recordings=[dict(id=name,plan=str(folder/"plan.json"),park="Workshop",deck="deck")]))
    write(root/"campaign.json",dict(manifest_sha256=file_hash(manifest),recordings={name:"admitted"}))
    return manifest, root


def test_assembly_replays_evidence_and_loads_both_trainer_splits(tmp_path, monkeypatch):
    train=campaign(tmp_path/"a","train",[120,300,600])
    val=campaign(tmp_path/"b","validation",[120])
    # Synthetic source stand-ins at the physical validation boundary.
    monkeypatch.setattr(corpus,"read_campaign",lambda manifest:corpus.read(manifest)["recordings"])
    checked=[]
    def verify(folder):
        checked.append(folder.name)
        return corpus.read(folder/"labels.json")
    monkeypatch.setattr(corpus,"verify_export",verify)
    out=tmp_path/"combined"
    report=corpus.assemble([train,val],out)
    assert checked==["unit-train","unit-validation"]
    assert report["episodes"]=={120:2,300:1,600:1}
    assert report["sequences_with_admitted_contacts"]=={"human-derived":2,"procedural":1}
    assert report["fully_admitted_sequences"]=={"procedural":1}
    assert report["human_derived_fraction"]==pytest.approx(2/3)
    assert report["human_derived_fraction_by_split"]=={"train":.5,"validation":1.}
    assert report["contacts_by_observed_layout"]=={"track-0":4}
    identity,records=load_bundle(out/"bundle.json")
    assert identity==report["bundle_sha256"] and len(TimedWindows(records,"validation"))==1
    assert TimedWindows(records,"train")[0]["video"].shape[0]>=120
    with pytest.raises(ValueError,match="full corpus"):
        corpus.assemble([train,val],tmp_path/"full",full=True)
    # The final trainer checks the admitted bytes even when they share disk blocks.
    path=out/"unit-train"/"labels.json"
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError,match="member changed"):
        load_bundle(out/"bundle.json")


def test_all_campaign_families_checked_across_splits_even_if_pending(tmp_path,monkeypatch):
    monkeypatch.setattr(corpus,"read_campaign",lambda manifest:corpus.read(manifest)["recordings"])
    pairs=[]
    for split in ("train","validation"):
        root=tmp_path/split
        root.mkdir()
        write(root/"plan",dict(split=split,sequences=[dict(origin="human-derived",source_split=split,
                                                           seed_family=split,video_sha256="same original")]))
        manifest=root/"manifest"
        write(manifest,dict(recordings=[dict(id=split,plan=str(root/"plan"))]))
        write(root/"campaign.json",dict(manifest_sha256=file_hash(manifest),recordings={}))
        pairs.append((manifest,root))
    with pytest.raises(ValueError,match="family leaks"):
        corpus.collect(pairs)


def test_register_does_not_replace_changed_frame_receipt(tmp_path,monkeypatch):
    import run_timed_pico_campaign as runner
    from xr2_timed_paths import export_game_labels
    manifest,root=campaign(tmp_path/"cap","train",[120])
    entry,=corpus.read(manifest)["recordings"]
    folder = root/entry["id"]
    raw=corpus.read(folder/"labels.json")["source"]
    entry["park_reference"]=str(folder/"before.png")
    (folder/"before.png").write_bytes(b"fixture")
    ref=file_hash(folder/"before.png")
    write(folder/"scene.json",dict(park=dict(park="Workshop",screenshot_sha256=ref,reference_sha256=ref),
                                   deck=dict(id="deck")))
    write(folder/"capture.json",dict(status="captured",split="train"))
    write(folder/"export.json",dict(sha256=raw["video_sha256"]))
    write(folder/"cleanup.json",dict(remaining_uuids=[]))
    for k in ("preflight","postflight"):
        write(folder/f"clock-{k}.json",dict(summary=dict(status="passed")))
    write(folder/"clock-evidence.json",dict(schema="pico-independent-video-clock-v1",status="passed",
          receipts_sha256=raw["receipts_sha256"],video_sha256=raw["video_sha256"]))
    standins={"native.mp4":raw["video_sha256"],"receipts.json":raw["receipts_sha256"],
              "clock-evidence.json":raw["clock_evidence_sha256"]}
    monkeypatch.setattr(runner,"file_hash",lambda p:standins[p.name] if p.name in standins else file_hash(p))
    monkeypatch.setattr(export_game_labels,"verify_export",lambda folder:corpus.read(folder/"labels.json"))
    receipt=(folder/"admission.json").read_bytes()
    assert runner.register(folder,entry,smoke=False)["status"]=="admitted"
    # A single changed image still has valid shape and PTS but a different identity.
    frames=np.load(folder/"admitted-bundle"/"frames.npy",mmap_mode="r+")
    frames[0,0,0,0]+=1
    frames.flush()
    with pytest.raises(ValueError,match="original registered"):
        runner.register(folder,entry,smoke=False)
    assert (folder/"admission.json").read_bytes()==receipt


def test_exact_length_quotas_include_all_available_conditions(monkeypatch):
    monkeypatch.setattr(corpus,"TARGET",{120:3})
    runs={s:dict(row=dict(split=s,park="Workshop",deck="1",episodes=[[120*i,120] for i in range(5)]))
          for s in ("train","validation","test")}
    assert corpus.choose(runs)=={s:[[0,120]] for s in runs}


@pytest.mark.parametrize('leak',['none','family','video','recording','destination','missing-destination','missing-historical','missing-recording'])
def test_recursive_historical_source_partition_can_differ_but_real_split_is_disjoint(tmp_path,monkeypatch,leak):
    monkeypatch.setattr(corpus,'read_campaign',lambda m:corpus.read(m)['recordings'])
    pairs=[]
    for i,split in enumerate(('train','validation','test')):
        root=tmp_path/split;root.mkdir()
        seq=dict(origin='human-derived',source_split='train',split=split,
                 seed_family=f'family-{i}',video_sha256=f'video-{i}',
                 source_collection='one source library',source_recording=f'movie-{i}')
        if split=='test':
            if leak=='family':seq['seed_family']='family-0'
            if leak=='video':seq['video_sha256']='video-0'
            if leak=='recording':seq['source_recording']='movie-0'
            if leak=='destination':seq['split']='train'
            if leak=='missing-destination':del seq['split']
            if leak=='missing-historical':del seq['source_split']
            if leak=='missing-recording':del seq['source_recording']
        write(root/'plan',dict(split=split,reviewed_only=True,sequences=[seq]))
        manifest=root/'manifest';write(manifest,dict(recordings=[dict(id=split,plan=str(root/'plan'),skateboard=0)]))
        write(root/'campaign.json',dict(manifest_sha256=file_hash(manifest),recordings={}))
        pairs.append((manifest,root))
    if leak=='none':
        assert corpus.collect(pairs)==({},dict.fromkeys(('train','validation','test'),'pending capture'))
        assert corpus.read(tmp_path/'test'/'plan')['sequences'][0]['source_split']=='train'
    else:
        with pytest.raises(ValueError,match='family leaks|destination split|historical human|collection and recording'):
            corpus.collect(pairs)


def test_registered_compact_capture_binds_exact_original_plan_bytes(tmp_path,monkeypatch):
    from test_pico_training_schedule import parents
    from trueskate_ai.collection import pico_training_schedule as sched
    manifest,root=campaign(tmp_path/'cap','train',[120])
    entry,=corpus.read(manifest)['recordings']
    folder=root/entry['id']
    source=tmp_path/'original.json'
    original=sched.make_schedule(7,'train',parents(),human_percent=50,contact_profile='solo-board')
    write(source,original)
    entry['plan']=str(source)
    original=corpus.read(source)
    expected=corpus.capture_plan(source,cadence=True)
    assert expected['duration_ms']==42000 and original['duration_ms']==52000
    write(folder/'plan.json',expected)
    (folder/'source-plan.json').write_bytes(source.read_bytes())
    write(folder/'capture.json',dict(status='captured',frame_witness_source='game-display-cadence',split='train'))
    monkeypatch.setattr(corpus,'verify_export',lambda folder:corpus.read(folder/'labels.json'))
    checked=corpus.registered(folder,entry,original)
    assert checked['sequences']==expected['sequences']==original['sequences']
    (folder/'source-plan.json').write_bytes(source.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='compact timing source bytes differ'):
        corpus.registered(folder,entry,original)
    (folder/'source-plan.json').write_bytes(source.read_bytes())
    tampered=dict(expected,timing_parent_sha256='replaced')
    write(folder/'plan.json',tampered)
    with pytest.raises(ValueError,match='registration or source plan differs'):
        corpus.registered(folder,entry,original)


def test_assembly_requires_explicit_validated_composite_if_no_single_three_length_capture(tmp_path,monkeypatch):
    train=campaign(tmp_path/'train','train',[600,120])
    val=campaign(tmp_path/'val','validation',[300,120])
    monkeypatch.setattr(corpus,'read_campaign',lambda manifest:corpus.read(manifest)['recordings'])
    monkeypatch.setattr(corpus,'verify_export',lambda folder:corpus.read(folder/'labels.json'))
    with pytest.raises(ValueError,match='three-length smoke'):
        corpus.assemble([train,val],tmp_path/'bad')
    state=corpus.read(train[1]/'campaign.json')
    state['composite_smoke']={'recordings':[{'id':'unit-train'},{'id':'unit-validation'}]}
    write(train[1]/'campaign.json',state)
    import qualify_composite_pilot_smoke as composite
    checked=[]
    monkeypatch.setattr(composite,'validate_composite',lambda manifest,root,proof,**kw:checked.append(proof) or proof)
    result=corpus.assemble([train,val],tmp_path/'good')
    assert checked==[state['composite_smoke']] and result['episodes']=={600:1,300:1,120:2}


def test_mixed_physical_cadence_requires_bound_epoch_before_individual_registration(tmp_path,monkeypatch):
    from trueskate_ai.control import pico_timed_path as timed
    import physical_profile_epoch as epoch_module
    root=tmp_path/'capture';root.mkdir()
    manifest=root/'manifest.json'
    checked=[]
    recordings=[]
    for name,step in (('old',2000),('new',5000)):
        plan=root/f'{name}.json'
        write(plan,dict(sequences=[],split='train',trajectory_version=timed.trajectory_version(step),report_step_us=step))
        recordings.append(dict(id=name,plan=str(plan),skateboard=0))
    source=dict(recordings=recordings)
    state=dict(recordings=dict(old='admitted',new='admitted'))
    def set_files():
        write(manifest,source)
        state['manifest_sha256']=file_hash(manifest)
        write(root/'campaign.json',state)
    set_files()
    monkeypatch.setattr(corpus,'read_campaign',lambda m:corpus.read(m)['recordings'])
    monkeypatch.setattr(corpus,'registered',lambda folder,entry,plan:dict(row={},labels=dict(source=dict(video_sha256=entry['id']))))
    with pytest.raises(ValueError,match='independently qualified epoch'):
        corpus.collect([(manifest,root)],full=True)
    source['physical_epoch']={'schema':'epoch-fixture'}
    state['physical_epoch']={'descriptor':source['physical_epoch']}
    set_files()
    def verify(m,r,s):
        checked.append((m,r,s['physical_epoch']))
        return s['physical_epoch']
    monkeypatch.setattr(epoch_module,'validate_epoch',verify)
    admitted,pending=corpus.collect([(manifest,root)],full=True)
    assert set(admitted)=={'old','new'} and not pending
    assert checked==[(manifest,root,state['physical_epoch'])]
    def reject(*args):raise ValueError('invalid qualification')
    monkeypatch.setattr(epoch_module,'validate_epoch',reject)
    with pytest.raises(ValueError,match='invalid qualification'):
        corpus.collect([(manifest,root)],full=True)


def test_full_assembly_binds_the_same_carried_pilot_campaign(tmp_path,monkeypatch):
    import prior_pilot_smoke
    root=tmp_path/'capture'; root.mkdir()
    manifest=root/'manifest.json'; write(manifest,dict(recordings=[]))
    pilot=tmp_path/'pilot.json'; write(pilot,dict(recordings=[]))
    expected_root=tmp_path/'pilot'; expected_root.mkdir()
    proof=dict(pilot_manifest=str(pilot),pilot_root=str(expected_root))
    write(root/'campaign.json',dict(manifest_sha256=file_hash(manifest),prior_pilot_smoke=proof,recordings={}))
    write(expected_root/'campaign.json',dict(manifest_sha256=file_hash(pilot),recordings={}))
    monkeypatch.setattr(corpus,'read_campaign',lambda m:corpus.read(m)['recordings'])
    checked=[]
    monkeypatch.setattr(prior_pilot_smoke,'validate_binding',lambda m,p:checked.append((m,p)))
    with pytest.raises(ValueError,match='exact carried pilot'):
        corpus.collect([(manifest,root)],full=True)
    assert corpus.collect([(manifest,root),(pilot,expected_root)],full=True)==({}, {})
    assert checked==[(manifest,proof),(manifest,proof)]


def test_overlap_coverage_counts_clip_memberships_but_unique_contact_and_frames():
    pts=np.rint(np.arange(300)/60*1e6).astype(np.int64)
    row=dict(id='overlap',group='overlap',split='train',park='Workshop',deck='deck',
             episodes=[[0,120],[60,120],[120,120]],
             episode_selection={'profile':'native-overlap-stride-v1','stride_frames':60})
    events=[dict(track=0,gesture_id='g0',down_us=int(pts[78]),up_us=int(pts[90]),
                 samples=[[int(pts[78]),.4,.5]],lift_xy=[.4,.5]),
            dict(track=1,gesture_id='g1',down_us=int(pts[143]),up_us=int(pts[155]),
                 samples=[[int(pts[143]),.6,.7]],lift_xy=[.6,.7])]
    cap=dict(row=row,times=pts,labels={'contacts':events},sequences=[dict(sequence_id='p',origin='procedural',gesture_ids=['g0']),
                                                   dict(sequence_id='h',origin='human-derived',gesture_ids=['g1'])])
    result=corpus.coverage({'overlap':cap},{'overlap':row['episodes']})
    assert result['episodes']=={120:3}
    assert result['clip_native_frames']==360 and result['unique_native_frames']==240
    assert result['native_frame_reuse_factor']==1.5
    assert result['admitted_contacts_by_origin']=={'human-derived':1,'procedural':1}
    assert result['overlap_clip_counts_by_stride']=={'60':3}


def test_assembler_refuses_unbound_prospective_overlap_selection(tmp_path,monkeypatch):
    root=tmp_path/'capture';root.mkdir()
    plan=root/'plan.json';write(plan,dict(split='train',sequences=[]))
    manifest=root/'manifest.json';entry=dict(id='one',plan=str(plan))
    write(manifest,dict(recordings=[entry]))
    write(root/'campaign.json',dict(manifest_sha256=file_hash(manifest),recordings={'one':'admitted'}))
    monkeypatch.setattr(corpus,'read_campaign',lambda m:corpus.read(m)['recordings'])
    monkeypatch.setattr(corpus,'registered',lambda *a:dict(row=dict(episodes=[[0,120],[60,120]],
        episode_selection={'profile':'native-overlap-stride-v1','stride_frames':60}),labels={'source':{'video_sha256':'v'}}))
    with pytest.raises(ValueError,match='prospective campaign policy'):
        corpus.collect([(manifest,root)])
