from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import reclassify_idle_navigation_predispatch as correction
import run_timed_pico_capture_ahead as ahead
from collect_timed_pico_capture import save,load,file_hash
from trueskate_ai.collection.skateboards import PARKS


def test_current_production_propagates_exact_idle_navigation_flag():
    assert set(correction.prove_fixed_propagation(PARKS[1]))=={'stock_capture.py','probe_xr2_frame_witness.py'}


def test_reclassifies_only_exact_clean_false_negative_preserving_hardware_cap(tmp_path,monkeypatch):
    root=tmp_path/'run';root.mkdir();manifest=tmp_path/'manifest.json'
    profile=tmp_path/'profile';profile.write_text('profile');qual=tmp_path/'qualification';qual.write_text('qualified')
    source=tmp_path/'source.json';source.write_text('{}');ref=tmp_path/'ref.png';ref.write_bytes(b'park')
    rows=[dict(id=n,park=PARKS[1],skateboard=0,plan=str(source),park_reference=str(ref)) for n in ('software1','software2','hardware1','hardware2')]
    save(manifest,dict(recordings=rows))
    state=dict(manifest_sha256=file_hash(manifest),recordings={},capture_failures={},retry_clean_faults=2)
    identities={}
    for row in rows:
        rid=row['id'];folder=root/rid;folder.mkdir();prelude=folder/'cadence-prelude';prelude.mkdir()
        (prelude/'before-dispatch-rejected-1.png').write_bytes(b'screen')
        (folder/'park-reference.png').write_bytes(b'park');(folder/'skateboard-reference.png').write_bytes(b'board')
        save(folder/'scene.json',dict(park=dict(id=PARKS[1],idle_navigation_allowed=True,reference_sha256=file_hash(ref)),
            skateboard=dict(id=0,reference_sha256=file_hash(folder/'skateboard-reference.png'))))
        events=folder/'events.jsonl';events.write_text(
            '{"event":"pre-switch-push-begin"}\n'
            '{"event":"prelude-dispatch-scene","verified":false,"error":"menu or editor visible","screenshot":"before-dispatch-rejected-1.png"}\n'
            '{"event":"stopped","error":"settled stock scene did not match before the motion dispatch deadline"}\n')
        identity=dict(recording_uuid='known',scene_sha256=file_hash(folder/'scene.json'),events_sha256=file_hash(events),idle_navigation_allowed=True)
        identities[rid]=identity
        recovery=folder/'retry-recovery';recovery.mkdir();save(recovery/'proof.json',dict(status='clean-failed-capture',**identity))
        if rid.startswith('software'):
            state['recordings'][rid]=correction.DISPOSITION
            state['capture_failures'][rid]=dict(proof_sha256=file_hash(recovery/'proof.json'))
    save(root/'campaign.json',state)
    old=load(root/'campaign.json')
    monkeypatch.setattr(correction,'failed_capture_evidence',lambda folder,*a:identities[folder.name])
    monkeypatch.setattr(correction,'verify_gameplay',lambda _: (_ for _ in ()).throw(ValueError(correction.REJECTION)))
    monkeypatch.setattr(correction,'validate_scene',lambda *a,**kw:dict(positive=True))
    monkeypatch.setattr(correction,'prove_fixed_propagation',lambda _:dict(fixed='exact'))
    assert ahead.consecutive_fault_cap(root,rows,state)
    result=correction.classify(manifest,root,['software1','software2'],profile,qual)
    assert result['software_faults']==['software1','software2']
    updated=load(root/'campaign.json')
    assert updated['capture_failures']==old['capture_failures'] and updated['recordings']==old['recordings']
    assert updated['retry_clean_faults']==2
    assert not ahead.consecutive_fault_cap(root,rows,updated)
    for rid in ('hardware1','hardware2'):
        updated['capture_failures'][rid]=dict(proof_sha256=file_hash(root/rid/'retry-recovery'/'proof.json'))
        updated['recordings'][rid]=correction.DISPOSITION
        assert ahead.consecutive_fault_cap(root,rows,updated)==(rid=='hardware2')
    image=root/'software1'/'cadence-prelude'/'before-dispatch-rejected-1.png';image.write_bytes(b'changed')
    with pytest.raises(ValueError,match='source evidence changed'):correction.validated_software_faults(root,updated)


def test_geometry_reclassification_requires_exact_archived_negative_current_full_positive_and_no_motion(tmp_path,monkeypatch):
    import inspect
    import json
    root=tmp_path/'run';root.mkdir();manifest=tmp_path/'manifest.json'
    profile=tmp_path/'profile';profile.write_text('profile');qual=tmp_path/'qualification';qual.write_text('qualified')
    source=tmp_path/'source.json';source.write_text('{}');ref=tmp_path/'ref.png';ref.write_bytes(b'park')
    row=dict(id='geometry',park=PARKS[1],skateboard=0,plan=str(source),park_reference=str(ref))
    save(manifest,dict(recordings=[row]))
    folder=root/row['id'];folder.mkdir();prelude=folder/'cadence-prelude';prelude.mkdir()
    (folder/'park-reference.png').write_bytes(b'park');(folder/'skateboard-reference.png').write_bytes(b'board')
    save(folder/'scene.json',dict(park=dict(id=PARKS[1],idle_navigation_allowed=True,reference_sha256=file_hash(ref)),
        skateboard=dict(id=0,reference_sha256=file_hash(folder/'skateboard-reference.png'))))
    records=[dict(event='pre-switch-push-begin')]
    for name in ('rejected-1.png','rejected-2.png'):
        (prelude/name).write_bytes(b'screen');records.append(dict(event='prelude-dispatch-scene',verified=False,error=correction.GEOMETRY_REJECTION,screenshot=name))
    records.append(dict(event='stopped',error=correction.ERROR))
    events=folder/'events.jsonl';events.write_text(''.join(json.dumps(e)+'\n' for e in records))
    prior=root/'prior';prior.mkdir();save(prior/'raw-acquisition.json',{});save(prior/'native-finalization.json',{})
    identity=dict(recording_uuid='known',scene_sha256=file_hash(folder/'scene.json'),events_sha256=file_hash(events),
                  idle_navigation_allowed=True,deferred_predecessor=dict(folder='prior',raw_sha256=file_hash(prior/'raw-acquisition.json'),
                  finalization_sha256=file_hash(prior/'native-finalization.json')))
    recovery=folder/'retry-recovery';recovery.mkdir();save(recovery/'proof.json',dict(status='clean-failed-capture',**identity))
    state=dict(manifest_sha256=file_hash(manifest),recordings={'geometry':correction.DISPOSITION},
               capture_failures={'geometry':dict(proof_sha256=file_hash(recovery/'proof.json'))},retry_clean_faults=2)
    save(root/'campaign.json',state)
    archive=tmp_path/'collect_pico_gestures.py'
    archive.write_text(inspect.getsource(correction.verify_gameplay)+'\n\ndef verify_workshop(image, reference, *, closed_door=False, allow_idle_navigation=False):\n    raise ValueError("Workshop scenery unverified")\n')
    def repro(*args,**kwargs):
        assert kwargs==dict(rig_owner='owner',attachment_directory='tmp/Attachments')
        return identity
    monkeypatch.setattr(correction,'failed_capture_evidence',repro)
    monkeypatch.setattr(correction,'prove_fixed_propagation',lambda _:dict(fixed='exact'))
    options=dict(archived_scene_matcher=archive,archived_scene_matcher_sha256=file_hash(archive),rig_owner='owner',attachment_directory='tmp/Attachments')
    monkeypatch.setattr(correction,'validate_scene',lambda *a,**kw:dict(park=dict(scenery_translation=dict(correlations=[.95,.96,.97,.89]))))
    with pytest.raises(ValueError,match='four strong'):correction.classify(manifest,root,['geometry'],profile,qual,**options)
    assert load(root/'campaign.json')==state
    monkeypatch.setattr(correction,'validate_scene',lambda *a,**kw:dict(park=dict(scenery_translation=dict(correlations=[.95,.96,.97,.90]))))
    save(prelude/'push-intent.json',{})
    with pytest.raises(ValueError,match='without gameplay dispatch'):correction.classify(manifest,root,['geometry'],profile,qual,**options)
    (prelude/'push-intent.json').unlink()
    result=correction.classify(manifest,root,['geometry'],profile,qual,**options)
    assert result['software_faults']==['geometry']
    updated=load(root/'campaign.json');assert updated['capture_failures']==state['capture_failures'] and updated['retry_clean_faults']==2
    receipt=root/updated['software_predispatch_failures']['geometry']['receipt']
    audit=load(receipt);assert audit['schema']==correction.GEOMETRY_SCHEMA and len(audit['material']['corrected_scene'])==2
    assert correction.validated_software_faults(root,updated)=={'geometry'}
    (receipt.parent/'archived-scene-matcher.py').write_bytes(b'different')
    with pytest.raises(ValueError,match='archived scenery matcher'):correction.validated_software_faults(root,updated)
