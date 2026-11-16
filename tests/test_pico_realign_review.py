import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from trueskate_ai.model1.curved.capture import file_sha256

spec = importlib.util.spec_from_file_location('pico_realign_review',
    Path(__file__).resolve().parents[1]/'scripts/model1/pico_realign_review.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path):
    source=tmp_path/'old/run-00000';source.mkdir(parents=True)
    (source/'clip.mp4').write_bytes(b'unchanged original video bytes')
    pts=np.arange(120)/60
    meta=dict(recording='soak-2/segment-0037', source_start_frame=0,
              frame_times_s=pts.tolist(), strokes=[], clock_rate=1.,
              clip_sha256=file_sha256(source/'clip.mp4'))
    (source/'meta.json').write_text(json.dumps(meta))
    alignment=tmp_path/'fit';alignment.mkdir()
    report=dict(source='/evidence/soak-2/segment-0037.json',method='moving-trail-end-v2',
                drift=0.,fit=dict(ok=True),advance_ms=12.)
    (alignment/'alignment.json').write_text(json.dumps(report))
    states=np.zeros((120,2,3));states[20:30,0]=[1,.3,.4]
    np.savez(alignment/'labels.npz',states=states,video_s=pts)
    return source,alignment


def test_rebuild_changes_only_labels_and_keeps_original(tmp_path):
    source,alignment=fixture(tmp_path)
    old=(source/'meta.json').read_bytes()
    folder=module.rebuild(source,alignment,tmp_path/'new')
    assert (folder/'clip.mp4').read_bytes()==(source/'clip.mp4').read_bytes()
    assert (source/'meta.json').read_bytes()==old
    meta=json.loads((folder/'meta.json').read_text())
    assert len(meta['strokes'])==1 and meta['strokes'][0]['onset_s']==20/60
    assert meta['run_kind']=='pico-motion-review-only'
    with pytest.raises(FileExistsError):module.rebuild(source,alignment,tmp_path/'new')


@pytest.mark.parametrize('problem',['fit','source','timestamps'])
def test_rebuild_refuses_mismatch_before_creating_output(tmp_path,problem):
    source,alignment=fixture(tmp_path)
    path=alignment/'alignment.json';report=json.loads(path.read_text())
    if problem=='fit':report['fit']['ok']=False
    if problem=='source':report['source']='/evidence/soak-2/segment-9999.json'
    if problem=='timestamps':
        with np.load(alignment/'labels.npz') as data:states=data['states'].copy()
        np.savez(alignment/'labels.npz',states=states,video_s=np.arange(120)/30)
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):module.rebuild(source,alignment,tmp_path/'new')
    assert not (tmp_path/'new').exists()


def test_region_review_uses_complete_paths_and_refuses_unsupported_frames(tmp_path):
    from test_pico_corrected_pipeline import write_bundle
    from trueskate_ai.model1 import pico_clips as pc
    from trueskate_ai.collection import pico_timing as timing
    source,alignment=fixture(tmp_path)
    bundle=write_bundle(tmp_path/'bundle')
    with np.load(bundle/'labels/r.npz') as d:payload={k:d[k] for k in d.files}
    np.savez(alignment/'labels.npz',**payload)
    folder=module.rebuild(source,alignment,tmp_path/'valid')
    meta=json.loads((folder/'meta.json').read_text())
    expected=pc.clip_meta(payload['states'],payload['video_s'],0,recording='test',source=pc.source_labels(alignment/'labels.npz')[0])
    assert meta['strokes'][0]['command_points']==expected['strokes'][0]['command_points']
    assert meta['frame_states']==payload['states'][:120,0].tolist()
    mapping=json.loads(str(payload['alignment_json']))
    mapping['regions'][0].update(board_start_s=.05,video_start_s=.05)
    replacement=timing.mapped_payload(payload['source_board_s'],payload['source_states'],payload['source_contacts'],
        payload['video_s'],mapping,spatial_evidence=None)
    payload.update(replacement);np.savez(alignment/'labels.npz',**payload)
    with pytest.raises(ValueError,match='unsupported timing'):
        module.rebuild(source,alignment,tmp_path/'unsupported')
