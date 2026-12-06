import json

import numpy as np

from trueskate_ai.policy.scene import intake


def test_incremental_import_preserves_old_rows_and_only_probes_missing_durations(tmp_path, monkeypatch):
    previous=[]
    for i,split in enumerate(('train','validation')):
        path=tmp_path/f'old-{i}.mp4'
        path.write_bytes(b'old'+bytes([i]))
        previous.append(dict(id=f'old-{i}',source_recording=f'old-{i}',video=str(path),
            origin='human',park='The Workshop',device='iPhone_11',trail_visible=True,split=split))
    previous[0]['duration_s']=2.
    manifest=tmp_path/'previous.json'
    manifest.write_text(json.dumps(dict(schema='scene_recordings_v1',recordings=previous)))
    incoming=tmp_path/'incoming'
    incoming.mkdir()
    source=incoming/'new.mp4'
    source.write_bytes(b'new video')
    probes=[]

    def timestamps(path):
        probes.append(str(path))
        # Nonzero PTS origin must not inflate duration.
        return np.array([10.,13.]) if str(path)==str(source) else np.array([5.,7.])

    monkeypatch.setattr(intake,'video_times',timestamps)
    out=tmp_path/'imported'
    result=intake.import_clips(incoming,out,previous=manifest)
    rows=json.loads(result.read_text())['recordings']
    assert rows[:2]==previous
    assert len(rows)==3
    assert (out/'clips/workshop-clip-0003.mp4').read_bytes()==source.read_bytes()
    assert probes==[str(source),previous[1]['video']]
    assert json.loads((out/'intake.json').read_text())['total_duration_s']==7.
