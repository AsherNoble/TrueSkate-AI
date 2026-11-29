from pathlib import Path
import os
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import campaign_admitted_resume as memo
from collect_timed_pico_capture import file_hash,save
from trueskate_ai.control import pico_timed_path as timed


def test_fast_resume_only_exact_locally_unchanged_ordinary_registration(tmp_path,monkeypatch):
    root=tmp_path/'campaign';root.mkdir();folder=root/'recording';folder.mkdir()
    source=tmp_path/'source.json';save(source,dict(trajectory_version=timed.VERSION))
    park=tmp_path/'park.png';park.write_bytes(b'park')
    save(folder/'scene.json',dict(park=dict(reference_sha256=file_hash(park))))
    movie=folder/'native.mp4';movie.write_bytes(b'original movie')
    receipt=dict(schema='pico-timed-capture-admission-v1',status='admitted',id='recording',episodes=[[0,120],[120,300]])
    save(folder/'admission.json',receipt)
    for name in ('capture.json','receipts.json','clock-evidence.json','labels.json','cleanup.json','recording.json','plan.json','admitted-bundle/bundle.json'):
        file=folder/name;file.parent.mkdir(exist_ok=True);file.write_bytes(b'raw')

    entry=dict(id='recording',plan=str(source),park_reference=str(park))
    monkeypatch.setattr(memo,'code_identity',lambda:{'version':'same'})
    def material(*a,**kw):
        return dict(source_plan_sha256=file_hash(source),
            raw_sha256={str(p.relative_to(folder)):file_hash(p) for p in folder.rglob('*') if p.is_file()},receivers=[])
    monkeypatch.setattr(memo,'smoke_material',material)
    assert memo.read(root,folder,entry,remaining=2,cap=4) is None
    memo.write(root,folder,entry,receipt)
    assert memo.read(root,folder,entry,remaining=2,cap=4)==receipt
    assert memo.read(root,folder,entry,remaining=1,cap=4) is None
    assert memo.read(root,folder,dict(entry,id='other'),remaining=2,cap=4) is None
    before=movie.stat();movie.write_bytes(b'changed  movie')
    os.utime(movie,ns=(before.st_atime_ns,before.st_mtime_ns))
    assert movie.stat().st_size==before.st_size
    assert memo.read(root,folder,entry,remaining=2,cap=4) is None
    with pytest.raises(ValueError,match='ordinary positive'):
        memo.write(root,folder,entry,dict(receipt,status='withheld'))
