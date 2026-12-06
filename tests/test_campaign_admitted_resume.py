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


def test_bootstrap_reuses_exact_committed_admission_without_redecoding(tmp_path,monkeypatch):
    from trueskate_ai.model1 import timed_dataset
    import numpy as np
    root=tmp_path/'campaign';root.mkdir();folder=root/'recording';folder.mkdir()
    source=tmp_path/'source.json';save(source,dict(split='train',trajectory_version=timed.VERSION))
    entry=dict(id='recording',plan=str(source),park='Inbound',skateboard=0)
    labels=dict(source=dict(video_sha256='a'*64,receipts_sha256='b'*64,clock_evidence_sha256='c'*64))
    receipt=dict(schema='pico-timed-capture-admission-v1',status='admitted',id='recording',episodes=[[0,120]],
                 bundle_digest='d'*64,**labels['source'])
    save(folder/'admission.json',receipt);save(folder/'labels.json',labels);save(folder/'native_pts.json',[0,.02])
    raw=dict(zip(('admission.json','labels.json'),(file_hash(folder/'admission.json'),file_hash(folder/'labels.json'))))
    checked=dict(material=dict(source_plan_sha256=file_hash(source),raw_sha256=raw))
    monkeypatch.setattr(memo,'snapshot',lambda *a:checked)
    packed=dict(id='recording',group='recording',split='train',park='Inbound',skateboard=0,episodes=[[0,120]])
    monkeypatch.setattr(timed_dataset,'load_bundle',lambda *a:('d'*64,[(packed,None,np.array([0,20_000]),labels)]))
    writes=[];monkeypatch.setattr(memo,'write',lambda *a,**kw:writes.append(kw['checked']))
    audit=root/'migrations'/'actual';audit.mkdir(parents=True)
    attempts={'recording':dict(status='admitted',source_plan_sha256=file_hash(source),admission_sha256=raw['admission.json'],
                                source_sha256={'labels.json':raw['labels.json']})}
    save(audit/'old-attempts.json',attempts);save(audit/'manifest-before.json',{});save(audit/'manifest-after.json',{'new':True})
    save(audit/'campaign-before.json',dict(recordings={'recording':'admitted'}));save(audit/'campaign-after.json',{})
    row=dict(insertion_mode='continuous-before-unused-v1',audit_dir=str(audit.relative_to(root)),
        old_attempts_sha256=file_hash(audit/'old-attempts.json'),old_manifest_sha256=file_hash(audit/'manifest-before.json'),
        new_manifest_sha256=file_hash(audit/'manifest-after.json'))
    save(audit/'migration.json',dict(status='committed',migration=row,ledger_before_sha256=file_hash(audit/'campaign-before.json'),
         ledger_after_sha256=file_hash(audit/'campaign-after.json')))
    state=dict(recordings={'recording':'admitted'},manifest_migrations=[row])
    assert memo.bootstrap(root,folder,entry,state,remaining=1,cap=4)==receipt and writes==[checked]
    assert memo.bootstrap(root,folder,entry,dict(state,recordings={}),remaining=1,cap=4) is None
    checked['material']['raw_sha256']['labels.json']='e'*64
    with pytest.raises(ValueError,match='raw binding differs'):
        memo.bootstrap(root,folder,entry,state,remaining=1,cap=4)


def test_bootstrap_any_terminal_admitted_row_exact_current_bundle_not_pending(tmp_path,monkeypatch):
    from trueskate_ai.model1 import timed_dataset
    import numpy as np
    root=tmp_path/'campaign';root.mkdir();folder=root/'newer';folder.mkdir()
    source=tmp_path/'plan.json';save(source,dict(split='train',trajectory_version=timed.VERSION))
    entry=dict(id='newer',plan=str(source),park='Inbound',skateboard=0)
    labels=dict(source=dict(video_sha256='a'*64,receipts_sha256='b'*64,clock_evidence_sha256='c'*64))
    receipt=dict(schema='pico-timed-capture-admission-v1',status='admitted',id='newer',episodes=[[0,120]],
                 bundle_digest='d'*64,**labels['source'])
    save(folder/'admission.json',receipt);save(folder/'labels.json',labels);save(folder/'native_pts.json',[0,.02])
    checked=dict(material=dict(raw_sha256={'admission.json':file_hash(folder/'admission.json')},source_plan_sha256=file_hash(source)))
    checked_calls=[];writes=[]
    monkeypatch.setattr(memo,'snapshot',lambda *a:checked_calls.append(True) or checked)
    packed=dict(id='newer',group='newer',split='train',park='Inbound',skateboard=0,episodes=[[0,120]])
    monkeypatch.setattr(timed_dataset,'load_bundle',lambda *a:('d'*64,[(packed,None,np.array([0,20_000]),labels)]))
    monkeypatch.setattr(memo,'write',lambda *a,**kw:writes.append(kw['checked']))
    for disposition in ('awaiting ordered independent admission','no admitted episodes',None):
        assert memo.bootstrap(root,folder,entry,dict(recordings={'newer':disposition}),remaining=1,cap=4) is None
    assert not checked_calls
    state=dict(recordings={'newer':'admitted'})
    assert memo.bootstrap(root,folder,entry,state,remaining=1,cap=4)==receipt
    assert checked_calls==[True] and writes==[checked]
    monkeypatch.setattr(timed_dataset,'load_bundle',lambda *a:('e'*64,[(packed,None,np.array([0,20_000]),labels)]))
    with pytest.raises(ValueError,match='immutable bundle differs'):
        memo.bootstrap(root,folder,entry,state,remaining=1,cap=4)


def test_legacy_relocated_release_reuses_only_identical_offline_admission(tmp_path):
    import copy
    from xr2_timed_paths.frame_witness import cadence
    from xr2_timed_paths import workshop_bookends
    archived=tmp_path/'release-previous'
    paths=memo._code_paths();current_root=paths['campaign_admitted_resume.py'].parents[2]
    old_files={}
    for name,src in paths.items():
        dst=archived/src.relative_to(current_root);dst.parent.mkdir(parents=True,exist_ok=True)
        data=src.read_text()
        if name=='run_timed_pico_campaign.py':data=data.replace('def run(args):','def run(args):\n    previous_scheduler = True')
        if name=='campaign_admitted_resume.py':data=data.replace('def code_identity():','def code_identity():\n    previous_cache = True')
        dst.write_text(data);old_files[str(dst)]=file_hash(dst)
    old_witness=copy.deepcopy(cadence._diagnostic_code_identity())
    old_bookends=archived/Path(workshop_bookends.__file__).resolve().relative_to(current_root)
    old_bookends.parent.mkdir(parents=True,exist_ok=True)
    old_bookends.write_text(Path(workshop_bookends.__file__).read_text().replace('def activate(self, app):','def activate(self, app):\n        previous_foreground_timeout = 3'))
    old_witness['sources'][workshop_bookends.__name__]=file_hash(old_bookends)
    saved=dict(files=old_files,witness_code=old_witness)
    assert memo.code_matches(saved)
    # A new receipt can also relocate without accessing its old release.
    assert memo.code_matches(dict(memo.code_identity(),release_root='/not-present'))
    old_runner=archived/paths['run_timed_pico_campaign.py'].relative_to(current_root)
    original=old_runner.read_text()
    old_runner.write_text(original.replace('capture = load(out/\'capture.json\')','capture = {}',1))
    assert not memo.code_matches(saved)  # archived source tampered
    saved['files'][str(old_runner)]=file_hash(old_runner)
    assert not memo.code_matches(saved)  # relevant logic genuinely changed
    old_runner.write_text(original);saved['files'][str(old_runner)]=file_hash(old_runner)
    old_bookends.write_text(old_bookends.read_text().replace('def lifecycle_windows(path, run):','def lifecycle_windows(path, run):\n    previous_label_semantics = True'))
    saved['witness_code']['sources'][workshop_bookends.__name__]=file_hash(old_bookends)
    assert not memo.code_matches(saved)
