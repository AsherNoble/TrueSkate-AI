"""Only a verified fresh V4 transfer can short-circuit a provably impossible phase."""
from pathlib import Path
import shutil
import sys
from uuid import UUID, uuid4

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/ops'))
from test_prime_source_binding import prepare_first
from test_xr2_cadence_raw_witness import (
    LENGTH, OPENING, display_trace, independent_touch_fixture, save,
)
from test_deferred_label_worker import fixture
import collect_timed_pico_capture as acquisition
import deferred_label_worker as worker
import finalize_deferred_native as native
import run_timed_pico_campaign as campaign
from xr2_timed_paths import export_game_labels as export
from xr2_timed_paths.frame_witness import cadence, cadence_pixels


def prepared(tmp_path, *, impossible=False, bt709=False):
    folder = tmp_path/'stock'
    prepare_first(folder, bt709)
    uid = cadence.load(folder/'recording.json')['uuid']
    if impossible:
        # The movie gaps are 3 and 5 refreshes. These evenly spaced 2-refresh
        # physical holds cannot give even one equal-length match.
        steps = np.ones(LENGTH-1, dtype=int)
        steps[[OPENING+20, OPENING+38, OPENING+56]] = 2
        other = tmp_path/'trace'
        other.mkdir()
        display_trace(other, uid, np.r_[0, np.cumsum(steps)])
        shutil.copytree(other/'switch-instruments', folder/'switch-instruments', dirs_exist_ok=True)
    pts = cadence.load(folder/'native_pts.json')
    save(folder/'native-clock.json', dict(pts=[round(t*60) for t in pts], time_base='1/60'))
    names = ['phone.jsonl','recording.json',cadence.MANIFEST,'marker-bookends.json']
    names.extend(str(p.relative_to(folder)) for p in (folder/'switch-instruments').iterdir())
    save(folder/native.RAW, dict(raw_sha256={k:cadence.digest(folder/k) for k in names}))
    transfer = dict(schema=native.SCHEMA, recording_uuid=uid,
                    raw_acquisition_sha256=cadence.digest(folder/native.RAW),
                    capture=cadence.load(folder/'capture.json'),
                    evidence={k:cadence.digest(folder/k) for k in
                              ('native-clock.json','native_pts.json','export.json')})
    save(folder/native.FINAL, transfer)
    return folder, transfer


@pytest.mark.parametrize('bt709',[False,True])
def test_impossible_alignment_rejected_with_and_without_precheck(tmp_path,monkeypatch,bt709):
    folder, transfer = prepared(tmp_path, impossible=True, bt709=bt709)
    with pytest.raises(ValueError, match='absolute|alignment|phase'):
        cadence.verify_stock(folder,5000)
    def no_second_pass(*args, **kwargs):
        pytest.fail('an impossible phase requires no second pixel pass')
    monkeypatch.setattr(cadence,'read_cadence_movie',no_second_pass)
    with pytest.raises(ValueError, match='impossible from saved frame times'):
        cadence.verify_stock(folder,5000,fresh_transfer=transfer)


@pytest.mark.parametrize('bt709',[False,True])
def test_possible_alignment_preserves_the_entire_proof(tmp_path,bt709):
    folder, transfer = prepared(tmp_path, bt709=bt709)
    expected = cadence.verify_stock(folder,5000)
    assert cadence.verify_stock(folder,5000,fresh_transfer=transfer) == expected


@pytest.mark.parametrize('mismatch',[
    'wrong-schema','wrong-owner','transfer','source-receipt','movie-pts','native-clock','missing-display',
    'late-log','late-timestamps','late-trace','unexpected-parser-error',
])
def test_uncertain_or_changing_sources_fall_back(tmp_path,monkeypatch,mismatch):
    folder, transfer = prepared(tmp_path, impossible=True)
    uid = UUID(transfer['recording_uuid'])
    stamp = cadence._decode_source_stamp(folder)
    def bound():
        return cadence._phase_ruled_out(folder,uid,stamp,transfer)
    assert bound()
    if mismatch in ('wrong-schema','wrong-owner'):
        transfer.update({'schema':'unknown'} if mismatch=='wrong-schema' else {'recording_uuid':str(uuid4())})
        save(folder/native.FINAL,transfer)
    elif mismatch=='transfer':
        save(folder/native.FINAL,{})
    elif mismatch=='source-receipt':
        save(folder/native.RAW,{})
    elif mismatch=='movie-pts':
        save(folder/'native_pts.json',[])
    elif mismatch=='native-clock':
        save(folder/'native-clock.json',{})
    elif mismatch=='missing-display':
        (folder/'switch-instruments'/'display.ktrace').unlink()
    else:
        def changed(*args):
            if mismatch=='unexpected-parser-error':
                raise RuntimeError('unrecognized trace')
            name={'late-log':'phone.jsonl','late-timestamps':'native_pts.json',
                  'late-trace':'switch-instruments/display.ktrace'}[mismatch]
            with (folder/name).open('ab') as stream:
                stream.write(b' ')
            return True
        monkeypatch.setattr(cadence_pixels,'phase_impossible',changed)
    assert not bound()


@pytest.mark.parametrize('enabled,verified',[(True,True),(False,True),(True,False)])
def test_worker_binds_publication_to_verified_transfer(tmp_path,monkeypatch,enabled,verified):
    manifest, root, _, receiver, _ = fixture(tmp_path)
    identity = worker.file_hash(manifest)
    chosen = worker.choose_work(manifest,root,worker.manifest_rows(manifest),identity,24,pack_pending=True)
    transfer = {'verified':True} if verified else None
    monkeypatch.setenv('TRUESKATE_V4_EARLY_PHASE_CHECK',str(int(enabled)))
    monkeypatch.setattr(campaign,'matching_receivers',lambda *args:[receiver])
    calls = []
    def verify(folder):
        calls.append('verify')
        return transfer
    def publish(folder,first,time_us,xy,other,**kwargs):
        calls.append('publish')
        assert (first,time_us,xy,other)==(receiver,5000,.02,[])
        assert kwargs == ({'fresh_transfer':transfer} if enabled and verified else {})
        save(folder/'clock-evidence.json',dict(status='withheld'))
        return {'status':'withheld'}
    worker.finish_choice(manifest,root,identity,chosen,[receiver],
                         verify_final=verify,publish_fn=publish,pack_fn=None)
    assert calls==['verify','publish']


@pytest.mark.parametrize('v4,existing',[(True,False),(True,True),(False,False)])
def test_early_refusal_is_for_fresh_v4_publication_only(tmp_path,monkeypatch,v4,existing):
    folder, transfer = prepared(tmp_path,impossible=True)
    receiver = independent_touch_fixture(folder,monkeypatch)
    if v4:
        plan = cadence.load(folder/'plan.json')
        plan['timing_profile']='continuous-155s-stock-v1'
        save(folder/'plan.json',plan)
        # Use a short synthetic clip, leaving the real schedule checks to their own suite.
        monkeypatch.setattr(acquisition,'verify_plan',lambda p: p==plan or pytest.fail('wrong plan'))
    if existing:
        assert export.publish(folder,receiver,5000,.02)['status']=='withheld'
    proof = export.publish(folder,receiver,5000,.02,fresh_transfer=transfer)
    assert proof['status']=='withheld'
    assert ('impossible from saved frame times' in proof['reason']) == (v4 and not existing)
    assert not (folder/'labels.json').exists()
    with pytest.raises(ValueError,match='withheld'):
        export.verify_export(folder)


@pytest.mark.parametrize('concurrent',['clock-evidence.json','labels.json','admission.json','worker-registration.json'])
def test_concurrent_publication_is_never_overwritten(tmp_path,monkeypatch,concurrent):
    def writer(folder,*args,**kwargs):
        assert kwargs['fresh_transfer']
        save(folder/concurrent,dict(untouched=True))
        return {'status':'withheld'},None
    monkeypatch.setattr(export,'compute',writer)
    with pytest.raises(ValueError,match='appeared during fresh publication'):
        export.publish(tmp_path,tmp_path,5000,.02,fresh_transfer={'verified':True})
    assert cadence.load(tmp_path/concurrent)=={'untouched':True}
