"""Synthetic campaign contracts; no research holdout or real device used."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_trick_model1 import meta_for, logits_for, Synthetic
from trueskate_ai.model1.trick import dataset, training
from trueskate_ai.model1.trick.campaign import (Benchmark, Ledger, PARKS, sessions, admit_quota, size_corpus)
from trueskate_ai.model1.trick.decoder import decode
from trueskate_ai.model1.trick.model import TrickModel, initialize_endpoints, loss_function
from trueskate_ai.model1.trick.ownership import lease, device_resource
from trueskate_ai.research.short_delivery.diagnostic import patterns, requests, bind, analyze
from trueskate_ai.research.short_delivery.native_analysis import measure, read_batches


def test_heads_start_from_trained_position_and_receive_gradients():
    torch.set_num_threads(1)
    legacy, endpoint = TrickModel(4), TrickModel(4, endpoints=True)
    initialize_endpoints(endpoint, legacy.state_dict())
    for key, value in legacy.position.state_dict().items():
        assert torch.equal(endpoint.down_position.state_dict()[key], value)
        assert torch.equal(endpoint.up_position.state_dict()[key], value)
    batch = {k: torch.as_tensor(v)[None] for k, v in dataset.targets(meta_for()).items()}
    pred = endpoint(torch.rand(1, 120, 3, 16, 8), batch['times'])
    assert torch.equal(pred['down_xy'], pred['xy'])
    loss_function(pred, batch).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in endpoint.parameters())


def test_endpoint_targets_are_commanded_ends_at_event_gaussians():
    meta = meta_for()
    labels = dataset.targets(meta)
    for event, frame, index in (('down', 30, 0), ('up', 35, -1)):
        np.testing.assert_allclose(labels[event+'_xy'][frame], meta['strokes'][0]['command_points'][index])
        # Neighbouring non-contact frame still supervises the same commanded endpoint.
        np.testing.assert_array_equal(labels[event+'_xy'][frame-1], labels[event+'_xy'][frame])


def test_endpoint_decoder_consumes_refined_heads_and_rejects_unsafe():
    meta = meta_for()
    signals, labels = logits_for(meta)
    kwargs = {k: labels[k] for k in ('down_xy','up_xy')}
    base = decode(labels['xy'], *(signals[k] for k in ('contact','down','up')), labels['times'], **kwargs)
    moved = dict(kwargs, up_xy=kwargs['up_xy']+np.array([.01, 0]))
    predicted = decode(labels['xy'], *(signals[k] for k in ('contact','down','up')), labels['times'], **moved)
    assert predicted[0]['points'][-1][0] == pytest.approx(base[0]['points'][-1][0]+.01)
    unsafe = dict(kwargs, up_xy=np.zeros_like(kwargs['up_xy']))
    failed = decode(labels['xy'], *(signals[k] for k in ('contact','down','up')), labels['times'], **unsafe)
    assert not failed[0]['compiler_valid'] and failed[0]['compiler_failure']


def test_endpoint_resume_restores_optimizer_rng_and_accumulation(tmp_path):
    torch.set_num_threads(1)
    initial = tmp_path/'initial.pt'
    torch.save(dict(model=TrickModel(4).state_dict()), initial)
    recipe = training.Recipe(epochs=2, batch_size=1, accumulation=2, base_channels=4, endpoints=True, lr=3e-4)
    data = Synthetic()
    for folder, partial in (('full', None), ('resume', 1)):
        training.fit(data, data, tmp_path/folder, recipe=recipe, identity={}, initialize=initial,
                     stop_after_epochs=partial)
    training.fit(data, data, tmp_path/'resume', recipe=recipe, identity={}, initialize=initial, resume=True)
    a, b = [torch.load(tmp_path/folder/'epoch-002.pt', weights_only=False) for folder in ('full','resume')]
    assert all(torch.equal(a['model'][k], b['model'][k]) for k in a['model'])
    assert training.load_model(tmp_path/'full/epoch-002.pt').endpoints
    bad = dict(a, config=dict(a['config'], target_semantics='human-finger'))
    torch.save(bad, tmp_path/'bad.pt')
    with pytest.raises(ValueError, match='command'):
        training.load_model(tmp_path/'bad.pt')
    old = dict(a, config=dict(recipe=dict(base_channels=4)), model=TrickModel(4).state_dict())
    torch.save(old, tmp_path/'legacy.pt')
    assert not training.load_model(tmp_path/'legacy.pt').endpoints


def test_historical_pico_checkpoint_keeps_its_independent_endpoint_head(tmp_path):
    from trueskate_ai.model1.trick.model import PicoModel

    pico = PicoModel(base_channels=4)
    payload = dict(config=dict(target_version="complete-source-v1", recipe=dict(base_channels=4)),
                   model=pico.state_dict())
    path = tmp_path/"legacy-pico.pt"
    torch.save(payload, path)
    restored = training.load_model(path)
    video = torch.zeros((1, 6, 3, 16, 8))
    times = torch.arange(6)[None] / 60
    with torch.no_grad():
        prediction = restored(video, times)
        assert torch.equal(prediction["endpoints"], pico(video, times)["endpoints"])
    assert prediction["endpoints"].shape == (1, 6, 4)
    assert "down_xy" not in prediction and "up_xy" not in prediction


def test_campaign_reservations_survive_failure_and_prevent_overcommit(tmp_path):
    path = tmp_path/'costs.json'
    first, second = Ledger(path), Ledger(path)
    first.reserve('build1', 'benchmark', 1.)
    with pytest.raises(ValueError, match='budget'):
        second.reserve('build2', 'benchmark', .6)
    with pytest.raises(ValueError, match='already'):
        second.reserve('build1', 'benchmark', .1)
    first.settle('build1', .2, receipt='final metered usage including failed work')
    second.reserve('build2', 'benchmark', 1.3)
    assert json.loads(path.read_text())['model2_reserved_usd'] == 7


def test_equal_quota_sessions_and_duplicate_isolation():
    plan = sessions(2000)
    assert len(plan) == 200
    for park in PARKS:
        for phone in ('iPhone_XR','iPhone_XR2'):
            cell = [s for s in plan if s['park'] == park and s['device'] == phone]
            assert {split: sum(s['quota'] for s in cell if s['split'] == split)
                    for split in ('train','validation','test')} == dict(train=140, validation=30, test=30)
    rows = [dict(s, realization_id=s['session']+str(i)) for s in plan for i in range(s['quota'])]
    assert admit_quota(rows, plan)['ready']
    assert not admit_quota(rows[:-1], plan)['ready']
    bad = next(r for r in rows if r['split']=='validation')
    bad['realization_id'] = rows[0]['realization_id']
    with pytest.raises(ValueError, match='leaks'):
        admit_quota(rows, plan)


def test_sizing_accounts_for_ram_rig_and_all_sixty_epochs():
    b = Benchmark(.01, .1, .2, 1., 30., 120*128*288*3, 1)
    result = size_corpus(b, usable_clips_per_phone_s=.1)
    assert result['feasible'] and result['clips'] % 200 == 0
    assert result['forecast_usd'] <= 15 and result['host_bytes'] <= .8*64*2**30
    assert not size_corpus(b, remaining_phone_s=(10,28800), usable_clips_per_phone_s=.1)['feasible']
    assert not size_corpus(b, remaining_main_usd=.01, usable_clips_per_phone_s=.1)['feasible']
    with pytest.raises(ValueError):
        size_corpus(b, usable_clips_per_phone_s=float('nan'))


def test_parent_lease_two_phones_and_cleanup_never_removes_new_owner(tmp_path):
    parent = tmp_path/'rig'
    with lease(parent, owner='campaign') as token:
        with device_resource(parent, token, 'iPhone_XR'), device_resource(parent, token, 'iPhone_XR2'):
            with pytest.raises(FileExistsError):
                with device_resource(parent, token, 'iPhone_XR'): pass
        with pytest.raises(ValueError, match='owned'):
            with device_resource(parent, 'intruder', 'iPhone_XR'): pass
        parent.write_text(json.dumps(dict(token='new owner')))
    assert parent.exists()


def test_diagnostic_pattern_support_and_clock_binding():
    paths = patterns()
    assert len(paths) == 20 and len(requests()) == 220
    assert not next(p for p in paths if p['id']=='pop-25')['training_contract']
    assert not next(p for p in paths if p['id']=='flick-800')['training_contract']
    assert next(p for p in paths if p['id']=='pop-75')['training_contract']
    receipts = []
    batches = {}
    for i, ref in enumerate((True, False, True)):
        start = 100+i
        receipts.append(dict(reference=ref, block=0, host_start_epoch_s=start,
                             host_start_monotonic_s=start,host_return_monotonic_s=start+.5,
                             host_return_epoch_s=start+.5, wda=dict(
                                 request_entered=dict(epoch_s=start+10,monotonic_s=start+10),
                                 request_finished=dict(epoch_s=start+10.4,monotonic_s=start+10.4),
                                 ios_completion_callback=dict(monotonic_s=start+10.3),
                                 submitted_to_ios=dict(epoch_s=start+10.1,monotonic_s=start+10.1))))
        batches[i] = dict(events=[dict(kind='T',phase='B',ts=start+10.1)])
    bound = bind(receipts, dict(epoch=0, uptime=0), batches)
    assert bound[1]['direct_submission_epoch_s'] is None
    receipts[0]['wda']['request_entered']['epoch_s']-=.355
    receipts[0]['wda']['request_finished']['epoch_s']-=.355
    assert bind(receipts,dict(epoch=999999,uptime=0),batches)[1]['native_begin_timestamp_s']==bound[1]['native_begin_timestamp_s']
    assert bind(receipts,dict(epoch=999999,uptime=0),batches)[1]['direct_submission_epoch_s'] is None
    with pytest.raises(ValueError, match='missing/extra'):
        bind(receipts, dict(epoch=0,uptime=0), dict(list(batches.items())[:-1]))


def test_sparse_hold_native_coalescing_and_cancellation():
    path = next(p for p in patterns() if p['id']=='catch-520')
    x,y = np.asarray(path['gesture']['command_points'][0])*[414,896]
    events = [dict(kind='T',phase=phase,ts=t,now=t+.003,x=x,y=y,tid=1)
              for phase,t in (('B',10),('E',10.52))]
    events.append(dict(events[0],kind='C'))
    result = measure(events,path)
    assert result['unique_touch_samples'] == 2 and result['coalesced_rows'] == 1
    assert result['delivered_duration_ms'] == pytest.approx(520)
    events[1]['phase']='C'
    with pytest.raises(ValueError, match='uncancelled'):
        measure(events,path)


def test_teacher_stitching_cache_and_legacy_default(tmp_path):
    from trueskate_ai.model2.scene import labelling as teacher
    values = dict(xy=np.ones((120,2))*.5, contact=np.full(120,-6.),down=np.full(120,-6.),up=np.full(120,-6.),
                  down_xy=np.ones((120,2))*.4,up_xy=np.ones((120,2))*.6)
    joined = teacher.join_windows([(0,values),(60,values)],180)
    assert joined['down_xy'].shape == (180,2)
    assert set(teacher._validate_signals(dict(times=np.arange(180)/60, **joined))) >= {'down_xy','up_xy'}
    source = tmp_path/'video'; source.write_bytes(b'video')
    a = SimpleNamespace(checkpoint_identity='old', model=TrickModel(4))
    b = SimpleNamespace(checkpoint_identity='new', model=TrickModel(4,endpoints=True))
    assert teacher.InferenceCache.key_for(source,a)[0] != teacher.InferenceCache.key_for(source,b)[0]
    with pytest.raises(ValueError,match='epoch 46'):
        teacher._validate_checkpoint(dict(schema='model1_trick_v1',epoch=1,config=dict(identity={})))
    values['contact'][30:36]=6; values['down'][30]=6; values['up'][35]=6
    legacy = teacher.decode_recording(dict(times=np.arange(120)/60, **{k:values[k] for k in teacher.SIGNALS}))
    new = teacher.decode_recording(dict(times=np.arange(120)/60, **values))
    assert new[0]['points'][0] == pytest.approx([.4,.4])
    assert new[0]['points'][-1] == pytest.approx([.6,.6])
    assert legacy[0]['points'][0] != new[0]['points'][0]


def test_video_diagnostic_lifecycle_sends_twenty_and_cleans_owned_session(tmp_path, monkeypatch):
    from dataclasses import dataclass
    from trueskate_ai.research.short_delivery import video
    from trueskate_ai.collection import wda_action_timing as wt, xctest_capture as xc
    from trueskate_ai.sim import device as devices
    clock = SimpleNamespace(value=0.)
    def sleep(seconds): clock.value += seconds
    monkeypatch.setattr(video, 'time', SimpleNamespace(monotonic=lambda:clock.value, time=lambda:clock.value+1000,sleep=sleep))
    monkeypatch.setattr(video, 'deadline_sleep', sleep)
    monkeypatch.setattr(video.live,'require_rig',lambda:None)
    monkeypatch.setattr(video.live,'attachments_clear',lambda *a:None)
    monkeypatch.setattr(video.subprocess,'check_output',lambda *a,**k:'state = running')
    monkeypatch.setattr(video.shutil,'disk_usage',lambda *a:SimpleNamespace(free=20*2**30))
    cfg = next(d for d in devices.DEVICES if d['name']=='iPhone_XR')
    monkeypatch.setenv(cfg['env_key'],'synthetic')
    state = dict(connected=False,closed=False,recorded=False,sent=0)
    def http(url):
        if url.endswith('/appium/sessions'): return dict(value=[dict(id='ours')] if state['connected'] else [])
        if url.endswith('/status'): return dict(sessionId='wda' if state['connected'] else None)
        if url.endswith('/wda/video'): return dict(value=None)
        if url.endswith('/wda/activeAppInfo'): return dict(value=dict(bundleId=devices.BUNDLE_ID))
        return dict(value=dict(build_revision='synthetic',schema_version=1,enabled=False))
    monkeypatch.setattr(wt,'_http_json',http)
    class Session:
        def __init__(self,*a,**k):
            self.driver=SimpleNamespace(capabilities=dict(udid='synthetic'),session_id='ours',execute=lambda *a: {})
        def connect(self): state['connected']=True
        def disconnect(self): state.update(connected=False,closed=True)
    monkeypatch.setattr(devices,'DeviceSession',Session)
    class Timing:
        def __init__(self,*a,**k): self.active=False
        def start(self): self.active=True
        def stop(self): self.active=False; return {}
    monkeypatch.setattr(wt,'WDAActionTimingCapture',Timing)
    monkeypatch.setattr(wt,'validate_action_timing_report',lambda *a,**k:None)
    @dataclass
    class Result:
        saved: bool = True
    class Recorder:
        def __init__(self,*a,**k): pass
        def start(self): state['recorded']=True
        def stop_and_save(self,*a): state['recorded']=False; return Result()
    monkeypatch.setattr(xc,'XCTestScreenRecorder',Recorder)
    class Response:
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def read(self): return b'{}'
    def submit(*a,**k): state['sent']+=1; return Response()
    monkeypatch.setattr(video.urllib.request,'urlopen',submit)
    parent=tmp_path/'rig'
    with lease(parent,owner='test') as token:
        video.capture(tmp_path/'capture',device='iPhone_XR',parent=parent,token=token,
                      env_file=tmp_path/'missing.env',ready_note='operator in Inbound')
    assert state['sent']==20 and state['closed'] and not state['recorded']
    assert json.loads((tmp_path/'capture/execution.json').read_text())['failures']==[]


def test_campaign_sampler_has_requested_mixture_and_legal_fast_commands():
    from trueskate_ai.model1.trick.campaign import sample_campaign_run
    from trueskate_ai.model1.trick.contract import Gesture
    counts={}
    for i in range(80):
        run=sample_campaign_run(i)
        counts[run['kind']]=counts.get(run['kind'],0)+1
        assert run==sample_campaign_run(i)
        for value in run['strokes']:
            gesture=Gesture.from_dict(value)
            if run['kind']=='isolated_fast':
                assert gesture.family in ('pop','flick') and gesture.times_ms[-1]<=200
    assert counts==dict(kickflip_shaped=40,isolated_fast=20,mixed=20)


def test_freeze_campaign_preserves_assigned_whole_sessions_and_reports_shortfall(tmp_path,monkeypatch):
    from trueskate_ai.model1.trick import campaign
    root=tmp_path/'corpus';root.mkdir()
    plan=[dict(s,root=s['session']) for s in campaign.sessions(2000)]
    rows=[]
    for s in plan:
        for i in range(s['quota']):
            folder=root/s['root']/str(i);folder.mkdir(parents=True)
            identity=s['session']+str(i)
            (folder/'meta.json').write_text(json.dumps(dict(strokes=[dict(payload_sha256=identity)])))
            rows.append(dict(id=identity,root=s['root'],recording='m0001',sample_dir=str(folder.relative_to(root)),
                             park=s['park'],device=s['device'],strokes=1,run=len(rows)))
    assignment=tmp_path/'sessions.json';assignment.write_text(json.dumps(dict(total=2000,sessions=plan)))
    monkeypatch.setattr(dataset,'clip_rows',lambda *a:(rows,[]))
    manifest=campaign.freeze_campaign(root,assignment,tmp_path/'manifest.json')
    assert manifest['counts']['validation']['clips']==300
    assert all(len({r['split'] for r in manifest['samples'] if r['root']==s['root']})==1 for s in plan)
    monkeypatch.setattr(dataset,'clip_rows',lambda *a:(rows[:-1],[]))
    with pytest.raises(ValueError,match='shortfall'):
        campaign.freeze_campaign(root,assignment,tmp_path/'incomplete.json')
    assert not (tmp_path/'incomplete.json').exists()
    assert not json.loads((tmp_path/'incomplete.quotas.json').read_text())['ready']


def test_rig_budget_unknown_attempts_remain_charged(tmp_path):
    from trueskate_ai.model1.trick.campaign import RigLedger
    rig=RigLedger(tmp_path/'rig.json')
    rig.reserve('unknown','iPhone_XR',28000)
    with pytest.raises(ValueError,match='eight'):
        rig.reserve('too-much','iPhone_XR',1000)
    rig.reserve('other-phone','iPhone_XR2',1000)
    rig.settle('unknown',60,receipt='recorded active time including retrieval')
    rig.reserve('retry','iPhone_XR',1000)


def test_new_selection_keeps_legacy_default_and_exposes_only_new_test_once(tmp_path,monkeypatch):
    from trueskate_ai.model1.trick import selection
    old=tmp_path/'legacy.pt';new=tmp_path/'candidate.pt'
    torch.save(dict(model={}),old)
    torch.save(dict(config=dict(identity=dict(bundle='new-bundle')),model={}),new)
    monkeypatch.setattr(selection,'load_bundle',lambda _: (dict(sha256='new-bundle'),dict(campaign_total=2000)))
    opened=[]
    def data(bundle,split,*,campaign_only):
        assert campaign_only is True
        opened.append(split)
        return SimpleNamespace(rows=[dict(park=p) for p in PARKS])
    monkeypatch.setattr(selection,'TrickDataset',data)
    old_score=dict({'equal_park_pass_0.02':.35},timing_pass=.99,count_accuracy=.98,endpoint_bias=dict(pop=.02,flick=.01))
    new_score=dict({'equal_park_pass_0.02':.42},timing_pass=.99,count_accuracy=.97,endpoint_bias=dict(pop=.01,flick=.005))
    monkeypatch.setattr(selection,'load_model',lambda path,**k:Path(path).name)
    monkeypatch.setattr(selection,'evaluate',lambda model,*a,**k:dict(summary=old_score if model==old.name else new_score))
    result=selection.compare(tmp_path/'bundle',tmp_path/'out',legacy=old,candidate=new)
    assert result['decision']['adopt'] and opened==['validation']
    assert torch.load(tmp_path/'out/validated-teacher.pt',weights_only=False)['validated_teacher']
    def consume():
        assert (tmp_path/'out/new-test-exposure.json').exists() and opened==['validation']
    selection.test_selected_once(tmp_path/'bundle',tmp_path/'out',on_exposure=consume)
    assert opened==['validation','test']
    with pytest.raises(FileExistsError):selection.test_selected_once(tmp_path/'bundle',tmp_path/'out')


def test_stream_packing_keeps_unconfirmed_arrays_and_resumes_after_upload(tmp_path,monkeypatch):
    from trueskate_ai.model1.trick import stream_bundle as stream
    from trueskate_ai.model1.curved.contract import digest
    calls=[]
    def pack(root,out,row,size):
        calls.append(row['id'])
        frame='frames/'+row['id']+'.npz';meta='meta/'+row['id']+'.json'
        (out/frame).write_bytes(row['id'].encode());(out/meta).write_text('{}')
        return dict(frames=frame,meta=meta,frames_sha256=file_sha256(out/frame))
    from trueskate_ai.model1.curved.capture import file_sha256
    monkeypatch.setattr(stream,'_pack_one',pack)
    rows=[dict(id=str(i),meta_sha256='meta'+str(i),media_sha256='video'+str(i),
               root='session',recording='m0001',run=i,split='train') for i in range(3)]
    out=tmp_path/'packed';uploaded={}
    def fail(paths):raise RuntimeError('interrupted upload')
    with pytest.raises(RuntimeError):stream.pack_rows(rows,tmp_path,out,upload=fail,chunk=2)
    assert (out/'frames/0.npz').exists() and not (out/'packing.json').exists()
    def upload(paths):
        for p in paths:uploaded[str(p.relative_to(out))]=p.read_bytes()
    stream.pack_rows(rows,tmp_path,out,upload=upload,chunk=2)
    assert not list((out/'frames').iterdir()) and len(uploaded)==6
    before=len(calls);stream.pack_rows(rows,tmp_path,out,upload=upload)
    assert len(calls)==before
    manifest=dict(kind=dataset.KIND,samples=rows);manifest['sha256']=digest(manifest)
    index=stream.finish(manifest,out,upload=upload)
    assert len(index['files'])==3 and 'bundle.json' in uploaded
    with pytest.raises(ValueError,match='changed'):
        stream.pack_rows([dict(rows[0],meta_sha256='different')],tmp_path,out,upload=upload)


def test_bounded_encoding_preserves_native_frames_and_exact_encoded_bytes(tmp_path):
    from trueskate_ai.model1.trick.admission import encode_clips
    from trueskate_ai.model1.curved.capture import file_sha256,probe_pts
    import subprocess
    original=tmp_path/'source.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=s=32x64:r=60','-frames:v','180',
                    '-c:v','libx264','-threads','1',str(original)],check=True)
    whole=[(i,tmp_path/f'whole-{i}.mp4') for i in range(6)]
    bounded=[(i,tmp_path/f'bounded-{i}.mp4') for i in range(6)]
    encode_clips(original,whole,max_outputs=6);encode_clips(original,bounded,max_outputs=2)
    for (_,a),(_,b) in zip(whole,bounded):
        assert file_sha256(a)==file_sha256(b)
        assert len(probe_pts(a,recording=False))==120


def test_endpoint_teacher_labels_use_validation_chosen_fit_tolerance():
    from trueskate_ai.model2.scene import labelling
    from trueskate_ai.model1.trick.decoder import ENDPOINT_FIT_TOLERANCE, FIT_TOLERANCE
    times = np.arange(120)/60
    xy = np.tile([.5, .5], (120, 1)); xy[30:36, 0] = .3 + .04*np.arange(6)
    xy[30:36, 1] = .5 + .015*np.array([0, 1, -1, 1, -1, 0])  # wiggle between the two tolerances
    signals = dict(times=times, xy=xy, contact=np.full(120, -6.), down=np.full(120, -6.), up=np.full(120, -6.))
    signals['contact'][30:36] = 6; signals['down'][30] = 6; signals['up'][35] = 6
    legacy = labelling.decode_recording(signals)
    new = labelling.decode_recording(dict(signals, down_xy=xy, up_xy=xy))
    assert FIT_TOLERANCE < legacy[0]['fit_residual'] <= ENDPOINT_FIT_TOLERANCE
    assert 'model1_four_segment_fit_inadequate' in legacy[0]['flags']
    assert not any(f.startswith('compiler_invalid') or f == 'model1_four_segment_fit_inadequate' for f in new[0]['flags'])


def test_workshop_extension_sessions_follow_the_base_layout_with_unique_runs():
    from trueskate_ai.model1.trick.campaign import extension_sessions, sessions
    base = sessions(2600)
    extra = extension_sessions('The Workshop', len(base))
    assert len(extra) == 40 and {s['park'] for s in extra} == {'The Workshop'}
    assert [sum(s['split'] == split for s in extra) for split in ('train', 'validation', 'test')] == [28, 6, 6]
    assert extra[0]['session'] == 'p5-d0-train-00' and extra[0]['first_run'] == 2000000 + 200*10001
    assert len({s['first_run'] for s in extra}) == 40
    with pytest.raises(ValueError):
        extension_sessions('Macba', 200)


def test_fine_tuning_an_endpoint_teacher_keeps_its_trained_endpoint_heads():
    torch.manual_seed(0)
    teacher = TrickModel(8, endpoints=True)
    for parameter in teacher.parameters():
        parameter.data.normal_()
    student = TrickModel(8, endpoints=True)
    initialize_endpoints(student, teacher.state_dict())
    for key, value in teacher.state_dict().items():
        assert torch.equal(student.state_dict()[key], value), key
