import json
import numpy as np
import pytest
from test_data import corpus
from trueskate_ai.policy.scene.data import recordings,build_dataset,EpisodeDataset,write_json
from trueskate_ai.policy.scene.boundaries import template,prepare_review,edit_partition,effective_episodes,required_review_recordings


def test_append_preserves_prior_split_and_ids(corpus,tmp_path):
    manifest,raw,review=corpus
    before=recordings(manifest)
    prior=tmp_path/'persisted.json';write_json(prior,dict(schema='scene_recordings_v1',recordings=before))
    addition=tmp_path/'new.json'
    # Same known clip is not duplicated by an incremental manifest.
    write_json(addition,dict(schema='scene_recordings_v1',recordings=[before[0]]))
    after=recordings(addition,prior)
    assert after==before
    changed={**before[0],'split':'train' if before[0]['split']=='validation' else 'validation'}
    write_json(addition,dict(schema='scene_recordings_v1',recordings=[changed]))
    with pytest.raises(ValueError,match='cannot change'):recordings(addition,prior)


def test_causal_wait_rows_masks_and_reviewed_regions(corpus,tmp_path):
    _,raw,review=corpus
    report=json.loads(review.read_text())
    report['gameplay_ranges']=[dict(recording=str(i),start_s=0,end_s=2.9,reviewer_provenance='human') for i in range(3)]
    write_json(review,report)
    result=build_dataset(raw,review,tmp_path/'session-data',session_data=True)
    assert result['schema']=='scene_dataset_v2'
    assert all(v['act'] and v['wait'] for v in result['action_counts'].values())
    for split in ('train','validation'):
        ds=EpisodeDataset(tmp_path/'session-data/dataset.json',split)
        for i,row in enumerate(ds.rows):
            item=ds[i]
            assert max(row['observation_times'])<row['decision_s']
            if row['kind']=='wait':
                assert not item['act'] and not item['gesture_mask'].any()
                assert not .8<=row['decision_s']<=2.
            else: assert item['act']


def test_no_wait_from_unknown_gameplay(corpus,tmp_path):
    _,raw,review=corpus
    with pytest.raises(ValueError,match='reviewed WAIT'):build_dataset(raw,review,tmp_path/'unknown',session_data=True)


def boundary_fixture(corpus):
    _,path,review=corpus;raw=json.loads(path.read_text())
    raw['gesture_files']={}
    for source in raw['recordings']:
        gestures=[dict(onset_s=t,release_s=t+.1,points=[[.5,.5],[.6,.6]],times_ms=[0,100],flags=[]) for t in (1.,1.4)]
        p=path.parent/f"gestures-{source['id']}.json";write_json(p,gestures);raw['gesture_files'][source['id']]=str(p)
        ep=next(e for e in raw['episodes'] if e['recording']==source['id']);ep['end_s']=1.5
    return raw,json.loads(review.read_text())


def test_partition_preserves_raw_reviews_and_no_gesture_cut(corpus):
    raw,prior=boundary_fixture(corpus)
    report=template(raw,prior);original=json.dumps(raw,sort_keys=True)
    assert report['prior_episodes']==prior['episodes']
    split=edit_partition(raw,report,'ep-0',split_s=1.2)
    assert len(split['episodes'])==4
    changed=[e for e in split['episodes'] if e['id'] not in {r['id'] for r in prior['episodes']}]
    assert len(changed)==2 and all(not r['verdict'] for r in changed)
    assert next(r for r in split['episodes'] if r['id']=='ep-1')['verdict']=='usable'
    with pytest.raises(ValueError,match='between complete'):edit_partition(raw,report,'ep-0',split_s=1.05)
    first=next(e for e in effective_episodes(raw,split['boundaries']) if e['recording']=='0')
    merged=edit_partition(raw,split,first['id'],merge=True)
    assert len(merged['episodes'])==3
    assert json.dumps(raw,sort_keys=True)==original
    broken=json.loads(json.dumps(report));broken['boundaries'][0]['groups']=[[0],[0,1]]
    with pytest.raises(ValueError,match='exactly once'):prepare_review(raw,broken)


def test_required_review_cannot_be_bypassed_and_provenance_retained(corpus):
    raw,prior=boundary_fixture(corpus)
    report=template(raw,prior)
    required=required_review_recordings(raw)
    assert len(required)==1
    effective,checked=prepare_review(raw,report)
    assert all(r['reviewer']=='human' for r in checked['episodes'])
    target=next(e['id'] for e in effective['episodes'] if e['recording'] in required)
    next(r for r in report['episodes'] if r['id']==target)['reviewer_provenance']='unchecked'
    with pytest.raises(ValueError,match='requires human'):prepare_review(raw,report)


def test_gated_training_reload_and_validation_gate_report(corpus,tmp_path):
    from trueskate_ai.policy.scene.training import fit
    from trueskate_ai.policy.scene.policy import load_checkpoint
    _,raw,review=corpus
    report=json.loads(review.read_text());report['gameplay_ranges']=[dict(recording=str(i),start_s=0,end_s=2.9,reviewer_provenance='human') for i in range(3)]
    write_json(review,report)
    build_dataset(raw,review,tmp_path/'data',session_data=True)
    history,diagnostics=fit(tmp_path/'data/dataset.json',tmp_path/'training',small=True,epochs=1,max_seconds=60,continuous_lr=3e-5)
    model,checkpoint=load_checkpoint(tmp_path/'training/best.pt')
    assert checkpoint['schema']=='scene_policy_v3'
    assert checkpoint['provenance']['continuous_lr']==3e-5
    assert 'validation_gate_confusion' in history[0]
    assert diagnostics['gate_confusion'] and diagnostics['act_validation_joint_nll']==diagnostics['joint_nll']['normal']


def test_v2_review_server_edits_then_exports_without_erasing_old_rows(corpus,tmp_path):
    import socket,threading,time
    from urllib.request import urlopen,Request
    from urllib.error import URLError,HTTPError
    from trueskate_ai.policy.scene.review import serve
    raw,prior=boundary_fixture(corpus)
    raw_path=tmp_path/'boundary-raw.json';write_json(raw_path,raw)
    prior_path=tmp_path/'prior.json';write_json(prior_path,prior)
    with socket.socket() as probe:probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    returns=[]
    thread=threading.Thread(target=lambda:returns.append(serve(raw_path,port=port,sidecar=prior_path)),daemon=True)
    thread.start();base=f'http://127.0.0.1:{port}'
    for _ in range(100):
        try:
            with urlopen(base+'/manifest') as res:manifest=json.load(res)
            break
        except URLError:time.sleep(.02)
    else:pytest.fail('server did not start')
    def post(path,body):
        with urlopen(Request(base+path,data=json.dumps(body).encode(),method='POST')) as res:return json.load(res)
    report=manifest['review']
    result=post('/boundaries',dict(review=report,episode='ep-0',split_s=1.2))
    updated=result['review']
    assert len(updated['episodes'])==4
    assert next(r for r in updated['episodes'] if r['id']=='ep-1')['verdict']=='usable'
    assert updated['prior_episodes']
    with pytest.raises(HTTPError):post('/export',updated)
    for row in updated['episodes']:row.update(verdict='usable',boundaries_checked=True,reviewer_provenance='human')
    exported=post('/export',updated)
    thread.join(timeout=3)
    assert not thread.is_alive()
    saved=json.loads(__import__('pathlib').Path(exported['path']).read_text())
    assert saved['boundaries']==updated['boundaries']
    assert saved['prior_episodes']==updated['prior_episodes']


def test_boundary_history_does_not_duplicate_unaffected_clip_reviews(corpus):
    raw,prior=boundary_fixture(corpus)
    report=template(raw,prior)
    for _ in range(8):
        report=edit_partition(raw,report,'ep-0',split_s=1.2)
        first=next(e for e in effective_episodes(raw,report['boundaries']) if e['recording']=='0')
        report=edit_partition(raw,report,first['id'],merge=True)
    assert len(report['prior_episodes'])<12
    assert sum(r['id']=='ep-1' for r in report['prior_episodes'])==1


def test_historical_one_export_waiver_is_retained_without_waiving_new_exports(corpus):
    raw,prior=boundary_fixture(corpus)
    prior['boundary_export_exception']=dict(reason='operator one-export exception',unchecked_episode_ids=[e['id'] for e in prior['episodes']])
    for e in prior['episodes']:e['boundaries_checked']=False
    report=template(raw,prior)
    assert report['prior_review_metadata']['boundary_export_exception']==prior['boundary_export_exception']
    assert [e['verdict'] for e in report['episodes']]==[e['verdict'] for e in prior['episodes']]
    with pytest.raises(ValueError,match='requires human'):prepare_review(raw,report)


def test_operator_authorized_raw_labels_keep_unreviewed_status_and_bad_verdicts(corpus):
    from copy import deepcopy
    from trueskate_ai.policy.scene.data import validate_review,chosen_episode
    raw,prior=boundary_fixture(corpus)
    report=template(raw,prior)
    report['episodes'][0].update(verdict='',boundaries_checked=False,reviewer_provenance='unchecked')
    report['episodes'][1].update(verdict='incorrect',boundaries_checked=False,reviewer_provenance='human')
    original=deepcopy(report)
    with pytest.raises(ValueError):prepare_review(raw,report)
    report['raw_label_authorization']=dict(allow_unreviewed_raw=True,reason='Operator approved all raw labels after broad screening',recording_ids=[r['id'] for r in raw['recordings']])
    effective,normalized=prepare_review(raw,report)
    validate_review(effective,normalized)
    assert report['episodes']==original['episodes']
    first,second=normalized['episodes'][:2]
    assert first['verdict']=='usable' and first['reviewer']=='unchecked'
    assert first['boundaries_checked'] is False
    assert first['review_admission']=='operator_authorized_raw'
    assert chosen_episode(effective['episodes'][0],first,'raw')[0] is not None
    assert second['verdict']=='incorrect'
    assert chosen_episode(effective['episodes'][1],second,'raw')[0] is None
    assert template(raw,report)['raw_label_authorization']==report['raw_label_authorization']
    del normalized['raw_label_authorization']
    with pytest.raises(ValueError,match='boundaries'):validate_review(effective,normalized)


def test_operator_authorization_export_preserves_unreviewed_rows(corpus):
    import socket,threading,time
    from urllib.request import urlopen,Request
    from urllib.error import URLError
    from pathlib import Path
    from trueskate_ai.policy.scene.review import serve
    _,raw_path,_=corpus
    raw,_=boundary_fixture(corpus);write_json(raw_path,raw)
    policy=dict(allow_unreviewed_raw=True,reason='Operator explicitly approved unchecked raw labels')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    done=[]
    thread=threading.Thread(target=lambda:done.append(serve(raw_path,port=port,raw_label_authorization=policy)),daemon=True)
    thread.start();base=f'http://127.0.0.1:{port}'
    for _ in range(100):
        try:
            with urlopen(base+'/manifest',timeout=1) as r:manifest=json.load(r)
            break
        except URLError:time.sleep(.02)
    else:pytest.fail('review server did not start')
    body=manifest['review'];before=json.loads(json.dumps(body['episodes']))
    with urlopen(Request(base+'/export',data=json.dumps(body).encode()),timeout=3) as r:reply=json.load(r)
    thread.join(3);assert not thread.is_alive()
    saved=json.loads(Path(reply['path']).read_text())
    assert saved['episodes']==before
    assert saved['raw_label_authorization']=={**policy,'recording_ids':[r['id'] for r in raw['recordings']]}
    effective,normalized=prepare_review(raw,saved)
    from trueskate_ai.policy.scene.data import validate_review
    validate_review(effective,normalized)
    assert all(row['reviewer']=='unchecked' for row in normalized['episodes'])


def test_authorized_unchecked_raw_rows_build_without_claiming_review(corpus,tmp_path):
    _,raw_path,review_path=corpus
    raw,_=boundary_fixture(corpus);report=template(raw)
    policy=dict(allow_unreviewed_raw=True,reason='Operator approved raw labels',recording_ids=[r['id'] for r in raw['recordings']])
    report['raw_label_authorization']=policy
    write_json(raw_path,raw);write_json(review_path,report)
    manifest=build_dataset(raw_path,review_path,tmp_path/'authorized-data')
    assert len(manifest['episodes'])==3
    assert {e['reviewer'] for e in manifest['episodes']}=={'unchecked'}
    assert manifest['raw_label_authorization']==policy
    assert all(not e['boundaries_checked'] and not e['verdict'] for e in json.loads(review_path.read_text())['episodes'])
    # This batch's approval must not authorize a different source.
    report['raw_label_authorization']['recording_ids']=[raw['recordings'][0]['id']]
    for ep in raw['episodes']:ep['flags']=['requires review']
    with pytest.raises(ValueError,match='requires human'):prepare_review(raw,report)
