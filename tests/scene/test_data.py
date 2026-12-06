import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from trueskate_ai.policy.scene.data import recordings, build_dataset, EpisodeDataset, validate_dataset, write_json
from trueskate_ai.policy.scene.sequence import Sequence, Gesture
from trueskate_ai.sim.timed_waypoints import TimedWaypoints


def video(path, color):
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),60,(414,896))
    for i in range(180):
        frame=np.full((896,414,3),color,np.uint8)
        frame[200:210,100:110]=i
        writer.write(frame)
    writer.release()


@pytest.fixture
def corpus(tmp_path):
    sources=[]
    for i in range(3):
        path=tmp_path/f'{i}.mp4';video(path,30+i*60)
        sources.append(dict(id=str(i),source_recording=f'original-{i}',video=str(path),origin='human',
                            park='The Workshop',device='XR1',trail_visible=True))
    source=tmp_path/'sources.json';write_json(source,dict(schema='scene_recordings_v1',recordings=sources))
    sources=recordings(source)
    sequence=Sequence((Gesture(0,TimedWaypoints(((.5,.5),(.5,.5),(.6,.6)),(0,70,800))),)).to_dict()
    episodes=[dict(id=f'ep-{i}',recording=str(i),onset_s=1.,end_s=1.8,sequence=sequence,flags=[]) for i in range(3)]
    raw=tmp_path/'raw.json';write_json(raw,dict(schema='scene_labels_v1',recordings=sources,episodes=episodes))
    review=tmp_path/'review.json';write_json(review,dict(schema='scene_review_v1',episodes=[
        dict(id=e['id'],verdict='usable',behavior='kickflip' if i<2 else 'heelflip',outcome='landed',
             boundaries_checked=True,reason='',correction=None) for i,e in enumerate(episodes)]))
    return source,raw,review


def test_split_by_optional_source_group_before_extract_and_duplicate_rejection(corpus):
    source,_,_=corpus
    rows=recordings(source)
    assert sorted(r['split'] for r in rows)==['train','train','validation']
    value=json.loads(source.read_text());value['recordings'].append(dict(value['recordings'][0],id='duplicate'))
    write_json(source,value)
    with pytest.raises(ValueError,match='duplicate'):recordings(source)


def test_clip_ids_are_assigned_and_behavior_tags_are_optional(corpus,tmp_path):
    source,raw,review=corpus
    manifest=json.loads(source.read_text())
    for row in manifest['recordings']:
        row.pop('source_recording')
        row.pop('id')
    write_json(source,manifest)
    clips=recordings(source)
    assert [row['id'] for row in clips]==['clip-0001','clip-0002','clip-0003']
    assert [row['source_recording'] for row in clips]==[row['id'] for row in clips]
    raw_data=json.loads(raw.read_text());raw_data['recordings']=clips
    for episode,clip in zip(raw_data['episodes'],clips):
        episode['recording']=clip['id']
    write_json(raw,raw_data)
    report=json.loads(review.read_text())
    for row in report['episodes']:
        row.pop('behavior')
    write_json(review,report)
    dataset=build_dataset(raw,review,tmp_path/'clip-data')
    assert all(not row['behavior'] for row in dataset['coverage'])
    assert {row['source_recording'] for row in dataset['episodes']}=={row['id'] for row in clips}


def test_raw_and_assisted_are_separate_and_observations_causal(corpus,tmp_path):
    source,raw,review=corpus
    original=raw.read_bytes()
    r=json.loads(review.read_text())
    e=r['episodes'][0];e['verdict']='incorrect';e['reason']='reviewed touch starts earlier'
    e['correction']=dict(onset_s=.9,end_s=1.7,sequence=json.loads(raw.read_text())['episodes'][0]['sequence'])
    write_json(review,r)
    a=build_dataset(raw,review,tmp_path/'raw-data','raw')
    b=build_dataset(raw,review,tmp_path/'assisted-data','assisted')
    assert len(a['episodes'])==2 and len(b['episodes'])==3
    fixed=next(e for e in b['episodes'] if e['id']=='ep-0')
    assert fixed['provenance']=='assisted' and max(fixed['observation_times'])<.9
    assert raw.read_bytes()==original
    ds=EpisodeDataset(tmp_path/'assisted-data'/'dataset.json','train')
    assert ds[0]['frames'].shape==(6,3,448,207)
    assert ds[0]['frames'].min()>=0 and ds[0]['frames'].max()<=1


def test_contamination_and_split_isolation(corpus,tmp_path):
    _,raw,review=corpus
    data=build_dataset(raw,review,tmp_path/'data')
    data['episodes'][1]['source_recording']=data['episodes'][0]['source_recording']
    data['episodes'][1]['split']='validation' if data['episodes'][0]['split']=='train' else 'train'
    with pytest.raises(ValueError,match='crosses'):validate_dataset(data,tmp_path/'data')
    (tmp_path/'.menu').touch()
    with pytest.raises(ValueError,match='contamination'):EpisodeDataset(tmp_path/'data'/'dataset.json','train')


def test_missing_review_and_future_cache_rejected(corpus,tmp_path):
    _,raw,review=corpus
    data=build_dataset(raw,review,tmp_path/'data')
    data['episodes'][0]['observation_times'][-1]=1.
    with pytest.raises(ValueError,match='future'):validate_dataset(data,tmp_path/'data')
    r=json.loads(review.read_text());r['episodes'][0]['boundaries_checked']=False;write_json(review,r)
    with pytest.raises(ValueError,match='boundaries'):build_dataset(raw,review,tmp_path/'bad')


def test_one_epoch_training_diagnostics_and_reload(corpus,tmp_path):
    from trueskate_ai.policy.scene.training import fit
    from trueskate_ai.policy.scene.policy import load_checkpoint
    _,raw,review=corpus
    build_dataset(raw,review,tmp_path/'data')
    history,report=fit(tmp_path/'data'/'dataset.json',tmp_path/'training',epochs=1,max_seconds=60)
    model,checkpoint=load_checkpoint(tmp_path/'training'/'best.pt')
    assert len(history)==1 and checkpoint['epoch']==1
    assert checkpoint['provenance']['counts']=={'raw':2}
    assert set(report['joint_nll'])=={'normal','blank','shuffled'}
    assert report['episodes']==1


def test_review_server_native_frames_checked_export_and_shutdown(corpus,tmp_path):
    import socket,threading,time
    from urllib.request import urlopen,Request
    from urllib.error import URLError,HTTPError
    from trueskate_ai.policy.scene.review import serve
    _,raw,review=corpus
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    returned=[]
    # Sidecars may be ordered differently: reviews still belong to their IDs.
    reversed_review=tmp_path/'reordered-review.json'
    sidecar=json.loads(review.read_text());sidecar['episodes'].reverse()
    write_json(reversed_review,sidecar)
    thread=threading.Thread(target=lambda:returned.append(serve(raw,port=port,sidecar=reversed_review)),daemon=True)
    thread.start()
    base=f'http://127.0.0.1:{port}'
    for _ in range(100):
        try:
            with urlopen(base+'/manifest',timeout=1) as response:manifest=json.load(response)
            break
        except URLError:time.sleep(.02)
    else:pytest.fail('review server not ready')
    import hashlib
    assert manifest['draft_key']=='scene-review-'+hashlib.sha256((str(raw.resolve())+'\n'+raw.read_text()).encode()).hexdigest()
    assert [r['id'] for r in manifest['review']['episodes']]==[e['id'] for e in manifest['episodes']]
    with urlopen(base+'/style.css') as response:assert b'--bg:' in response.read()
    with urlopen(base+'/frame/0/60') as response:
        frame=cv2.imdecode(np.frombuffer(response.read(),np.uint8),cv2.IMREAD_COLOR)
    assert frame.shape==(896,414,3)
    with pytest.raises(HTTPError):urlopen(Request(base+'/export',data=b'{}',method='POST'))
    assert thread.is_alive()
    actions=json.loads(review.read_text())
    for row in actions['episodes']:row.pop('outcome')
    with urlopen(Request(base+'/export',data=json.dumps(actions).encode(),method='POST')) as response:
        saved=Path(json.load(response)['path'])
    thread.join(timeout=3)
    assert not thread.is_alive() and returned==[saved]
    assert json.loads(saved.read_text())==actions


def test_reviewed_warnings_do_not_silently_veto_raw_examples(corpus,tmp_path):
    _,raw,review=corpus
    value=json.loads(raw.read_text())
    value['episodes'][0]['flags']=['short_clip_padded_model1_context','model1_four_segment_fit_inadequate']
    write_json(raw,value)
    original=raw.read_bytes()
    data=build_dataset(raw,review,tmp_path/'reviewed-warnings')
    assert len(data['episodes'])==3
    assert data['episodes'][0]['provenance']=='raw'
    assert data['coverage'][0]['flags']==value['episodes'][0]['flags']
    assert raw.read_bytes()==original


def test_action_review_and_training_do_not_require_demonstration_outcomes(corpus,tmp_path):
    from trueskate_ai.policy.scene.data import validate_review
    _,raw,review=corpus
    value=json.loads(review.read_text())
    legacy=validate_review(json.loads(raw.read_text()),value)
    assert all('outcome' not in row for row in legacy['episodes'])
    for row in value['episodes']:row.pop('outcome')
    write_json(review,value)
    data=build_dataset(raw,review,tmp_path/'actions-only')
    assert len(data['episodes'])==3
    assert all('outcome' not in row for row in data['episodes']+data['coverage'])


def test_unrepresentable_raw_labels_are_reported_without_crashing(corpus,tmp_path):
    _,raw_path,review_path=corpus
    raw=json.loads(raw_path.read_text())
    train_source=next(r['id'] for r in raw['recordings'] if r['split']=='train')
    episode=next(e for e in raw['episodes'] if e['recording']==train_source)
    episode['sequence']=None
    write_json(raw_path,raw)
    manifest=build_dataset(raw_path,review_path,tmp_path/'unsupported-data')
    assert len(manifest['episodes'])==2
    excluded=next(e for e in manifest['coverage'] if e['id']==episode['id'])
    assert excluded['excluded']=='no representable raw sequence'
