import json
from pathlib import Path
import numpy as np
import pytest
from trueskate_ai.collection import pico_timing as t
from trueskate_ai.model1 import pico_clips as pc
from test_pico_corrected_pipeline import observations, production_meta, write_bundle


def test_exact_gesture17_preserves_transient_and_finds_change_after_1139():
    rows=json.loads((Path(__file__).parent/'fixtures/pico_gesture17.json').read_text())
    change=t.scan_change(rows)
    assert len(rows)==11 and change['after_frame']==1139
    assert change['jump_ms']==pytest.approx(-16.709911200580407)
    assert change['residual_ms'][4]>16 # frame 1138 is retained, not trimmed
    assert change['video_interval_s']==[19.185,19.201667]


@pytest.mark.parametrize('offset',[lambda g,j:.8,lambda g,j:.8+(g%3-1)*.002,
                                   lambda g,j:.8+(.01 if g==3 and j==1 else 0)])
def test_stable_and_isolated_errors_prefer_one_region(offset):
    fit=t.fit_regions(observations(offset),duration_s=30)
    assert fit['ok'] and len(fit['regions'])==1
    assert fit['regions'][0]['empirical_error']['gestures']>=8


def test_two_regions_and_insufficient_anchors():
    rows=observations(lambda g,j:.8 if g<5 else .817)
    fit=t.fit_regions(rows,duration_s=30)
    assert fit['ok'] and len(fit['regions'])==2
    assert fit['logo_prediction_improvement']>=.4
    assert not t.fit_regions([r for r in rows if r['gesture'] not in (0,1)],duration_s=30)['ok']


def test_alternating_errors_multiple_changes_and_gradual_drift():
    assert not t.fit_regions(observations(lambda g,j:.8+(.04 if j%2 else 0)),duration_s=30)['ok']
    rows=[]
    for g in range(18):
        off=.8 if g<6 or g>=12 else .84
        rows.extend(dict(gesture=g,video_s=1+g*1.5+j/60,board_s=1+g*1.5+j/60-off,offset_s=off) for j in range(4))
    fit=t.fit_regions(rows,duration_s=30)
    assert not fit['ok']
    gradual=t.fit_regions(observations(lambda g,j:.8+g*.001),duration_s=30)
    assert gradual['ok'] and len(gradual['regions'])==1
    assert gradual['regions'][0]['empirical_error']['max_s']>.004


def test_mapping_excludes_crossing_contact_and_never_extrapolates():
    g=dict(finger=0,onset_ms=800.,times_ms=[0.,400.],xs=[.2,.8],ys=[.4,.4])
    m=production_meta([g]);seconds,states,contacts,_=t_reconstruct(m)
    mapping=dict(ok=True,drift=0.,regions=[dict(id=0,board_start_s=.1,board_end_s=1.,offset_s=.1),
        dict(id=1,board_start_s=1.02,board_end_s=2.,offset_s=.12)],
        excluded_intervals=[dict(board_s=[1.,1.02],video_s=[1.1,1.14])])
    pts=np.arange(150)/60
    payload=t.mapped_payload(seconds,states,contacts,pts,mapping)
    assert len(payload['contacts'])==0 and len(payload['excluded_contacts'])==1
    valid=payload['frame_valid']
    assert not valid[pts<.2].any() and not valid[pts>2.12].any()
    assert not valid[(pts>=.9)&(pts<=1.32)].any()
    assert np.isfinite(payload['states']).all()
    assert np.all(np.diff(payload['knot_video_s'])>0)


def t_reconstruct(m):
    from trueskate_ai.collection.pico_trajectory import reconstruct
    return reconstruct(m)


@pytest.mark.parametrize('field',['frame_valid','frame_region','alignment_json','source_board_s','knot_video_s'])
def test_mapping_and_source_contents_bound_to_bundle_identity(tmp_path,field):
    root=write_bundle(tmp_path/'store');p=root/'labels/r.npz'
    with np.load(p) as d:payload={k:d[k] for k in d.files}
    if field=='alignment_json':
        mapping=json.loads(str(payload[field]));mapping['regions'][0]['offset_s']+=.001
        payload[field]=json.dumps(mapping)
    elif field=='frame_valid':payload[field][10]=False
    elif field=='frame_region':payload[field][10]=-1
    else:payload[field][10]-=.05
    np.savez(p,**payload)
    with pytest.raises(ValueError):pc.bundle_hash(root)


def test_missing_independent_evidence_and_unsupported_frames_excluded(tmp_path):
    root=write_bundle(tmp_path/'store');p=root/'labels/r.npz'
    states,pts,contacts,_=pc.read_labels(p);source,evidence=pc.source_labels(p)
    assert pc.admitted_starts(states,pts,contacts,source,evidence)[0]
    evidence['spatial']=None
    accepted,rejected=pc.admitted_starts(states,pts,contacts,source,evidence)
    assert not accepted and all('missing independent' in r['reason'] for r in rejected)
    source,evidence=pc.source_labels(p);evidence['frame_valid'][50]=False
    assert not pc.admitted_starts(states,pts,contacts,source,evidence)[0]
    pts=pts.copy();pts[80:]+=.1
    assert not pc.clip_starts(states,pts,contacts=contacts)
