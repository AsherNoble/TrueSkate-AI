import numpy as np
import pytest
from trueskate_ai.model1 import pico_clips as pc
from trueskate_ai.model1.pico_decoder import decode, simplify
from trueskate_ai.collection import pico_motion_alignment as ma
from test_pico_corrected_pipeline import production_meta, observations


@pytest.mark.parametrize('phase',[0.,.001,.008,.0159])
@pytest.mark.parametrize('xs',[[.2,.8],[.2,.2],[.2,.7,.3],[.2,.7,.7]])
def test_complete_source_or_refusal(phase,xs):
    g=dict(finger=0,onset_ms=100.,times_ms=np.linspace(0,100,len(xs)).tolist(),xs=xs,ys=[.4]*len(xs))
    source=production_meta([g]);t,s,c,_=ma.reconstruct(source)
    pts=np.arange(150)/60+phase
    states=ma.aligned_states(source,pts,0,0)
    meta=pc.clip_meta(states,pts,0,recording='synthetic',source=(t,s,c))
    target=pc.targets(meta,states[:120]);logit=lambda p:np.log(np.clip(p,1e-7,1-1e-7)/np.clip(1-p,1e-7,1))
    result=decode(target['xy'],logit(target['contact']),logit(target['down']),logit(target['up']),
                  np.array(meta['frame_times_s']),target['endpoints'])
    assert len(result)==1
    row=meta['strokes'][0];out=result[0]
    assert abs(row['onset_s']-out['onset_s'])<1e-5
    assert abs(row['release_s']-out['release_s'])<1e-5
    assert np.allclose(out['points'][0],row['command_points'][0])
    assert np.allclose(out['points'][-1],row['command_points'][-1])
    reason=pc.clip_quality(meta,states[:120],0.)
    if reason: assert reason=='frame reduction loses source path'
    assert pc.clip_quality(meta,states[:120],.1) == ('timing uncertainty exceeds 2% position' if len(set(xs))>1 else None)


def test_short_corner_is_not_forced_into_40ms_segments():
    t=np.array([0.,.016,.032,.066]);points=np.array([[.2,.4],[.7,.4],[.7,.8],[.7,.8]])
    assert simplify(t,points)==[0,1,2,3]


def test_coherent_contradiction_vetoes_recording():
    rows=observations(lambda g,j:.12)
    rows += [dict(gesture=99,video_s=10+j/60,board_s=10+j/60-(.12 if j<4 else .103),
                  offset_s=.12 if j<4 else .103) for j in range(8)]
    fit=ma.fit_motion_offset(rows,duration_s=30)
    assert not fit['ok']
    assert fit['contradictory_tracks']


def test_between_gesture_clock_shift_recovered():
    fit=ma.fit_motion_offset(observations(lambda g,j:.12 if g<5 else .137),duration_s=30)
    assert fit['ok'] and len(fit['regions'])==2
