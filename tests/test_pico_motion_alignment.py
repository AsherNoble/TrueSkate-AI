import numpy as np
import pytest
from trueskate_ai.collection import pico_motion_alignment as ma
from trueskate_ai.collection import pico_labels as pl


def test_tip_recovers_same_time_shift_at_different_speeds():
    yy,xx=np.mgrid[:pl.HEIGHT,:pl.WIDTH]
    times=np.arange(0,.501,.002)
    for speed in (300,600,1200):
        xy=np.column_stack([(40+speed*times)/pl.WIDTH,np.full(len(times),.5)])
        truth=.20; centre=.18
        # Independently render a fading trail as a sum of Gaussian brush stamps.
        profile=sum(np.exp(-age/.09)*np.exp(-(np.arange(pl.WIDTH)-(40+speed*(truth-age)))**2/(2*5**2))
                    for age in np.arange(0,.8,.001))
        profile *= 100/profile.max()
        score=np.exp(-(yy-pl.HEIGHT*.5)**2/(2*5**2))*profile[None,:]
        tip=ma.moving_tip(score,times,xy,centre)
        assert tip is not None
        assert abs(tip['board_s']-truth)<.002


def test_ambiguous_or_blank_glow_does_not_align():
    t=np.arange(0,.5,.002);xy=np.column_stack([.2+t,np.full(len(t),.5)])
    assert ma.moving_tip(np.zeros((pl.HEIGHT,pl.WIDTH)),t,xy,.2) is None
    assert ma.moving_tip(np.full((pl.HEIGHT,pl.WIDTH),100.),t,xy,.2) is None


def test_recording_fit_balances_gestures_and_rejects_insufficient_evidence():
    from test_pico_corrected_pipeline import observations
    rows=observations(lambda g,j:.12+(g%3-1)*.002)
    # One consistent outlier gesture receives no extra weight for its frames.
    rows += [dict(gesture=10,video_s=2+j/60,board_s=1.7+j/60,offset_s=.30) for j in range(1000)]
    f=ma.fit_motion_offset(rows,duration_s=30)
    assert f['ok'] and abs(f['offset_s']-.12)<=.002
    assert not ma.fit_motion_offset(rows[:12],duration_s=30)['ok']


def test_exact_frame_sampling_no_half_frame_or_interpolated_lifts():
    from test_pico_corrected_pipeline import production_meta
    g=dict(finger=0,onset_ms=100.,times_ms=[0.,100.],xs=[.3,.5],ys=[.4,.6])
    meta=production_meta([g])
    t,states,_,_=ma.reconstruct(meta)
    pts=t+.1
    s=ma.aligned_states(meta,pts,.1,0)
    assert np.allclose(s,states)
    with pytest.raises(ValueError):ma.aligned_states(meta,pts[::-1],.1,0)


def test_disagreeing_or_nonfinite_offsets_cannot_produce_labels():
    rows=[dict(gesture=g,offset_s=.10+g*.005) for g in range(10) for _ in range(3)]
    assert not ma.fit_motion_offset(rows)['ok']
    rows[0]['offset_s']=float('nan')
    assert not ma.fit_motion_offset(rows)['ok']


def test_sparse_legacy_and_duplicate_receipts_are_not_a_continuous_path():
    meta=dict(player={'origin_board_us':0},transitions=[
        [0,0,0,0,0,0,0],[100000,1,3000,4000,0,0,0],
        [100000,1,3500,4500,0,0,0]])
    with pytest.raises(ValueError):ma.aligned_states(meta,[.2],0,0)
