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
    rows=[dict(gesture=g,offset_s=.12+(g%3-1)*.002) for g in range(10) for _ in range(3)]
    rows += [dict(gesture=10,offset_s=.30)]*1000
    f=ma.fit_motion_offset(rows)
    assert f['ok'] and abs(f['offset_s']-.12)<=.002
    assert not ma.fit_motion_offset(rows[:12])['ok']


def test_exact_frame_sampling_no_half_frame_or_interpolated_lifts():
    meta=dict(player={'origin_board_us':0},transitions=[
        [0,0,0,0,0,0,0],[100000,1,3000,4000,0,0,0],
        [120000,1,5000,6000,0,0,0],[140000,0,5000,6000,0,0,0]])
    pts=np.array([.215,.219,.22,.239,.241])
    s=ma.aligned_states(meta,pts,.1,0)
    assert np.allclose(s[:,0,1], [.45,.49,.5,.5,0])
    assert not s[:,1].any()
    with pytest.raises(ValueError): ma.aligned_states(meta,pts[::-1],.1,0)
    # Advancing the map moves forward along the same reported path.
    assert ma.aligned_states(meta,[.215],.09,0)[0,0,1]==.5


def test_disagreeing_or_nonfinite_offsets_cannot_produce_labels():
    rows=[dict(gesture=g,offset_s=.10+g*.005) for g in range(10) for _ in range(3)]
    assert not ma.fit_motion_offset(rows)['ok']
    rows[0]['offset_s']=float('nan')
    assert not ma.fit_motion_offset(rows)['ok']


def test_exact_sampler_keeps_both_fingers_and_last_duplicate_report():
    meta=dict(player={'origin_board_us':1000000}, transitions=[
        [1000000,0,0,0,0,0,0], [1100000,1,3000,4000,1,7000,8000],
        [1100000,1,3500,4500,1,7500,8500], [1200000,0,3500,4500,1,7500,8500]])
    states=ma.aligned_states(meta,[.09,.151,.252],.05,.01)
    assert not states[0].any()
    assert np.allclose(states[1],[[1,.35,.45],[1,.75,.85]])
    assert np.allclose(states[2],[[0,0,0],[1,.75,.85]])
    for pts,offset,drift in [([float('nan')],0,0),([.2,.2],0,0),([.2],float('inf'),0),([.2],0,-1)]:
        with pytest.raises(ValueError): ma.aligned_states(meta,pts,offset,drift)


def test_continuous_sampling_matches_fitter_without_smoothing_lifts_or_holds():
    meta=dict(player={'origin_board_us':0},transitions=[
        [0,0,0,0,0,0,0], [100000,1,1000,2000,0,0,0],
        [120000,1,3000,4000,0,0,0], [140000,1,3000,4000,0,0,0],
        [160000,0,3000,4000,0,0,0], [180000,1,8000,9000,0,0,0]])
    times=np.array([.099,.100,.105,.110,.115,.120,.130,.150,.160,.170,.180,.190])
    states=ma.aligned_states(meta,times,0,0)
    assert np.allclose(states[:,0,1],[0,.1,.15,.2,.25,.3,.3,.3,0,0,.8,.8])
    # Explicitly compare motion to the interpolation used by the fitter.
    assert np.allclose(states[1:6,0,1],np.interp(times[1:6],[.1,.12],[.1,.3]))
    assert not states[:,1].any()
