import numpy as np
import pytest
from trueskate_ai.model2.scene.labelling import join_windows, window_starts, decode_recording, assemble_episodes
from trueskate_ai.model2.scene.observation import sample_indices


def test_seams_choose_all_signals_together_and_original_timestamps():
    windows=[]
    for start in window_starts(305):
        windows.append((start,{k:np.full((120,2) if k=='xy' else 120,start,dtype=float) for k in ('xy','contact','down','up')}))
    joined=join_windows(windows,305)
    assert joined['window_start'][89]==0 and joined['window_start'][90]==60
    assert np.array_equal(joined['contact'],joined['xy'][:,0])
    assert joined['window_start'][-1]==240


def test_many_gestures_and_long_contacts_never_truncated():
    times=5+np.arange(600)/60
    contact=np.full(600,-10.)
    for a,b in [(50,60),(80,90),(110,120),(140,150),(170,180),(200,270)]:contact[a:b+1]=10
    signals=dict(times=times,contact=contact,down=contact,up=contact,xy=np.tile([.5,.6],(600,1)))
    gestures=decode_recording(signals)
    assert len(gestures)==6
    assert gestures[0]['onset_s']>=5
    assert gestures[-1]['times_ms'][-1]>1000
    assert 'outside_model1_50_600ms_training' in gestures[-1]['flags']
    episodes=assemble_episodes(gestures)
    assert len(episodes)==1 and len(episodes[0]['sequence']['gestures'])==6


def test_causal_sampler_no_future_and_shared_cadence():
    times=100+np.arange(60)/60
    indices=sample_indices(times,np.nextafter(times[30],-np.inf))
    assert np.all(times[indices]<times[30])
    assert len(indices)==6
    assert np.diff(indices).tolist()==[2]*5
    with pytest.raises(ValueError,match='history'):
        sample_indices(times,times[2])
    with pytest.raises(ValueError,match='gap|recent'):
        sample_indices(np.r_[times[:15],times[25:]],times[27])


def test_colliding_subframe_events_are_flagged_instead_of_aborting_import():
    times=np.arange(6)/60
    signals=dict(times=times,contact=np.array([-10.,-10.,10.,10.,-10.,-10.]),
                 down=np.array([-9.,-9.,-1.,1.,1.,1.]),
                 up=np.array([1.,1.,1.,-1.,-9.,-9.]),
                 xy=np.tile([.5,.6],(6,1)))
    gestures=decode_recording(signals)
    assert len(gestures)==1
    assert 'nonpositive_refined_duration' in gestures[0]['flags']
    assert gestures[0]['times_ms'][-1]==17
    assert gestures[0]['release_s']>gestures[0]['onset_s']
