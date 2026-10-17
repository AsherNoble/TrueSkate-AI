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


def test_short_clip_windows_emit_only_native_frames():
    starts=window_starts(110)
    assert starts==[0]
    values={k:np.arange(120, dtype=float).reshape(120,1).repeat(2,axis=1)
            if k=='xy' else np.arange(120,dtype=float)
            for k in ('xy','contact','down','up')}
    joined=join_windows([(0,values)],110)
    assert len(joined['contact'])==110
    assert joined['contact'][-1]==109
    with pytest.raises(ValueError,match='two native frames'):
        window_starts(1)


def test_short_clip_inference_pads_context_not_emitted_frames(tmp_path,monkeypatch):
    import cv2,torch
    from trueskate_ai.model2.scene.labelling import infer_video
    from trueskate_ai.model1.trick import model as trick_model
    path=tmp_path/'short.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),60,(32,64))
    for i in range(110):writer.write(np.full((64,32,3),i,np.uint8))
    writer.release()
    class Model(torch.nn.Module):
        def __init__(self,*args):super().__init__()
        def forward(self,video,times):
            assert video.shape==(1,120,3,288,128)
            assert torch.equal(video[:,109:110].expand(-1,11,-1,-1,-1),video[:,109:])
            assert torch.allclose(times[:,110:]-times[:,109:-1],torch.full((1,10),1/60),atol=1e-6)
            values=torch.arange(120,dtype=torch.float32)[None]
            return dict(xy=values[:,:,None].expand(-1,-1,2),contact=values,down=values,up=values)
    monkeypatch.setattr(trick_model,'TrickModel',Model)
    monkeypatch.setattr(torch,'load',lambda *args,**kwargs:dict(schema='model1_trick_v1',epoch=46,model={},config=dict(recipe=dict(base_channels=1),identity=dict(bundle='840aa6dba396c74100e79ff6274125b1972c8fe71c704c8c74a65f5a39de02ad'))))
    signals=infer_video(path,tmp_path/'model.pt')
    assert len(signals['times'])==len(signals['xy'])==110
    assert signals['contact'][-1]==109
    assert signals['times'][-1]==pytest.approx(109/60,abs=1e-6)


@pytest.mark.parametrize("gap,accepted",[(.05,True),(.050001,False)])
def test_native_video_gap_limit_handles_float_roundoff_without_accepting_real_overrun(monkeypatch,gap,accepted):
    import json
    from types import SimpleNamespace
    from trueskate_ai.model2.scene.labelling import video_times
    start=3.718333
    times=[start-.016667,start,start+gap,start+gap+.016667]
    # The exactly50ms ffprobe decimal gap subtracts to .050000000000000266.
    stdout=json.dumps({'frames':[{'best_effort_timestamp_time':f'{t:.6f}'} for t in times]})
    monkeypatch.setattr('trueskate_ai.model2.scene.labelling.subprocess.run',lambda *a,**k:SimpleNamespace(stdout=stdout))
    if accepted:
        np.testing.assert_allclose(video_times('synthetic.mov'),times)
    else:
        with pytest.raises(ValueError,match='native ~60 Hz'):video_times('synthetic.mov')
