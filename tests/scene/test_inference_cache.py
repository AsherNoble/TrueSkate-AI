from pathlib import Path
import numpy as np
from trueskate_ai.model2.scene import labelling as m


def test_resume_cache_reuses_only_matching_source_checkpoint_and_pts(tmp_path,monkeypatch):
    source=tmp_path/'video.mp4';source.write_bytes(b'one')
    times=np.arange(120)/60
    signals=dict(times=times,xy=np.zeros((120,2)),contact=np.ones(120),down=np.zeros(120),up=np.zeros(120),window_start=np.zeros(120))
    calls=[]
    def infer(*args,**kwargs):calls.append(1);return signals
    monkeypatch.setattr(m,'infer_video',infer);monkeypatch.setattr(m,'video_times',lambda _:times)
    loaded=m.LoadedModel(None,tmp_path/'weights.pt','checkpoint-one','cpu')
    cache=m.InferenceCache(tmp_path/'cache')
    cache.infer(source,loaded);cache.infer(source,loaded)
    assert len(calls)==1
    source.write_bytes(b'two-two')
    cache.infer(source,loaded)
    assert len(calls)==2
    loaded2=m.LoadedModel(None,loaded.checkpoint,'checkpoint-two','cpu')
    cache.infer(source,loaded2)
    assert len(calls)==3
    key,_=cache.key_for(source,loaded2);path=cache.directory/f'{key}.npz'
    with np.load(path) as z:bad={k:z[k] for k in z.files}
    bad['times']=bad['times']+.5
    np.savez(path,**bad)
    cache.infer(source,loaded2)
    assert len(calls)==4
