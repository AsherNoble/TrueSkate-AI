import torch
import pytest
from trueskate_ai.policy.scene.policy import Config,Policy,encode,decode_candidate,initialize_from_sequences,joint_loss,save_checkpoint,load_checkpoint
from trueskate_ai.policy.scene.plan import Plan
from trueskate_ai.policy.scene.sequence import Sequence,Gesture
from trueskate_ai.sim.timed_waypoints import TimedWaypoints
from trueskate_ai.policy.scene.local_repair import restore_candidate,repair_optimizer,path_check,cache_features,fit_local_repair


def plan(x=.4):
    return Plan(5,Sequence((Gesture(0,TimedWaypoints(((x,.5),(x,.5),(.55,.6)),(0,50,100))),
        Gesture(250,TimedWaypoints(((.55,.5),(.65,.4)),(0,100))))))


def model():return Policy(Config(3,4,width=64,layers=1,timed_plan=True)).eval()


def test_restore_and_optimizer_preserve_other_candidates_and_encoder_exactly():
    m=model();features=torch.randn(3,64)
    with torch.no_grad():before={k:v.clone() for k,v in m.predict_scene(features).items()}
    frozen=m.frame_encoder.state_dict();frozen={k:v.clone() for k,v in frozen.items()}
    target=plan();restore_candidate(m,4,target)
    assert path_check(m,features[:1],4,target)['preserved']
    optimizer,handles=repair_optimizer(m,4)
    targets={k:torch.stack([v]*3) for k,v in encode(target,m.cfg).items()}
    optimizer.zero_grad(set_to_none=True);joint_loss(m.predict_scene(features),targets,m.cfg).backward();optimizer.step()
    with torch.no_grad():after=m.predict_scene(features)
    for name in before:
        if name=='mixture':continue
        for k in [0,1,2,3,5,6,7]:assert torch.equal(before[name][:,k],after[name][:,k])
    assert all(torch.equal(v,m.frame_encoder.state_dict()[k]) for k,v in frozen.items())
    assert not torch.equal(before['mixture'],after['mixture'])
    for h in handles:h.remove()


class SyntheticDataset:
    def __init__(self,path,split,cfg):
        self.cfg=cfg
        self.rows=[dict(id='anchor' if split=='train' else 'validation-anchor',source_recording=split+'-recording',plan=plan().to_dict()),
                   dict(id=split+'-pause',source_recording=split+'-pause-recording',plan=Plan(500).to_dict())]
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        p=Plan.from_dict(self.rows[i]['plan'])
        return dict(frames=torch.full((6,3,448,207),float(i)),**encode(p,self.cfg))


def test_cached_features_preserve_forward_and_target_order():
    m=model();ds=SyntheticDataset(None,'train',m.cfg)
    features,targets=cache_features(m,ds)
    with torch.no_grad():
        direct=m(torch.stack([ds[i]['frames'] for i in range(len(ds))]));cached=m.predict_scene(features)
    for key in direct:torch.testing.assert_close(direct[key],cached[key],rtol=0,atol=0)
    assert targets['count'].tolist()==[2,0]


def test_local_repair_selects_validation_checkpoint_and_reload(tmp_path,monkeypatch):
    import trueskate_ai.policy.scene.local_repair as module
    m=model();initialize_from_sequences(m,[Plan(500),plan(.45)])
    source=tmp_path/'source.pt';save_checkpoint(source,m,epoch=26,validation=100.,provenance={'counts':{'raw':2}})
    monkeypatch.setattr(module,'EpisodeDataset',SyntheticDataset)
    def quick_cache(m,ds):
        features=torch.stack([torch.full((64,),float(i)/10) for i in range(len(ds))])
        targets={k:torch.stack([encode(Plan.from_dict(r['plan']),m.cfg)[k] for r in ds.rows]) for k in encode(plan(),m.cfg)}
        return features,targets
    monkeypatch.setattr(module,'cache_features',quick_cache)
    result=fit_local_repair(tmp_path/'dataset.json',source,tmp_path/'repair',anchor_id='anchor',epochs=2,max_seconds=60)
    assert result['admitted'] and all(result['frozen_candidates_exact'].values())
    repaired,metadata=load_checkpoint(tmp_path/'repair/best.pt')
    assert metadata['epoch']==result['selected_epoch'] and metadata['schema']=='scene_policy_v4'
    assert metadata['provenance']['local_repair']['anchor_split']=='train'
    with pytest.raises(ValueError,match='training-only'):
        fit_local_repair(tmp_path/'dataset.json',source,tmp_path/'bad',anchor_id='validation-anchor',epochs=1,max_seconds=60)
