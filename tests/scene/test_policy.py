import torch
import pytest
from trueskate_ai.policy.scene.policy import Config, Policy, encode, component_log_prob, joint_loss, decode_candidate, sample, save_checkpoint, load_checkpoint
from trueskate_ai.policy.scene.sequence import Sequence, Gesture
from trueskate_ai.sim.timed_waypoints import TimedWaypoints


def sequence(x, n=2):
    return Sequence(tuple(Gesture(i*600, TimedWaypoints(((x,.5),(x,.5),(x+.1,.6)), (0,70,170))) for i in range(n)))


def stack(*targets):
    return {k: torch.stack([t[k] for t in targets]) for k in targets[0]}


def predictions(cfg, targets):
    # Eight candidates from complete known sequences, independent of any visual architecture.
    batch = stack(*targets)
    b,k,g,s = len(targets), cfg.candidates,cfg.max_gestures,cfg.max_segments
    return dict(mixture=torch.zeros(b,k), count=torch.zeros(b,k,g), segments=torch.zeros(b,k,g,s),
                moving=torch.zeros(b,k,g,s), coordinates=batch['coordinates'][:,None].repeat(1,k,1,1,1),
                duration=batch['duration'][:,None].repeat(1,k,1,1), gaps=batch['gaps'][:,None].repeat(1,k,1))


def test_whole_sequence_likelihood_penalizes_mixed_constituents_and_padding():
    cfg=Config(3,3)
    a,b=encode(sequence(.3),cfg),encode(sequence(.7),cfg)
    target=stack(a,b)
    pred=predictions(cfg,[a,b])
    # Same ambiguous scene: head 0 has all A, head 1 all B, with repeats.
    for name in ('coordinates','duration','gaps'):
        pred[name][:,0::2]=a[name][None,None]
        pred[name][:,1::2]=b[name][None,None]
    complete=joint_loss(pred,target,cfg)
    # Hybrid heads cannot explain either full episode despite covering each gesture independently.
    pred['coordinates'][:,:,1]=pred['coordinates'].flip(1)[:,:,1]
    hybrid=joint_loss(pred,target,cfg)
    assert hybrid>complete+50
    base=joint_loss(pred,target,cfg)
    pred['coordinates'][:,:,2]=1000 # padded gesture
    pred['duration'][:,:,2]=1000
    pred['gaps'][:,:,1]=1000
    assert torch.allclose(joint_loss(pred,target,cfg),base)


def test_candidate_specific_counts_and_exact_holds():
    cfg=Config(3,3)
    a=encode(sequence(.4),cfg)
    pred=predictions(cfg,[a])
    pred['count'][:]=-100;pred['count'][:,:,0]=100;pred['count'][:,5,:]=-100;pred['count'][:,5,1]=100
    pred['segments'][:]=-100;pred['segments'][:,:,:,0]=100
    pred['segments'][:,5,:,:]=-100;pred['segments'][:,5,:,1]=100
    pred['moving'][:]=100;pred['moving'][:,:,:,0]=-100
    pred['mixture'][:]=-100;pred['mixture'][:,5]=100
    k,p,result=sample(pred,cfg)
    assert k==5 and len(result.gestures)==2
    assert result.gestures[0].path.points[0]==result.gestures[0].path.points[1]
    assert len(result.gestures[0].path.points)==3
    assert len(decode_candidate(pred,cfg,0).gestures)==1


def test_reload_and_forward(tmp_path):
    torch.set_num_threads(2)
    cfg=Config(2,2,width=64,layers=1)
    model=Policy(cfg).eval()
    frames=torch.zeros(1,6,3,448,207)
    with torch.no_grad(): before=model(frames)
    save_checkpoint(tmp_path/'checkpoint.pt',model,epoch=1,validation=2.,provenance={'raw':2})
    loaded,info=load_checkpoint(tmp_path/'checkpoint.pt')
    with torch.no_grad(): after=loaded(frames)
    assert all(torch.equal(before[k],after[k]) for k in before)
    assert info['provenance']=={'raw':2}
    loss=joint_loss(model(frames),stack(encode(sequence(.4),cfg)),cfg)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.mixture.weight.grad is not None
    torch.save({'config':{}},tmp_path/'legacy.pt')
    with pytest.raises(ValueError,match='legacy'):
        load_checkpoint(tmp_path/'legacy.pt')


def test_train_ambiguous_scene_heads_without_averaging():
    # Fit trainable candidate outputs for one identical scene with two incompatible
    # valid demonstrations. This directly exercises the actual joint objective.
    torch.manual_seed(4)
    cfg=Config(2,2)
    a,b=encode(sequence(.3),cfg),encode(sequence(.7),cfg)
    target=stack(a,b)
    base=predictions(cfg,[a,b])
    means=torch.nn.Parameter(torch.rand(1,8,2,3,2)*.6+.2)
    logits=torch.nn.Parameter(torch.zeros(1,8))
    optimizer=torch.optim.Adam([means,logits],lr=.03)
    for _ in range(180):
        optimizer.zero_grad()
        pred={**base,'coordinates':means.expand(2,-1,-1,-1,-1),'mixture':logits.expand(2,-1)}
        loss=joint_loss(pred,target,cfg);loss.backward();optimizer.step()
    winners=component_log_prob(pred,target,cfg).argmax(-1).tolist()
    assert winners[0]!=winners[1]
    for target_row,winner in zip((a,b),winners):
        mask=target_row['coordinate_mask']
        assert (means[0,winner][mask]-target_row['coordinates'][mask]).abs().max()<.01
    probability=logits.softmax(-1)[0]
    assert probability[winners].sum()>.95


def test_cpu_runtime_fusion_preserves_predictions_and_portable_checkpoint(tmp_path):
    from trueskate_ai.policy.scene.runtime import prepare_cpu_inference
    torch.manual_seed(42)
    model=Policy(Config(3,4,width=64,layers=1)).eval()
    frames=torch.rand(1,6,3,448,207)
    save_checkpoint(tmp_path/'portable.pt',model,epoch=1,validation=0.,provenance={'raw':2})
    with torch.inference_mode(): expected=model(frames)
    prepare_cpu_inference(model)
    with torch.inference_mode(): actual=model(frames)
    for key in expected:
        torch.testing.assert_close(actual[key],expected[key],rtol=1e-5,atol=1e-6)
    restored,_=load_checkpoint(tmp_path/'portable.pt')
    with torch.inference_mode(): original=restored(frames)
    for key in expected:
        torch.testing.assert_close(original[key],expected[key],rtol=1e-5,atol=1e-6)
