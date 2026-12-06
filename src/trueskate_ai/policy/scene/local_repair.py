"""Local last-layer repair: one training anchor, frozen other candidates and encoder."""
from copy import deepcopy
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader
from .data import EpisodeDataset,write_json
from .plan import Plan,compile_plan
from .policy import (initialize_from_sequences,component_log_prob,joint_loss,
                     decode_candidate,load_checkpoint,save_checkpoint)

BODY=('count','delay','segments','moving','coordinates','duration','gaps')


def restore_candidate(model,head,plan):
    """Replace only one output block with an exact complete training plan."""
    if not model.cfg.timed_plan or not 1<=head<model.cfg.candidates:
        raise ValueError('timed candidate required')
    compile_plan(plan)
    seed=deepcopy(model)
    initialize_from_sequences(seed,[Plan(500),plan])
    with torch.no_grad():
        for name in BODY:
            layer,source=getattr(model,name),getattr(seed,name)
            if layer is None:continue
            width=layer.out_features//model.cfg.candidates
            rows=slice(head*width,(head+1)*width)
            layer.weight[rows].copy_(source.weight[rows]);layer.bias[rows].copy_(source.bias[rows])


def repair_optimizer(model,head,lr=3e-4):
    for p in model.parameters():p.requires_grad_(False)
    for p in model.mixture.parameters():p.requires_grad_(True)
    params=[];handles=[]
    for name in BODY:
        layer=getattr(model,name)
        if layer is None:continue
        width=layer.out_features//model.cfg.candidates
        for p in layer.parameters():
            p.requires_grad_(True);mask=torch.zeros_like(p);mask[head*width:(head+1)*width]=1
            handles.append(p.register_hook(lambda grad,mask=mask:grad*mask));params.append(p)
    # No decay on frozen rows: zero gradients alone would not preserve them in AdamW.
    optimizer=torch.optim.AdamW([dict(params=params,lr=lr,weight_decay=0.),
        dict(params=list(model.mixture.parameters()),lr=lr,weight_decay=.01)])
    return optimizer,handles


def cache_features(model,dataset):
    features=[];targets={};captured=[]
    hook=model.mixture.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().clone()))
    try:
        with torch.no_grad():
            for batch in DataLoader(dataset,batch_size=8,shuffle=False):
                captured.clear();model(batch['frames'])
                if len(captured)!=1:raise ValueError('one scene feature per forward required')
                features.append(captured[0])
                for k,v in batch.items():
                    if k!='frames':targets.setdefault(k,[]).append(v)
    finally:hook.remove()
    return torch.cat(features),{k:torch.cat(v) for k,v in targets.items()}


def path_check(model,features,head,expected):
    with torch.no_grad():decoded=decode_candidate(model.predict_scene(features),model.cfg,head)
    result=dict(structure_matches=False,valid=False)
    try:compile_plan(decoded);result['valid']=True
    except ValueError as exc:result['error']=str(exc)
    if decoded.sequence is None:return result
    if len(decoded.sequence.gestures)!=len(expected.sequence.gestures):return result
    if any(len(a.path.points)!=len(b.path.points) for a,b in zip(decoded.sequence.gestures,expected.sequence.gestures)):return result
    import numpy as np
    points=[];times=[abs(decoded.delay_ms-expected.delay_ms)];holds=True
    for a,b in zip(decoded.sequence.gestures,expected.sequence.gestures):
        points.extend(np.linalg.norm(np.array(a.path.points)-np.array(b.path.points),axis=1).tolist())
        times.extend(abs(x-y) for x,y in zip(a.path.times_ms,b.path.times_ms));times.append(abs(a.onset_ms-b.onset_ms))
        for i,(x,y) in enumerate(zip(b.path.points,b.path.points[1:])):
            if x==y and a.path.points[i]!=a.path.points[i+1]:holds=False
    result.update(structure_matches=True,max_point_error=max(points),max_timing_error_ms=max(times),holds_preserved=holds)
    result['preserved']=result['valid'] and holds and max(points)<=.02 and max(times)<=50
    return result


def fit_local_repair(dataset_path,checkpoint,out,*,anchor_id='workshop-attempt-003-plan-00004',
                     head=4,epochs=100,max_seconds=1800):
    if not 1<=epochs<=100 or not 0<max_seconds<=1800:raise ValueError('local repair is limited to100epochs/1800seconds')
    if head!=4:raise ValueError('approved local repair trains only head4')
    start=time.monotonic();torch.manual_seed(0);torch.set_num_threads(4)
    model,parent=load_checkpoint(checkpoint,'cpu');model.eval()
    train=EpisodeDataset(dataset_path,'train',model.cfg);val=EpisodeDataset(dataset_path,'validation',model.cfg)
    if {r['source_recording'] for r in train.rows}&{r['source_recording'] for r in val.rows}:raise ValueError('recording split overlap')
    matches=[i for i,r in enumerate(train.rows) if r['id']==anchor_id]
    if len(matches)!=1 or any(r['id']==anchor_id for r in val.rows):raise ValueError('anchor must be training-only')
    index=matches[0];anchor=Plan.from_dict(train.rows[index]['plan'])
    if anchor.sequence is None:raise ValueError('gesture anchor required')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    print(dict(stage='cache_frozen_features',train=len(train),validation=len(val)),flush=True)
    tf,tt=cache_features(model,train);vf,vt=cache_features(model,val)
    all_features=torch.cat((tf,vf))
    with torch.no_grad():
        reference={k:v.detach().clone() for k,v in model.predict_scene(all_features).items() if k!='mixture'}
        parent_value=float(joint_loss(model.predict_scene(vf),vt,model.cfg))
    restore_candidate(model,head,anchor)
    optimizer,handles=repair_optimizer(model,head)
    anchor_features=tf[index:index+1];anchor_target={k:v[index:index+1] for k,v in tt.items()}
    provenance=deepcopy(parent['provenance'])
    provenance['local_repair']=dict(parent_checkpoint=str(Path(checkpoint).resolve()),parent_epoch=parent['epoch'],
        anchor_episode=anchor_id,anchor_split='train',head=head,preserved_head=1,seed=0,
        optimizer='AdamW',lr=3e-4,anchor_weight=25.,frozen='encoder/readout and every body row except head4',
        dataset=str(Path(dataset_path).resolve()),original_labels_unchanged=True,cloud_spend_usd=0)
    history=[];best=float('inf');wait=0;generator=torch.Generator().manual_seed(0)
    for epoch in range(epochs+1):
        if time.monotonic()-start>=max_seconds:break
        if epoch:
            order=torch.randperm(len(tf),generator=generator)
            for ids in order.split(8):
                if time.monotonic()-start>=max_seconds:break
                pred=model.predict_scene(tf[ids]);target={k:v[ids] for k,v in tt.items()}
                loss=joint_loss(pred,target,model.cfg)-25*component_log_prob(model.predict_scene(anchor_features),anchor_target,model.cfg)[0,head]
                if not torch.isfinite(loss):raise ValueError('nonfinite repair loss')
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        with torch.no_grad():
            pred=model.predict_scene(vf)
            losses=-torch.logsumexp(pred['mixture'].log_softmax(-1)+component_log_prob(pred,vt,model.cfg),-1)
            value=float(losses.mean())
        check=path_check(model,anchor_features,head,anchor)
        row=dict(epoch=epoch,validation_joint_nll=value,validation_gesture_joint_nll=float(losses[vt['count']>0].mean()),
            validation_pause_joint_nll=float(losses[vt['count']==0].mean()),anchor=check,elapsed_s=time.monotonic()-start)
        history.append(row)
        if check.get('preserved') and value<best:
            best=value;wait=0;save_checkpoint(out/'best.pt',model,epoch=epoch,validation=value,provenance=provenance)
        elif epoch:wait+=1
        write_json(out/'history.json',history)
        if epoch%10==0 or wait>=10:print(row,flush=True)
        if wait>=10:break
    for h in handles:h.remove()
    if not (out/'best.pt').exists():raise RuntimeError('no path-preserving validated repair checkpoint')
    selected,checkpoint_data=load_checkpoint(out/'best.pt','cpu')
    with torch.no_grad():final=selected.predict_scene(all_features)
    unchanged={str(k):all(torch.equal(final[name][:,k],reference[name][:,k]) for name in reference)
               for k in range(model.cfg.candidates) if k!=head}
    invalid=[]
    for i in range(len(all_features)):
        one={k:v[i:i+1] for k,v in final.items()}
        for candidate in range(model.cfg.candidates):
            try:compile_plan(decode_candidate(one,model.cfg,candidate))
            except ValueError as exc:invalid.append(dict(example=i,candidate=candidate,error=str(exc)))
    report=dict(schema='scene_local_repair_v1',parent_validation_joint_nll=parent_value,
        selected_epoch=checkpoint_data['epoch'],validation_joint_nll=checkpoint_data['validation'],epochs=len(history)-1,
        frozen_candidates_exact=unchanged,anchor=path_check(selected,anchor_features,head,anchor),
        valid_candidates=len(all_features)*model.cfg.candidates-len(invalid),total_candidates=len(all_features)*model.cfg.candidates,
        invalid=invalid,elapsed_s=time.monotonic()-start,cloud_spend_usd=0)
    report['admitted']=all(unchanged.values()) and report['anchor'].get('preserved',False) and not invalid
    write_json(out/'diagnostics.json',report)
    return report
