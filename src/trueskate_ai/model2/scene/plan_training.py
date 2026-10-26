"""Shuffled complete-plan training; validation joint likelihood selects checkpoints."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import EpisodeDataset, write_json
from .plan import Plan, compile_plan
from .policy import (Config,Policy,initialize_from_sequences,joint_loss,component_log_prob,
                     decode_candidate,save_checkpoint,load_checkpoint)


def fit_plans(dataset_path,out,*,device='cpu',epochs=100,max_seconds=1800,continuous_lr=3e-4,on_commit=lambda:None):
    from .training import _optimizer
    if not 1 <= epochs <= 100 or not 0 < max_seconds <= 1800:
        raise ValueError('timed training requires 1–100 epochs and at most 1800 seconds')
    if continuous_lr not in (3e-4,3e-5): raise ValueError('approved continuous learning rate required')
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    train=EpisodeDataset(dataset_path,'train')
    cfg=Config(**train.manifest['capacity'],width=64,layers=1,timed_plan=True)
    train.cfg=cfg
    validation=EpisodeDataset(dataset_path,'validation',cfg)
    for dataset in (train,validation):
        if {r['kind'] for r in dataset.rows}!={'gesture','pause'}:
            raise ValueError('pause-only and gesture-bearing examples required in both splits')
    plans=[Plan.from_dict(r['plan']) for r in train.rows]
    model=Policy(cfg).to(device)
    seeds=initialize_from_sequences(model,plans)
    provenance=dict(dataset=str(Path(dataset_path).resolve()),view=train.manifest['view'],seed=0,
        source_recordings=sorted({r['source_recording'] for r in train.rows}),
        validation_recordings=sorted({r['source_recording'] for r in validation.rows}),
        counts=dict(Counter(r['provenance'] for r in train.rows)),plan_counts=train.manifest['plan_counts'],
        review_counts=dict(Counter(r['reviewer'] for r in train.rows)),continuous_lr=continuous_lr,
        plan_contract=train.manifest['plan_contract'],
        devices=sorted({r['device'] for r in train.rows}),parks=sorted({r['park'] for r in train.rows}),
        initialization=dict(method='one_training_pause_seven_farthest_complete_training_plans',episodes=[train.rows[i]['id'] for i in seeds]))
    if train.manifest.get('raw_label_authorization'):
        provenance['raw_label_authorization']=train.manifest['raw_label_authorization']
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    optimizer=_optimizer(model,continuous_lr)
    batches=DataLoader(train,batch_size=8,shuffle=True,generator=torch.Generator().manual_seed(0))
    val_batches=DataLoader(validation,batch_size=8)
    start=time.monotonic();best=float('inf');wait=0;history=[]
    for epoch in range(1,epochs+1):
        model.train();total=0.;count=0;interrupted=False
        for batch in batches:
            if time.monotonic()-start >= max_seconds: interrupted=True;break
            batch={k:v.to(device) for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss=joint_loss(model(batch['frames']),batch,cfg)
            if not torch.isfinite(loss): raise ValueError('nonfinite joint plan likelihood')
            loss.backward();optimizer.step()
            total+=float(loss.detach())*len(batch['frames']);count+=len(batch['frames'])
        if interrupted: break
        model.eval();values=defaultdict(list)
        with torch.inference_mode():
            for batch in val_batches:
                if time.monotonic()-start >= max_seconds: interrupted=True;break
                batch={k:v.to(device) for k,v in batch.items()}
                pred=model(batch['frames'])
                losses=-torch.logsumexp(pred['mixture'].log_softmax(-1)+component_log_prob(pred,batch,cfg),-1)
                for value,n in zip(losses.cpu().tolist(),batch['count'].cpu().tolist()):
                    values['gesture' if n else 'pause'].append(value)
        if interrupted: break
        value=float(np.mean(values['gesture']+values['pause']))
        if not np.isfinite(value): raise ValueError('nonfinite validation likelihood')
        row=dict(epoch=epoch,train_joint_nll=total/count,validation_joint_nll=value,
                 validation_gesture_joint_nll=float(np.mean(values['gesture'])),
                 validation_pause_joint_nll=float(np.mean(values['pause'])),elapsed_s=time.monotonic()-start)
        history.append(row);print(row,flush=True)
        if value < best:
            best=value;wait=0
            save_checkpoint(out/'best.pt',model,epoch=epoch,validation=value,provenance=provenance)
        else: wait+=1
        write_json(out/'history.json',history);on_commit()
        if wait>=10: break
    if not (out/'best.pt').exists(): raise RuntimeError('time cap reached before a validated checkpoint; no checkpoint selected')
    model,_=load_checkpoint(out/'best.pt',device)
    report=plan_diagnostics(model,validation,device=device)
    report['training']=plan_diagnostics(model,train,device=device)
    write_json(out/'diagnostics.json',report);on_commit()
    return history,report


@torch.inference_mode()
def plan_diagnostics(model,dataset,*,device='cpu'):
    from .training import sequence_error
    model.eval();generator=torch.Generator().manual_seed(0)
    order=np.random.default_rng(0).permutation(len(dataset))
    counts,winners,invalid=Counter(),Counter(),Counter()
    sampled_kinds,valid_candidates=Counter(),Counter()
    nll=defaultdict(lambda:defaultdict(list));samples=[];errors=[]
    for i in range(len(dataset)):
        batch={k:v[None].to(device) for k,v in dataset[i].items()}
        target=Plan.from_dict(dataset.rows[i]['plan']);kind='gesture' if target.sequence else 'pause'
        pred=model(batch['frames'])
        selected,probabilities,decoded=None,None,None
        try:
            probabilities=pred['mixture'].softmax(-1)[0].cpu().tolist()
            selected=int(torch.multinomial(torch.tensor(probabilities),1,generator=generator))
            counts[selected]+=1
            decoded=decode_candidate(pred,model.cfg,selected)
            sampled_kinds['gesture' if decoded.sequence else 'pause']+=1
            compile_plan(decoded)
            samples.append(dict(episode=dataset.rows[i]['id'],kind=kind,candidate=selected,
                                probabilities=probabilities,plan=decoded.to_dict()))
        except (ValueError,OverflowError) as exc:
            invalid['sampled']+=1;samples.append(dict(episode=dataset.rows[i]['id'],candidate=selected,probabilities=probabilities,
                plan=decoded.to_dict() if decoded is not None else None,rejection=str(exc)))
        best=int(component_log_prob(pred,batch,model.cfg).argmax(-1));winners[best]+=1
        for k in range(model.cfg.candidates):
            try:
                candidate_plan=decode_candidate(pred,model.cfg,k)
                compile_plan(candidate_plan)
                valid_candidates['gesture' if candidate_plan.sequence else 'pause']+=1
            except (ValueError,OverflowError): invalid['all_candidates']+=1
        try:
            chosen=decode_candidate(pred,model.cfg,best)
            error=dict(episode=dataset.rows[i]['id'],candidate=best,kind=kind,pause_match=(chosen.sequence is None)==(target.sequence is None))
            if chosen.sequence is not None and target.sequence is not None:
                error.update(initial_delay_error_ms=chosen.delay_ms-target.delay_ms,**sequence_error(chosen.sequence,target.sequence))
            errors.append(error)
        except (ValueError,OverflowError) as exc: errors.append(dict(episode=dataset.rows[i]['id'],rejection=str(exc)))
        for name,variant in dict(normal=pred,blank=model(torch.zeros_like(batch['frames'])),
            shuffled=model(dataset[int(order[i])]['frames'][None].to(device))).items():
            nll[kind][name].append(float(joint_loss(variant,batch,model.cfg)))
    return dict(episodes=len(dataset),sampled_candidate_counts=dict(counts),best_fit_candidate_counts=dict(winners),
        invalid=dict(invalid),sampled_plan_counts=dict(sampled_kinds),valid_candidate_counts=dict(valid_candidates),by_kind={kind:{name:float(np.mean(v)) for name,v in variants.items()} for kind,variants in nll.items()},
        reconstruction_errors=errors,samples=samples,
        note='Complete-plan likelihood and candidate validity do not establish landed tricks; outcomes require operator judgement.')
