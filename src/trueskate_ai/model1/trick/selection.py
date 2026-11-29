"""Compare teachers on NEW validation data and expose only the NEW test once."""
import json
from pathlib import Path
import torch

from trueskate_ai.model1.curved.capture import file_sha256
from trueskate_ai.model1.curved.contract import save_json
from trueskate_ai.model1.curved.training import atomic_checkpoint
from .campaign import material_improvement, PARKS
from .dataset import TrickDataset, load_bundle
from .training import evaluate, load_model


def compare(bundle, out, *, legacy, candidate, device='cpu'):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    index, manifest=load_bundle(bundle)
    if manifest.get('campaign_total',0)<2000:
        raise ValueError('new balanced campaign bundle required')
    validation=TrickDataset(bundle,'validation',campaign_only=True)
    if set(r['park'] for r in validation.rows)!=set(manifest.get('parks',PARKS)):
        raise ValueError('every campaign park required in validation')
    payload=torch.load(candidate,map_location='cpu',weights_only=False)
    if payload['config']['identity']['bundle']!=index['sha256']:
        raise ValueError('candidate belongs to another corpus')
    old=evaluate(load_model(legacy,device=device),validation,device=device,batch_size=4)
    new=evaluate(load_model(candidate,device=device),validation,device=device,batch_size=4)
    decision=material_improvement(old['summary'],new['summary'])
    selected=Path(candidate if decision['adopt'] else legacy).resolve()
    result=dict(bundle=index['sha256'],old=old,new=new,decision=decision,
                selected=str(selected),selected_sha256=file_sha256(selected))
    save_json(out/'comparison.json',result)
    if decision['adopt']:
        payload=torch.load(candidate,map_location='cpu',weights_only=False)
        payload.update(validated_teacher=True,validation_selection=dict(bundle=index['sha256'],
            legacy_sha256=file_sha256(legacy),decision=decision))
        atomic_checkpoint(out/'validated-teacher.pt',payload)
    return result


def test_selected_once(bundle,out,*,device='cpu',on_exposure=lambda:None):
    out=Path(out); comparison=json.loads((out/'comparison.json').read_text())
    index,_=load_bundle(bundle)
    selected=Path(comparison['selected'])
    if index['sha256']!=comparison['bundle'] or file_sha256(selected)!=comparison['selected_sha256']:
        raise ValueError('selected checkpoint or new corpus changed')
    # Interrupted exposure counts; no old test split is ever instantiated.
    save_json(out/'new-test-exposure.json',dict(bundle=index['sha256'],checkpoint_sha256=comparison['selected_sha256']))
    on_exposure()  # Persist consumption before reading any test labels.
    result=evaluate(load_model(selected,device=device),TrickDataset(bundle,'test',campaign_only=True),
                    device=device,batch_size=4)
    save_json(out/'new-test-results.json',result)
    return result['summary']
