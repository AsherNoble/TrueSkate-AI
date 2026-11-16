#!/usr/bin/env python3
"""Verify a rebuilt corpus against its source inventory and report training readiness."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from trueskate_ai.model1 import pico_clips as pc
from trueskate_ai.collection.pico_trajectory import reconstruct


def summary(evidence, bundle):
    inventory=json.loads((evidence/'source-inventory.json').read_text())['recordings']
    # Every admitted original must be an exact copy, never a partially pulled movie.
    verified=0
    for row in inventory:
        if not row['passed']:continue
        root=evidence/'source'/row['recording'].split('/')[0]
        for name, info in row['files'].items():
            p=root/name
            if p.stat().st_size!=info['bytes'] or pc.file_hash(p)!=info['sha256']:
                raise ValueError(f'source copy differs: {row["recording"]}/{name}')
        verified+=1
    collection_failures=[]
    for root in sorted((evidence/'source').glob('soak-*')):
        for line in (root/'events.jsonl').read_text().splitlines():
            event=json.loads(line)
            if event.get('event')=='segment' and not event.get('ok'):
                error=event.get('error','unknown collection failure')
                category=next((key for key in ('short video','disarm','foreground','corrupt','timeout','pull','player') if key in error.lower()),'other collection failure')
                collection_failures.append(dict(recording=f'{root.name}/{event["name"]}',reason=error,category=category))
    rows=[]
    for p in sorted((evidence/'candidate').glob('part-*/results.jsonl')):
        rows.extend(json.loads(line) for line in p.read_text().splitlines())
    expected={r['recording'] for r in inventory if r['passed']}
    if {r['recording'] for r in rows}!=expected or len(rows)!=len(expected):
        raise ValueError('rebuild did not account for every passed source recording exactly once')
    identity=pc.bundle_hash(bundle)  # includes one complete content validation
    index=json.loads((bundle/'bundle.json').read_text())
    diagnostics=[json.loads(p.read_text()) for p in (evidence/'candidate').glob('part-*/diagnostics/*/*/alignment.json')]
    reconstructed=[d['reconstruction'] for d in diagnostics if 'reconstruction' in d]
    supplements=[]
    for d in diagnostics:
        if 'reconstruction' not in d:
            try:
                check=reconstruct(json.loads(Path(d['source']).read_text()))[-1]
                reconstructed.append(check)
                supplements.append(dict(source=d['source'],ok=True,**check))
            except (ValueError,KeyError,TypeError) as exc:
                supplements.append(dict(source=d['source'],ok=False,reason=str(exc)))
    (evidence/'reconstruction-supplement.json').write_text(json.dumps(supplements,indent=2)+'\n')
    fitted=[d['fit'] for d in diagnostics if d['fit']['ok']]
    families=Counter();source_families=Counter();by_split=defaultdict(Counter)
    for entry in index['recordings']:
        recording=entry['recording'];root,name=recording.split('/')
        meta=json.loads((evidence/'source'/root/f'{name}.json').read_text())
        _,_,source_contacts,_=reconstruct(meta)
        states,times,contacts,_=pc.read_labels(bundle/entry['labels'])
        # Contacts stay in finger/time order across the same affine clock mapping.
        family=[]
        for finger,down,up in source_contacts:
            matches=[g for g in meta['gestures'] if g['finger']==finger and
                     abs((meta['player']['first_tick']+g['down_tick'])/60-down)<.003]
            if len(matches)>1:raise ValueError('ambiguous gesture family')
            family.append(matches[0].get('family','straight') if matches else 'reset')
        source_families.update(family)
        for start in entry['starts']:
            t0,t1=times[start],times[start+pc.FRAME_COUNT-1]
            for i,(finger,down,up) in enumerate(contacts):
                if finger==0 and down<=t1 and up>t0:
                    families[family[i]]+=1;by_split[entry['split']][family[i]]+=1
    if sum(families.values())!=sum(e['gestures'] for e in index['recordings']):
        raise ValueError('source contact counts disagree with training gesture counts')
    # CPU input/target compatibility only; no model and no research-test evaluation.
    from tempfile import TemporaryDirectory
    import shutil
    cpu={}
    for split in ('train','validation'):
        entries=[e for e in index['recordings'] if e['split']==split]
        if not entries:raise ValueError(f'no corrected {split} recording')
        entry=entries[0]
        # Stage one complete recording in isolation rather than expand the whole corpus.
        with TemporaryDirectory(prefix='pico-cpu-') as temp:
            stage=Path(temp)/'store';(stage/'frames').mkdir(parents=True);(stage/'labels').mkdir()
            shutil.copyfile(bundle/entry['frames'],stage/entry['frames'])
            shutil.copyfile(bundle/entry['labels'],stage/entry['labels'])
            (stage/'bundle.json').write_text(json.dumps(index|dict(recordings=[entry])))
            local=pc.expand(stage,Path(temp)/'expanded')
            item=pc.PicoClipDataset(local,split,limit=1)[0]
            cpu[split]=dict(recording=entry['recording'],video_shape=list(item['video'].shape),
                            target_shape=list(item['xy'].shape),gesture_count=int(item['count']))
    reasons=Counter(r['reason'] for r in rows if not r['ok'])
    no_clips=sum(r['ok'] and not r.get('clips',0) for r in rows)
    if no_clips: reasons['no admissible single-finger clips']=no_clips
    expected_bundle={r['recording'] for r in rows if r['ok'] and r.get('clips',0)}
    if {e['recording'] for e in index['recordings']}!=expected_bundle:
        raise ValueError('bundle does not match accepted recording results')
    report=dict(source_verified_recordings=verified,source_recordings=len(inventory),
        source_failed_collection=sum(not r['passed'] for r in inventory),
        collection_rejection_reasons=dict(Counter(r['category'] for r in collection_failures)),
        collection_failed_recordings=collection_failures,rebuilt=len(rows),
        labelled=sum(r['ok'] for r in rows),accepted=len(index['recordings']),rejected=len(rows)-len(index['recordings']),
        rejection_reasons=dict(reasons),
        bundle_identity=identity,bundle_version=index['version'],splits=index['counts'],
        source_contacts_by_family=dict(source_families),target_gesture_occurrences_by_family=dict(families),
        target_families_by_split={s:dict(c) for s,c in by_split.items()},cpu_loading=cpu,
        reconstruction=dict(checked_recordings=len(reconstructed),
            max_execution_error_us=max(d['max_execution_error_us'] for d in reconstructed)),
        alignment=dict(accepted_recordings=len(fitted),
            p90_gesture_residual_ms_quantiles=np.percentile([f['p90_gesture_residual_ms'] for f in fitted],[0,50,90,100]).tolist(),
            observations=sum(d['fit'].get('observations',0) for d in diagnostics),
            rejected_observations=sum(len(d['fit'].get('rejected_observations',[])) for d in diagnostics)),
        training_ready=True,paid_training=False)
    (evidence/'completion.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence',type=Path);p.add_argument('--bundle',type=Path,required=True)
    a=p.parse_args();print(json.dumps(summary(a.evidence,a.bundle),indent=2))
