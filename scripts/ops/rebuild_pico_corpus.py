#!/usr/bin/env python3
"""Correct existing recordings in a separate tree, never mutate sources or train."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

from align_pico_motion import align
from label_pico_recordings import passed
from trueskate_ai.model1 import pico_clips as pc
from trueskate_ai.model1.curved.capture import file_sha256


def one(job):
    segment, out, drift, edges_root = job
    recording = f'{segment.parent.name}/{segment.stem}'
    folder = out/'diagnostics'/segment.parent.name/segment.stem
    row = dict(recording=recording, split=pc.split_for(recording), source=str(segment))
    try:
        if any((segment.parent/m).exists() or segment.with_suffix(m).exists() for m in pc.MARKERS):
            raise ValueError('source contamination marker')
        edges=edges_root/segment.parent.name/f'{segment.stem}.json' if edges_root else None
        if not align(segment,folder,drift,edges):
            report = json.loads((folder/'alignment.json').read_text())
            return row|dict(ok=False,reason=report['fit']['reason'],fit=report['fit'])
        destination = out/'labels'/segment.parent.name
        destination.mkdir(parents=True,exist_ok=True)
        label = destination/f'{segment.stem}.labels.npz'
        shutil.copyfile(folder/'labels.npz',label)
        # Builder uses the matching source video; symlink preserves original bytes.
        (destination/f'{segment.stem}.mp4').symlink_to(segment.with_suffix('.mp4').resolve())
        states,times,contacts,provenance = pc.read_labels(label)
        source,uncertainty = pc.source_labels(label)
        starts,rejected = pc.admitted_starts(states,times,contacts,source,uncertainty)
        gestures = json.loads(segment.read_text())['gestures']
        return row|dict(ok=True,labels=str(label),clips=len(starts),rejected_clips=rejected,
                        families=dict(Counter(g.get('family','straight') for g in gestures)),
                        source_identity=file_sha256(segment))
    except Exception as exc:
        folder.mkdir(parents=True,exist_ok=True)
        failure = row|dict(ok=False,reason=f'{type(exc).__name__}: {exc}')
        (folder/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
        return failure


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--jobs',type=int,choices=range(1,5),default=4)
    p.add_argument('--drift-ppm',type=float,default=-23.2)
    p.add_argument('--independent-edges-root',type=Path,help='withheld native-edge JSON files at <root>/<soak>/<segment>.json')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    sources=[s for root in a.roots for s in passed(root)]
    rows=[]
    with ProcessPoolExecutor(a.jobs) as pool:
        for row in pool.map(one,[(s,a.out,a.drift_ppm/1e6,a.independent_edges_root) for s in sources]):
            rows.append(row)
            with (a.out/'results.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
    summary=dict(recordings=len(rows),accepted=sum(r['ok'] for r in rows),
                 rejection_reasons=dict(Counter(r['reason'] for r in rows if not r['ok'])),
                 splits={s:dict(recordings=sum(r['ok'] and r['split']==s for r in rows),
                                clips=sum(r.get('clips',0) for r in rows if r['split']==s)) for s in pc.SPLITS},
                 families=dict(sum((Counter(r.get('families',{})) for r in rows if r['ok']),Counter())))
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
