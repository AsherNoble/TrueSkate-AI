#!/usr/bin/env python3
"""List original human demonstrations that have complete Model 1 source files."""
import argparse
from collections import Counter
import json
from pathlib import Path

from trueskate_ai.collection.pico_seed_library import human_catalog


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    rows=human_catalog(args.evidence_root)
    recordings=[]
    for r in rows:
        row={k:v for k,v in r.items() if k!='gestures'}
        strokes=r['gestures']
        row.update(gesture_count=len(strokes),path_count=len(strokes)-len(r['unplayable_indices']),
                   first_onset_s=min((g['onset_s'] for g in strokes),default=None),
                   last_release_s=max((g['release_s'] for g in strokes),default=None))
        recordings.append(row)
    summary=dict(recordings=len(rows),unique_original_videos=len({r['video_sha256'] for r in rows}),
                 gesture_rows=sum(r['gesture_count'] for r in recordings),
                 timed_paths=sum(r['path_count'] for r in recordings),
                 by_collection=dict(Counter(r['source_collection'] for r in rows)),
                 by_class=dict(Counter(r['source_class'] for r in rows)))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:
        json.dump(dict(schema='pico-human-source-catalog-v1',summary=summary,recordings=recordings),f,indent=2)
        f.write('\n')
    print(json.dumps(summary))


if __name__=='__main__':
    main()
