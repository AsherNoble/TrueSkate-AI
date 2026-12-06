#!/usr/bin/env python3
"""Build finite 50-clip pilot, then either 550 bulk or 240 broad + 310 finish.

Plan index is the output of build_recursive_pico_plans.py. Park inputs are an
explicit JSON mapping of exact park names to park_reference and
display_cadence_qualification paths on the rig. No capture or upload occurs.
"""
import argparse
from pathlib import Path

from collect_timed_pico_capture import load, save, verify_plan
from trueskate_ai.collection.skateboards import PARKS, SLOTS, pilot_quotas, quotas


def targets(phase):
    pilot=pilot_quotas()
    if phase=='pilot':
        return pilot
    initial=quotas(pilot)
    if phase=='broad':
        # The pilot already covers six Inbound board conditions. Bring in the
        # four other parks before deepening coverage, so training can start early.
        return [dict(park=park,skateboard=slot,clips=10) for park in PARKS[1:] for slot in SLOTS]
    if phase not in ('bulk','finish'):
        raise ValueError('unsupported recursive collection phase')
    return [dict(park=park,skateboard=slot,
                 clips=20-initial.get((park,slot),0)-(10 if phase=='finish' and park!=PARKS[0] else 0))
            for park in PARKS for slot in SLOTS]


def build(index, park_inputs, phase, plans_dir=None, *, validate=True):
    goals=targets(phase)
    pool='pilot' if phase=='pilot' else 'bulk'
    plans={k:iter(index[pool][k]) for k in ('train','validation','test')}
    seen=set()
    rows=[]
    for block,goal in enumerate(targets(pool)):
        park,slot=goal['park'],goal['skateboard']
        # Early independent validation, and at least one test row in the pilot
        # if every recording yields three clips. Remaining rows are spare plans.
        if phase=='pilot':
            order=('train','validation','test','train','train','train') if block==5 else (
                'train','train','validation','test','train','train')
        else:
            # Four-clip captures can fill a 20-clip cell after five recordings.
            # Inbound only has 11/12 clips left after its pilot, so put test
            # in its first three. The 10-clip broad/finish scheme partitions
            # each other six-row half: validation in the first three broad
            # rows, test in the first three finish rows. Keep 8/2/2 spares.
            first=(('train','validation','test','train','train','train')
                   if park==PARKS[0] else
                   ('train','train','validation','test','train','train'))
            order=first+('train','test','train','validation','train','train')
        for position,split in enumerate(order):
            source=next(plans[split],None)
            if not source or source['split']!=split or source['seed'] in seen:
                raise ValueError('missing unique plan in requested split pool')
            seen.add(source['seed'])
            # Broad + finish partition the same bulk plan pool without replay.
            # Choose either the combined bulk manifest or these two stages.
            if phase=='broad' and (park==PARKS[0] or position>=6):
                continue
            if phase=='finish' and park!=PARKS[0] and position<6:
                continue
            inputs=park_inputs[park]
            if set(inputs)!={'park_reference','display_cadence_qualification'} or not all(
                isinstance(v,str) and v for v in inputs.values()):
                raise ValueError('each park needs its own explicit reference and moving diagnostic')
            path=Path(source['plan'])
            if validate:
                plan=load(path)
                verify_plan(plan)
                if plan['split']!=split or plan['seed']!=source['seed']:
                    raise ValueError('plan identity differs from index')
            target=Path(plans_dir)/path.name if plans_dir else path.resolve()
            rows.append(dict(id=source['id'],plan=str(target),park=park,skateboard=slot,**inputs))
    if any(next(p,None) is not None for p in plans.values()):
        raise ValueError('unexpected extra schedules in split pools')
    if len({row['id'] for row in rows})!=len(rows):
        raise ValueError('duplicate recording ID')
    return dict(schema='pico-timed-capture-campaign-v1',quotas=goals,recordings=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schedule-index',type=Path,required=True)
    p.add_argument('--park-inputs',type=Path,required=True)
    p.add_argument('--phase',choices=('pilot','bulk','broad','finish'),required=True)
    p.add_argument('--plans-dir',type=Path,help='remote destination of the indexed plan JSON files')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        p.error('refusing to replace an existing manifest')
    result=build(load(args.schedule_index),load(args.park_inputs),args.phase,args.plans_dir)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    save(args.out,result)
    print(f'{len(result["recordings"])} finite plans for {sum(q["clips"] for q in result["quotas"])} admitted clips: {args.out}')


if __name__=='__main__':
    main()
