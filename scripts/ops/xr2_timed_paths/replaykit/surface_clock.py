"""Explore ReplayKit buffer generation clocks against independently presented marker IDs.

The native movie can limit observation to markers actually visible while both
recorders were running. Its frames' timestamps never set the source correction.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ..acquisition_clock import digest, load
from .analyze import distinct_native_frames, native_grids, read_samples
from ..game_witness import fit_bookends


def surface_samples(folder):
    path = folder/'broadcast'/'samples.jsonl'
    samples, stream = read_samples(path)
    raw = {r['sequence']:r for r in map(json.loads, path.read_text().splitlines())}
    if raw[0].get('buffer_metadata') != 'surface-clock-v1':
        raise ValueError('source lacks measured IOSurface generations')
    observations = []
    generations = defaultdict(set)
    mutated = 0
    for sample in samples:
        row = raw[sample['seq']]
        surface = row.get('surface')
        if not surface:
            continue
        if len(surface) != 3 or any(type(v) is not int or not 0<=v<2**32 for v in surface):
            raise ValueError('invalid IOSurface ID or seed')
        sid, before, after = surface
        if before != after:
            mutated += 1
            continue
        key = (sid, before)
        generations[key].add(row['cells'])
        observations.append(dict(sample, key=key, state=(sid,2*before-sample['seq'])))
    conflicting = {key for key, values in generations.items() if len(values)>1}
    observations = [s for s in observations if s['key'] not in conflicting]
    return observations, dict(stream, mutated_reads=mutated, inconsistent_generations=len(conflicting))


def marker_periods(path):
    rows = list(map(json.loads,path.read_text().splitlines()))
    if len({r['run'] for r in rows}) != 1 or sum(r['kind']=='started' for r in rows)!=1:
        raise ValueError('missing or mixed physical helper log')
    events = [r for r in rows if r['kind'] in ('active','inactive')]
    if [r['kind'] for r in events] not in (['active','inactive'], ['active','inactive','active','inactive']):
        raise ValueError('incomplete marker foreground period')
    times = {r['frame_id']:r['presented_uptime_s'] for r in rows if r['kind']=='presented'}
    if len(times)!=sum(r['kind']=='presented' for r in rows):
        raise ValueError('duplicate independent presentation code')
    periods = [(events[i]['uptime_s'],events[i+1]['uptime_s']) for i in range(0,len(events),2)]
    return times, periods


def calibrate(observations, times, periods, bounds=None):
    # Each source sample represents an image. A Metal code that stayed on screen after a
    # missed refresh cannot distinguish the two instants. Require the two surrounding
    # actual presentations to identify a regularly refreshed reference frame.
    by_state = defaultdict(list)
    for s in observations:
        c = s['code']
        if c is None or any(times.get(i,0)<=0 for i in (c-1,c,c+1)):
            continue
        t = times[c]
        if not (.012 <= t-times[c-1] <= .022 and .012 <= times[c+1]-t <= .022):
            continue
        if abs(s['callback']-t)>.12:
            continue
        for phase,(start,end) in enumerate(periods):
            if start<=times[c-1] and times[c+1]<=end and (bounds is None or bounds[phase][0]<=c<=bounds[phase][1]):
                by_state[s['state']].append((phase,c,t,s['pts_s']))
    model, output = {}, {}
    for state, measurements in sorted(by_state.items()):
        all_fit, held, phase_fits = [], [], {}
        for phase in range(len(periods)):
            block = [r for r in measurements if r[0]==phase]
            codes = sorted({r[1] for r in block})
            if len(codes)<9:
                continue
            middle = set(codes[len(codes)//3:2*len(codes)//3])
            fit = [t-pts for _,c,t,pts in block if c not in middle]
            all_fit.extend(fit)
            held.extend(t-pts for _,c,t,pts in block if c in middle)
            phase_fits[phase] = float(np.median(fit))
        if not phase_fits:
            continue
        offset = float(np.median(all_fit))
        errors = abs(np.array(held)-offset)
        name = f'{state[0]}:{state[1]}'
        covered = len(phase_fits)==len(periods)
        max_error = float(max(errors))
        max_bias = max(abs(v-offset) for v in phase_fits.values())
        output[name] = dict(fit=len(all_fit),heldout=len(held),phase_offset_ms={p:v*1000 for p,v in phase_fits.items()},
                            offset_ms=1000*offset,max_heldout_ms=max_error*1000,max_phase_bias_ms=max_bias*1000,
                            spans_both_bookends=covered and len(periods)==2)
        # A bad, observed state cannot be hidden by selecting only the good states in a positive diagnostic.
        if covered:
            model[state] = (offset,max(max_error,max_bias))
    return model,output


def deduplicate(observations, model):
    groups = defaultdict(list)
    for s in observations:
        if s['state'] in model:
            offset, bound=model[s['state']]
            groups[s['key']].append((s['pts_s']+offset,bound,s))
    result = []
    for values in groups.values():
        lo=min(t-b for t,b,s in values)
        hi=max(t+b for t,b,s in values)
        s=values[0][2]
        result.append(dict(s, time=(lo+hi)/2, bound=(hi-lo)/2))
    return sorted(result,key=lambda s:s['time'])


def analyze(folder, native=False):
    observations, stream = surface_samples(folder)
    times, periods = marker_periods(folder/'phone.jsonl')
    bounds = None
    if native:
        if len(periods)!=2:
            raise ValueError('no complete pair of physical marker periods')
        export = load(folder/'export.json')
        movie = folder/'native.mp4'
        if (export['uuid'].upper()!=load(folder/'recording.json')['uuid'].upper() or
                export['bytes']!=movie.stat().st_size or export['sha256']!=digest(movie)):
            raise ValueError('native export identity or bytes changed')
        native_fit,(_,_,opening,closing,_)=fit_bookends(folder,5000)
        bounds=[(min(f[2] for f in block),max(f[2] for f in block)) for block in (opening,closing)]
    model,states=calibrate(observations,times,periods,bounds)
    out=dict(stream=stream,states=states,periods=len(periods),method='per-surface, per-generation source PTS correction',
             status='exploratory marker calibration',training_admission=False)
    if not native:
        return out
    # Verify the source-only correction on separately captured pixels in the game. All
    # time differences are reported, including any counterexamples to the correction.
    pts,grids=native_grids(folder/'native.mp4')
    clock=native_fit['marker_fit']
    source=[s for s in deduplicate(observations,model) if periods[0][1]<s['time']<periods[1][0]]
    matched=distinct_native_frames([s['grid'] for s in source],grids)
    unique=[(s,int(j)) for s,j in zip(source,matched) if opening[-1][0]<j<closing[0][0]]
    rows=[]
    inversions=0
    previous=None
    for s,j in unique:
        target=clock['phone_origin_s']+(pts[j]-clock['native_origin_s'])*clock['phone_seconds_per_video_second']
        if previous is not None and j<previous:
            inversions+=1
        previous=j
        rows.append(dict(packet=s['seq'],frame=j,phone_s=s['time'],native_s=float(target),
                         difference_ms=float((s['time']-target)*1000),source_bound_ms=1000*s['bound']))
    pairs = []
    for a,b in zip(rows,rows[1:]):
        dt = b['phone_s']-a['phone_s']
        if b['frame'] == a['frame']+1 and .012<=dt<=.022 and .012<=b['native_s']-a['native_s']<=.022:
            bound = max(abs(v['difference_ms'])+v['source_bound_ms'] for v in (a,b))
            pairs.append(dict(first_frame=a['frame'], second_frame=b['frame'],
                              observed_bound_ms=bound+clock['heldout_max_absolute_ms']))
    out.update(native_marker_max_ms=clock['heldout_max_absolute_ms'],matched=rows,moving_order_reversals=inversions,
               pairs=pairs,pairs_within_5_ms=sum(p['observed_bound_ms']<=5 for p in pairs),
               exceeds_source_budget=any(s['max_heldout_ms']>5 for s in states.values()),
               status='exploratory moving-frame comparison')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--native',action='store_true')
    args=p.parse_args()
    print(json.dumps(analyze(args.run,args.native),indent=2,allow_nan=False))
