"""Compare early and delayed pixels for the same callback, source PTS, and helper presentation log."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import uuid

import numpy as np

from .analyze import decode_cells, fit_source, read_samples, source_clock_failure
from ..acquisition_clock import digest
from ..workshop_bookends import lifecycle_windows


def _jsonl(path):
    with path.open() as f:
        records = []
        for line in f:
            if len(records)>=5000 or len(line)>4096:
                raise ValueError('excessive paired-read evidence')
            records.append(json.loads(line))
    return records


def _ranges(values):
    if not values:
        return None
    return dict(zip(('min','median','p95','max'),np.percentile(values,[0,50,95,100]).tolist()))


def _outcomes(samples, present, windows):
    by_phase = {}
    adjacent_offsets={}
    for window in windows:
        lo, hi = window['start_uptime_s'], window['end_uptime_s']
        group = [r for r in samples if lo<=r['callback']<=hi]
        valid = [r for r in group if r['code'] in present and lo<=present[r['code']]<=hi]
        edges = Counter()
        offsets=[]
        for old,new in zip(valid,valid[1:]):
            change = new['code']-old['code']
            if new['seq']!=old['seq']+1 or new['pts_s']-old['pts_s']>.025:
                edges['gapped_pairs']+=1
                if change<0: edges['reversals_across_gaps']+=1
            else:
                if change>0:
                    offsets.append(1000*(present[new['code']]-new['pts_s']))
                if change<0: edges['reversals']+=1
                elif change==0: edges['repeats']+=1
                elif change==1: edges['single_advances']+=1
                else: edges['jumps_over_presentations']+=1
        by_phase[window['role']] = dict(frames=len(group), logged_marker_ids=len(valid),edges=dict(edges),
            presented_minus_original_pts_ms=_ranges([1000*(present[r['code']]-r['pts_s']) for r in valid]))
        adjacent_offsets[window['role']]=offsets
    if all(adjacent_offsets.get(k) for k in ('opening','closing')):
        a,b=(np.asarray(adjacent_offsets[k]) for k in ('opening','closing'))
        by_phase['fixed_offset_crosscheck']=dict(opening_median_ms=float(np.median(a)),closing_median_ms=float(np.median(b)),
            worst_opposite_phase_ms=float(max(np.max(np.abs(b-np.median(a))),np.max(np.abs(a-np.median(b))))))
    return by_phase


def _read_pairs(folder):
    main, side = folder/'samples.jsonl',folder/'read-pairs.jsonl'
    records, pairs = _jsonl(main),_jsonl(side)
    early, receipt = read_samples(main)
    start = next(r for r in records if r['kind']=='start')
    end = next(r for r in records if r['kind']=='end')
    target = start.get('delayed_read_ms')
    if (start.get('delayed_read_schema')!='xr2-paired-buffer-read-v1' or type(target) is not int
            or not 1<=target<=10 or not math.isfinite(start['uptime'])):
        raise ValueError('stream did not announce the bounded delayed read')
    original = {r['sequence']:r for r in records if r['kind']=='video'}
    source = {r['seq']:r for r in early}
    totals = end['delayed_totals']
    if (any(type(totals.get(k)) is not int or totals[k]<0 for k in
            ('attempted','sent','encoding_failures','send_failures','expired_or_finished'))
            or totals['attempted']!=sum(totals[k] for k in ('sent','encoding_failures','send_failures','expired_or_finished'))
            or totals['attempted']!=end['sequence']-1):
        raise ValueError('sender end counts disagree with the main callback sequence')
    expected_stream = uuid.UUID(receipt['stream'])
    seen = {}
    observations, late = [], []
    generation_counts = Counter()
    statuses = Counter()
    repeated = Counter()
    late_begin, late_end = [], []
    reordered = 0
    high = 0
    for r in pairs:
        seq = r['sequence']
        if (r['kind']!='delayed_read' or uuid.UUID(r['stream'])!=expected_stream or type(seq) is not int
                or not 1<=seq<end['sequence']):
            raise ValueError('foreign or invalid paired-read identity')
        if seq in seen:
            if seen[seq]!=r: raise ValueError('conflicting duplicate delayed-read packet')
            repeated[seq]+=1
            continue
        seen[seq]=r
        reordered += int(seq<high)
        high=max(high,seq)
        status=r.get('status')
        if status not in ('read','overran','missed','unsupported'):
            raise ValueError('unknown delayed read outcome')
        statuses[status]+=1
        if seq not in source:
            continue
        orig, sample = original[seq], source[seq]
        if r['source_pts']!=[orig[k] for k in ('pts','scale','flags','epoch')]:
            raise ValueError('side and original raw CMTime differ')
        t = r['read_uptimes_s']
        if (len(t)!=4 or not all(type(s) in (int,float) and math.isfinite(s) for s in t)
                or not sample['callback']<=t[0]<=t[1]<=t[2]<=t[3]):
            raise ValueError('invalid same-callback read interval')
        late_begin.append(1000*(t[2]-sample['callback']))
        late_end.append(1000*(t[3]-sample['callback']))
        if status=='read' and (t[2]<sample['callback']+target/1000-1e-9
                or t[3]>min(sample['callback']+.012,start['uptime']+60.)+1e-9):
            raise ValueError('claimed on-time delayed read missed its observed callback deadline')
        if status!='missed':
            a,b=orig['surface'],r['surface']
            if (a is None)!=(b is None) or a is not None and a[0]!=b[0]:
                raise ValueError('the two reads have different backing surfaces')
        if status!='read': continue
        code, grid = decode_cells(r['cells'])
        late.append(dict(sample,code=code,grid=grid))
        early_surface, late_surface=orig['surface'],r['surface']
        if early_surface is not None:
            generation_counts['surface_pairs']+=1
            generation_counts['seed_changed_during_early_read']+=int(early_surface[1]!=early_surface[2])
            generation_counts['seed_changed_between_reads']+=int(early_surface[2]!=late_surface[1])
            generation_counts['seed_changed_during_delayed_read']+=int(late_surface[1]!=late_surface[2])
        observations.append(dict(sequence=seq,original_pts_s=sample['pts_s'],early_code=sample['code'],
                                 delayed_code=code,changed_fingerprint=orig['cells']!=r['cells'],
                                 early_surface=early_surface,delayed_surface=late_surface,
                                 delayed_read_after_callback_ms=[1000*(s-sample['callback']) for s in t[2:]]))
    late.sort(key=lambda r:r['seq'])
    paired_early=[source[r['seq']] for r in late]
    source_ids=set(source)
    report=dict(schema='xr2-delayed-read-comparison-v1',training_admission=False,target_ms=target,
                original_stream=receipt,sender_totals=totals,side_packets=len(pairs),unique_side_packets=len(seen),
                side_packets_missing_after_send=totals['sent']-len(seen),duplicates=sum(repeated.values()),
                side_packet_reordering=reordered,original_without_side=len(source_ids-seen.keys()),
                side_without_original=len(seen.keys()-source_ids),side_status=dict(statuses),
                qualified_pairs=len(late),unpaired_main_frames=len(early)-len(late),
                delayed_begin_after_callback_ms=_ranges(late_begin),delayed_end_after_callback_ms=_ranges(late_end),
                changed_fingerprints=sum(r['changed_fingerprint'] for r in observations),
                surface_seed_observations=dict(generation_counts))
    rawpts = np.asarray([r['pts_s'] for r in early])
    delta = np.diff(rawpts)
    report['original_source_delta_ms'] = _ranges((1000*delta).tolist())
    report['original_pts_gaps_over_25ms'] = int(np.sum(delta>.025))
    if report['side_packets_missing_after_send']<0:
        raise ValueError('more distinct paired datagrams than reported sent')
    return report, early, paired_early, late, observations


def stable_delayed_samples(folder):
    """On-time, unchanged-generation snapshots; original callback sequence/PTS preserve every hole."""
    report, early, paired_early, late, observations = _read_pairs(folder)
    stable = {row['sequence'] for row in observations if row['delayed_surface'] is not None
              and row['delayed_surface'][1] == row['delayed_surface'][2]}
    samples = [row for row in late if row['seq'] in stable]
    receipt = dict(report['original_stream'], delayed_sidecar_sha256=digest(folder/'read-pairs.jsonl'),
                   original_samples=len(early), stable_delayed_samples=len(samples),
                   source_method='within-callback delayed read', target_delay_ms=report['target_ms'])
    return samples, receipt


def compare(folder, phone_log):
    report, early, paired_early, late, observations = _read_pairs(folder)
    expected_stream = uuid.UUID(report['original_stream']['stream'])
    source = {row['seq']:row for row in early}
    if phone_log is not None:
        logs=[json.loads(line) for line in phone_log.read_text().splitlines()]
        if not logs: raise ValueError('empty helper log')
        proof=json.loads((folder.parent/'live-source-markers.json').read_text())
        intent=json.loads((folder.parent/'marker-intent.json').read_text())
        run=logs[0]['run']
        if proof.get('run')!=run or intent.get('run')!=run or uuid.UUID(proof['stream'])!=expected_stream:
            raise ValueError('helper presentations do not belong to the authenticated stream and capture run')
        windows=lifecycle_windows(phone_log,run)
        callbacks=[r for r in logs if r['kind']=='presented']
        present={}
        for r in callbacks:
            code,stamp=r['frame_id'],r['presented_uptime_s']
            if (type(code) is not int or code in present or not 0<=code<=65535 or
                    type(stamp) not in (int,float) or not math.isfinite(stamp) or stamp<0):
                raise ValueError('invalid helper presentation')
            present[code]=stamp
        present={c:t for c,t in present.items() if t>0}
        ordered=[present[c] for c in sorted(present)]
        if any(b<=a for a,b in zip(ordered,ordered[1:])):
            raise ValueError('helper presentation timestamps contradict frame order')
        report['markers']={}
        for label,samples in [('original_all',early),('original_paired',paired_early),('delayed_paired',late)]:
            result=_outcomes(samples,present,windows)
            try:
                fitted,_=fit_source(samples,phone_log)
                result['bookend_clock']=fitted
                result['clock_failure']=source_clock_failure(fitted,5000)
            except ValueError as exc:
                result['clock_failure']=str(exc)
            report['markers'][label]=result
        marker_changes=Counter()
        for r in observations:
            a,b=r['early_code'],r['delayed_code']
            if a in present and b in present and any(
                    w['start_uptime_s']<=present[a]<=w['end_uptime_s'] and
                    w['start_uptime_s']<=present[b]<=w['end_uptime_s'] and
                    w['start_uptime_s']<=source[r['sequence']]['callback']<=w['end_uptime_s'] for w in windows):
                marker_changes['newer' if b>a else 'older' if b<a else 'same']+=1
                if a!=b:
                    r.update(early_presented_uptime_s=present[a],delayed_presented_uptime_s=present[b],
                             logged_change_ms=1000*(present[b]-present[a]))
        report['same_buffer_marker_changes']=dict(marker_changes)
    report['changed_marker_pairs']=[r for r in sorted(observations,key=lambda r:r['sequence'])
                                    if r['early_code']!=r['delayed_code']]
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--broadcast',required=True,type=Path)
    parser.add_argument('--phone-log',type=Path)
    args=parser.parse_args()
    try:
        print(json.dumps(compare(args.broadcast,args.phone_log),allow_nan=False,indent=2))
    except (OSError,ValueError,KeyError,TypeError) as error:
        parser.exit(1,str(error)+'\n')
