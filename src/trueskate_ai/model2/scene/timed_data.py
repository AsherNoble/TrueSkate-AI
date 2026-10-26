"""Causal complete-plan labels from the original demonstrated touch timeline."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import numpy as np
from .plan import Plan, HORIZON_MS, compile_plan
from .sequence import Sequence
from .observation import sample_indices, prepare
from .labelling import video_times
from trueskate_ai.research.audit_video import _decode_source_frames

SCHEMA = 'scene_dataset_v3'


def select_target(anchor, proposals, eligible, visible_end):
    """Never skip an invalid upcoming proposal when deciding whether to pause."""
    horizon = HORIZON_MS/1000
    if any(p['onset_s'] <= anchor < p['end_s'] for p in proposals):
        return None
    upcoming = sorted((p for p in proposals if p['onset_s'] > anchor), key=lambda p:p['onset_s'])
    if upcoming and upcoming[0]['onset_s'] <= anchor+horizon+1e-9:
        first = upcoming[0]
        if first['id'] not in eligible:
            return None
        target = eligible[first['id']]
        return Plan(round((target['onset_s']-anchor)*1000), Sequence.from_dict(target['sequence'])), first['id']
    if anchor+horizon <= visible_end+1e-9:
        return Plan(HORIZON_MS), None
    return None


def validate_plan_row(row):
    plan = Plan.from_dict(row['plan'])
    compile_plan(plan)
    anchor = row['observation_times'][-1]
    if abs(anchor-row['anchor_s']) > 1e-9:
        raise ValueError('timing must use the last actual input frame')
    start, end = row['gameplay_range_s']
    future_end = anchor+.5 if plan.sequence is None else row['episode_end_s']
    if min(row['observation_times']) < start or future_end > end+1e-9:
        raise ValueError('plan extends beyond observed clean gameplay')
    if plan.sequence is not None:
        if not anchor < row['first_touch_s'] <= anchor+.5+1e-9:
            raise ValueError('gesture must start after input within the horizon')
        if abs(row['first_touch_s']-anchor-plan.delay_ms/1000) > .000501:
            raise ValueError('initial delay differs from demonstrated touch')
        if json.dumps(row.get('sequence'),sort_keys=True) != json.dumps(plan.sequence.to_dict(),sort_keys=True):
            raise ValueError('plan must retain the complete sequence')
    elif row.get('sequence') is not None:
        raise ValueError('pause-only row cannot contain gestures')
    for a,b in row['excluded_intervals_s']:
        if min(row['observation_times']) < b and future_end >= a:
            raise ValueError('plan crosses excluded or uncertain gameplay')
    proposals = row['proposed_intervals']
    if any(p['onset_s'] <= anchor < p['end_s'] for p in proposals):
        raise ValueError('observation is inside an ongoing proposed sequence')
    first = min((p for p in proposals if p['onset_s'] > anchor), key=lambda p:p['onset_s'], default=None)
    if plan.sequence is None:
        if first and first['onset_s'] <= anchor+.5+1e-9:
            raise ValueError('pause hides a proposed sequence')
    elif first is None or first['id'] != row['target_episode']:
        raise ValueError('target skips an upcoming proposed sequence')


def build_timed_dataset(raw_path, review_path, out, view='raw', gameplay_review=None):
    from .data import read_json, write_json, validate_review, chosen_episode, contaminated, raw_labels_authorized, validate_dataset
    if view not in ('raw','assisted'): raise ValueError('view must be raw or assisted')
    from .boundaries import prepare_review
    raw = read_json(raw_path)
    original_review = read_json(review_path)
    raw, review = prepare_review(raw, original_review)
    review = validate_review(raw, review)
    regions_review = read_json(gameplay_review) if gameplay_review else original_review
    regions = regions_review.get('gameplay_ranges', [])
    sources = {r['id']:r for r in raw['recordings']}
    if any(r.get('park')!='The Workshop' or not r.get('device') or r.get('origin') not in ('human','executor') for r in sources.values()):
        raise ValueError('honest Workshop/device/origin provenance required')
    if any(r.get('recording') not in sources for r in regions+regions_review.get('excluded_ranges',[])):
        raise ValueError('gameplay review references an unknown original recording')
    reviews = {r['id']:r for r in review['episodes']}
    proposals, eligible, coverage = defaultdict(list), {}, []
    rejected_sources={ep['recording'] for ep in raw['episodes'] if reviews[ep['id']]['verdict']!='usable'
                      or 'no_predicted_touches' in ep.get('flags',[])}
    for ep in raw['episodes']:
        source, assessed = sources[ep['recording']], reviews[ep['id']]
        chosen, provenance = chosen_episode(ep, assessed, view)
        record = dict(id=ep['id'], split=source['split'], verdict=assessed['verdict'],
                      reviewer=assessed.get('reviewer','human'), behavior=assessed.get('behavior',''), flags=ep['flags'], included=False)
        coverage.append(record)
        if ep['recording'] in rejected_sources:record['excluded']='recording contains rejected or missing labels'
        # Corrected boundaries may extend a proposal. Keep the union as an
        # uncertain span when they move; never label activity in that union a pause.
        proposal = dict(id=ep['id'], onset_s=float(ep['onset_s']), end_s=float(ep['end_s']))
        if chosen is not None:
            proposal.update(onset_s=min(proposal['onset_s'],chosen['onset_s']),
                            end_s=max(proposal['end_s'],chosen['end_s']))
        if not all(math.isfinite(proposal[k]) for k in ('onset_s','end_s')) or not 0<=proposal['onset_s']<proposal['end_s']:
            raise ValueError('uncertain proposed action span; cannot infer pauses for this source')
        proposals[ep['recording']].append(proposal)
        try:
            if chosen is None: raise ValueError('raw labels not usable in this view')
            if contaminated(source['video']): raise ValueError('contaminated source')
            if chosen['onset_s'] != proposal['onset_s']: raise ValueError('uncertain corrected start')
            if not isinstance(chosen.get('sequence'),dict): raise ValueError('no representable raw sequence')
            sequence = Sequence.from_dict(chosen['sequence'])
            compile_plan(Plan(0,sequence))
            actual_end = chosen['onset_s']+max(g.onset_ms+g.path.times_ms[-1] for g in sequence.gestures)/1000
            if abs(actual_end-chosen['end_s']) > .002: raise ValueError('complete sequence boundaries disagree')
            eligible[ep['id']] = dict(chosen, provenance='downstream_control' if source['origin']=='executor' else provenance,
                                      reviewer=assessed.get('reviewer','human'), behavior=assessed.get('behavior',''))
        except (ValueError,TypeError) as exc:
            record['excluded'] = str(exc)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows, seen, rejected = [], set(), Counter()
    for source in sources.values():
        if contaminated(source['video']) or source['id'] in rejected_sources: continue
        times = video_times(source['video'])
        exclusions = [(float(r['start_s']),float(r['end_s'])) for r in regions_review.get('excluded_ranges',[])
                      if r['recording']==source['id']]
        if any(not (math.isfinite(a) and math.isfinite(b) and 0<=a<b<=times[-1]) for a,b in exclusions):
            raise ValueError('invalid excluded gameplay interval')
        source_plans = []
        for region in (r for r in regions if r['recording']==source['id']):
            reviewer = region.get('reviewer_provenance',region.get('reviewer'))
            start,end = float(region['start_s']),float(region['end_s'])
            if reviewer not in ('human','agent') or not 0 <= start < end <= times[-1]:
                raise ValueError('clean gameplay needs explicit reviewer and original visible timestamps')
            decisions = list(np.arange(start+.2, end, .2))
            decisions += [p['onset_s'] for p in proposals[source['id']] if p['id'] in eligible]
            for t in sorted(set(decisions)):
                try:
                    indices = sample_indices(times,np.nextafter(t,-np.inf))
                    anchor = float(times[indices[-1]])
                    selected = select_target(anchor, proposals[source['id']], eligible, end)
                    if selected is None: continue
                    plan,target_id = selected
                    target = eligible.get(target_id,{})
                    row = dict(id=f'{source["id"]}-plan-{len(source_plans):05d}',
                        source_recording=source['source_recording'],source_video=source['video'],split=source['split'],
                        device=source['device'],park=source['park'],origin=source['origin'],
                        observation_times=times[indices].tolist(),decision_s=float(t),anchor_s=anchor,
                        first_touch_s=target.get('onset_s'),episode_end_s=target.get('end_s'),
                        plan=plan.to_dict(),sequence=plan.sequence.to_dict() if plan.sequence else None,
                        target_episode=target_id,kind='gesture' if plan.sequence else 'pause',
                        provenance=target.get('provenance','downstream_control' if source['origin']=='executor' else 'raw'),
                        reviewer=target.get('reviewer',reviewer),gameplay_reviewer=reviewer,
                        behavior=target.get('behavior',''),gameplay_range_s=[start,end],
                        excluded_intervals_s=exclusions,proposed_intervals=proposals[source['id']])
                    validate_plan_row(row)
                    future_end = anchor+.5 if plan.sequence is None else target['end_s']
                    visible = times[(times >= times[indices[0]]) & (times <= future_end)]
                    if len(visible)<2 or np.max(np.diff(visible)) > 1/30+.005:
                        raise ValueError('recording cut or missing frames in observed target interval')
                    key = (source['id'],tuple(indices),json.dumps(plan.to_dict(),sort_keys=True))
                    if key in seen: continue
                    seen.add(key);source_plans.append((indices,row))
                except (ValueError,OverflowError) as exc:
                    rejected[str(exc)]+=1
        # Decode original RGB once per source. Playback previews are never used.
        wanted,pending = defaultdict(list),defaultdict(dict)
        for number,(indices,_) in enumerate(source_plans):
            for i in indices: wanted[int(i)].append(number)
        counter = [0]
        def inspect(frame):
            i=counter[0];counter[0]+=1
            for number in wanted.get(i,[]):
                indices,row=source_plans[number]
                pending[number][i]=frame.copy()
                if len(pending[number])==len(set(indices)):
                    filename=f'observation-{len(rows):05d}.npz'
                    np.savez_compressed(out/filename,frames=prepare([pending[number][int(j)] for j in indices]),times=times[indices])
                    row['observation']=filename;rows.append(row);del pending[number]
        if source_plans:
            _decode_source_frames(source['video'],times,keep=False,inspect=inspect)
            if pending: raise ValueError('incomplete original frame extraction')
        print(f'{source["id"]}: {len(source_plans)} complete planning examples',flush=True)
    sequences = [Sequence.from_dict(r['sequence']) for r in rows if r['sequence'] is not None]
    for record in coverage:
        record['planning_examples']=sum(r['target_episode']==record['id'] for r in rows)
        record['included']=record['planning_examples']>0
        if not record['included']: record.setdefault('excluded','no clean causal planning observation')
    counts={split:dict(Counter(r['kind'] for r in rows if r['split']==split)) for split in ('train','validation')}
    write_json(out/'coverage.json',dict(episodes=coverage,counts=counts,rejected=dict(rejected)))
    if any(not counts[split].get(kind) for split in counts for kind in ('pause','gesture')):
        raise ValueError(f'pause-only and gesture-bearing plans required in both splits: {counts}; see coverage.json')
    manifest=dict(schema=SCHEMA,view=view,capacity=dict(max_gestures=max(len(s.gestures) for s in sequences),
        max_segments=max(len(g.path.points)-1 for s in sequences for g in s.gestures)),
        episodes=rows,coverage=coverage,plan_counts=counts,raw=str(Path(raw_path).resolve()),review=str(Path(review_path).resolve()),
        gameplay_review=str(Path(gameplay_review).resolve()) if gameplay_review else str(Path(review_path).resolve()),
        plan_contract=dict(horizon_ms=HORIZON_MS,observation_stride_ms=200,timing_anchor='last_actual_input_frame',
                           pause_delay_loss=False,complete_sequences=True))
    if raw_labels_authorized(review): manifest['raw_label_authorization']=review['raw_label_authorization']
    validate_dataset(manifest,out)
    write_json(out/'dataset.json',manifest)
    return manifest
