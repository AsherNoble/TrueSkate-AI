"""Causal ACT/WAIT examples from explicitly reviewed gameplay intervals."""
from collections import defaultdict
import numpy as np
from .labelling import video_times
from .observation import prepare, sample_indices
from trueskate_ai.research.audit_video import _decode_source_frames


def validate_wait_row(row):
    if row.get('sequence') is not None or row.get('reviewer') not in ('human','agent'):
        raise ValueError('WAIT needs reviewed gameplay and no gesture target')
    start, end = row['gameplay_range_s']
    decision = row['decision_s']
    if not 0 <= start < decision <= end-.2+1e-9 or min(row['observation_times']) < start:
        raise ValueError('WAIT outside known gameplay/context')
    for a,b in row['excluded_intervals_s']:
        if not (decision < a-.2-1e-9 or min(row['observation_times']) > b+.2+1e-9):
            raise ValueError('WAIT overlaps an action or uncertain interval')


def add_wait_examples(manifest, out, raw, review):
    """No automatic gameplay assumptions: only reviewed ranges admit WAIT.

    Every proposal (including rejected/unsupported actions) blocks WAIT targets.
    Additional exclusions can mark uncertain action boundaries or menu intervals.
    """
    sources = {r['id']:r for r in raw['recordings']}
    blocked = defaultdict(list)
    for ep in raw['episodes']:
        blocked[ep['recording']].append((float(ep['onset_s']),float(ep['end_s'])))
    # Corrected actions can extend beyond the original predictions.
    for row in manifest['episodes']:
        row.update(kind='act', decision_s=row['first_touch_s'])
        blocked[next(k for k,v in sources.items() if v['video']==row['source_video'])].append(
            (row['first_touch_s'],row['episode_end_s']))
    for r in review.get('excluded_ranges',[]):
        if r['recording'] not in sources or not 0 <= r['start_s'] < r['end_s']:
            raise ValueError('invalid excluded gameplay range')
        blocked[r['recording']].append((float(r['start_s']),float(r['end_s'])))
    seen = set()
    for region in review.get('gameplay_ranges',[]):
        reviewer=region.get('reviewer_provenance',region.get('reviewer'))
        if reviewer not in ('human','agent') or region['recording'] not in sources:
            raise ValueError('gameplay range needs known recording and explicit reviewer')
        source=sources[region['recording']]
        times=video_times(source['video'])
        start,end=float(region['start_s']),float(region['end_s'])
        if not 0 <= start < end <= times[-1]:
            raise ValueError('gameplay range outside source timestamps')
        # Build observation indices first, then decode this region once. Never keep
        # an entire native minute in RAM for thousands of overlapping WAIT windows.
        plans=[]
        for t in np.arange(start+.2,end-.2, .2):
            key=(source['id'],round(float(t),6))
            if key in seen: continue
            try: indices=sample_indices(times,np.nextafter(t,-np.inf))
            except ValueError: continue
            row=dict(id=f"{source['id']}-wait-{round(t*1000):08d}",kind='wait',
                source_recording=source['source_recording'],source_video=source['video'],split=source['split'],
                decision_s=float(t),first_touch_s=None,episode_end_s=None,sequence=None,
                observation_times=times[indices].tolist(),provenance='downstream_control' if source['origin']=='executor' else 'raw',
                behavior='',reviewer=reviewer,gameplay_range_s=[start,end],excluded_intervals_s=blocked[source['id']])
            try: validate_wait_row(row)
            except ValueError: continue
            plans.append((indices,row)); seen.add(key)
        if not plans: continue
        # Chunking bounds native frame memory (~0.2 s per candidate), while using
        # one native decode per reviewed region rather than one per WAIT example.
        wanted=defaultdict(list)
        for number,(indices,row) in enumerate(plans):
            for i in indices: wanted[int(i)].append(number)
        pending=defaultdict(dict); counter=[0]
        def inspect(frame):
            i=counter[0]; counter[0]+=1
            for number in wanted.get(i,[]):
                indices,row=plans[number]
                pending[number][i]=frame.copy()
                if len(pending[number])==len(set(indices)):
                    images=[pending[number][int(j)] for j in indices]
                    filename=f"observation-{len(manifest['episodes']):05d}.npz"
                    np.savez_compressed(out/filename,frames=prepare(images),times=times[indices])
                    row['observation']=filename
                    manifest['episodes'].append(row)
                    del pending[number]
        _decode_source_frames(source['video'],times,keep=False,inspect=inspect)
        if pending: raise ValueError('incomplete WAIT frame extraction')
    manifest.update(schema='scene_dataset_v2', action_contract=dict(wait_interval_s=.2,
        threshold=.5,sequence_loss='ACT only',reviewed_gameplay_required=True))
    kinds={split:{kind:sum(r['split']==split and r['kind']==kind for r in manifest['episodes'])
                  for kind in ('act','wait')} for split in ('train','validation')}
    if any(not count for counts in kinds.values() for count in counts.values()):
        raise ValueError(f'ACT and reviewed WAIT examples required in both splits: {kinds}')
    manifest['action_counts']=kinds
