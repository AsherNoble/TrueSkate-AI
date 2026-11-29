"""Whole-gesture split/merge sidecars; raw predictions are immutable."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from .labelling import episode_from_gestures

SCHEMA='scene_review_v2'
REVIEWERS=('human','agent','unchecked')


def required_review_recordings(raw, fraction=.10):
    ids={r['id'] for r in raw['recordings']}
    flagged={e['recording'] for e in raw['episodes'] if e.get('flags')}
    clean=sorted(ids-flagged,key=lambda x:hashlib.sha256(x.encode()).hexdigest())
    return flagged | set(clean[:math.ceil(len(clean)*fraction)])


def gestures_for(raw):
    result={}
    for key,path in raw.get('gesture_files',{}).items():
        result[key]=json.loads(Path(path).read_text())
    return result


def initial_boundaries(raw):
    gestures=gestures_for(raw); result=[]
    for source in raw['recordings']:
        key=source['id']; values=gestures.get(key,[])
        if not values: continue
        groups=[]
        for ep in raw['episodes']:
            if ep['recording']!=key: continue
            group=[i for i,g in enumerate(values) if ep['onset_s']-1e-6<=g['onset_s'] and g['release_s']<=ep['end_s']+1e-6]
            if group: groups.append(group)
        if [i for group in groups for i in group]!=list(range(len(values))):
            raise ValueError('raw episodes do not cover source gestures')
        result.append(dict(recording=key,gesture_count=len(values),groups=groups))
    return result


def effective_episodes(raw, boundaries):
    gestures=gestures_for(raw)
    expected={key for key,values in gestures.items() if values}
    if {b['recording'] for b in boundaries} != expected or len(boundaries)!=len(expected):
        raise ValueError('boundaries must cover every recording with gestures once')
    episodes=[]
    for b in boundaries:
        key=b['recording']; values=gestures[key]; groups=b['groups']
        if b['gesture_count']!=len(values) or not groups or any(not g for g in groups):
            raise ValueError('invalid gesture partition')
        flat=[i for group in groups for i in group]
        if any(type(i) is not int for i in flat) or flat!=list(range(len(values))):
            raise ValueError('partition must preserve every whole gesture exactly once in order')
        for group in groups:
            ep=episode_from_gestures([values[i] for i in group])
            old=next((e for e in raw['episodes'] if e['recording']==key
                      and abs(e['onset_s']-ep['onset_s'])<1e-6 and abs(e['end_s']-ep['end_s'])<1e-6),None)
            identity=hashlib.sha256(','.join(map(str,group)).encode()).hexdigest()[:12]
            ep.update(recording=key,id=old['id'] if old else f'{key}-group-{identity}',gesture_indices=group)
            # Retain original warnings, including padded source context.
            ep['flags']=sorted(set(ep['flags'])|{f for e in raw['episodes'] if e['recording']==key
                and e['onset_s']<=ep['end_s'] and e['end_s']>=ep['onset_s'] for f in e.get('flags',[])})
            episodes.append(ep)
    episodes.extend(e for e in raw['episodes'] if e['recording'] not in expected)
    return episodes


def template(raw, prior=None):
    prior=deepcopy(prior or {})
    boundaries=prior.get('boundaries',initial_boundaries(raw))
    episodes=effective_episodes(raw,boundaries)
    old={e['id']:e for e in prior.get('episodes',[])}
    rows=[]
    for ep in episodes:
        row=deepcopy(old.get(ep['id'],dict(id=ep['id'],behavior='',verdict='',boundaries_checked=False,reason='',correction=None)))
        row.pop('outcome',None)
        row.setdefault('reviewer_provenance','human' if row.get('verdict') else 'unchecked')
        rows.append(row)
    return dict(schema=SCHEMA,boundaries=boundaries,episodes=rows,
                **({'raw_label_authorization':prior['raw_label_authorization']} if 'raw_label_authorization' in prior else {}),
                prior_episodes=prior.get('prior_episodes',deepcopy(prior.get('episodes',[]))),
                prior_review_metadata=prior.get('prior_review_metadata',{k:deepcopy(v) for k,v in prior.items() if k not in ('schema','episodes')}),
                gameplay_ranges=prior.get('gameplay_ranges',[]),excluded_ranges=prior.get('excluded_ranges',[]))


def prepare_review(raw, review):
    if review.get('schema')!='scene_review_v2': return raw,review
    episodes=effective_episodes(raw,review['boundaries'])
    rows={e['id']:deepcopy(e) for e in review['episodes']}
    if len(rows)!=len(review['episodes']) or set(rows)!={e['id'] for e in episodes}:
        raise ValueError('review must match current whole-gesture partition')
    from .data import raw_labels_authorized
    authorized=raw_labels_authorized(review)
    required=required_review_recordings(raw)
    result=[]
    for ep in episodes:
        row=rows[ep['id']]; reviewer=row.get('reviewer_provenance','unchecked')
        if reviewer not in REVIEWERS: raise ValueError('explicit reviewer provenance required')
        complete=reviewer=='human' and row.get('boundaries_checked') is True and bool(row.get('verdict'))
        if (authorized and ep['recording'] in review['raw_label_authorization']['recording_ids']
                and not complete and row.get('correction') is None):
            # Admission is an operator decision, not a fabricated human review.
            row.update(verdict=row.get('verdict') or 'usable',reviewer='unchecked',
                       review_admission='operator_authorized_raw')
            row.pop('outcome',None);result.append(row);continue
        if ep['recording'] in required and (reviewer!='human' or not row.get('boundaries_checked') or not row.get('verdict')):
            raise ValueError('flagged/sample clip requires human labels and boundary review')
        if reviewer=='unchecked':
            if row.get('correction') is not None: raise ValueError('unchecked rows cannot contain corrections')
            row.update(verdict='usable',boundaries_checked=True)
        row['reviewer']=reviewer
        row.pop('outcome',None);result.append(row)
    return {**raw,'episodes':episodes},dict(schema='scene_review_v1',episodes=result,
        **({'raw_label_authorization':review['raw_label_authorization']} if authorized else {}))


def edit_partition(raw, review, episode_id, *, split_s=None, merge=False):
    report=template(raw,review)
    episodes=effective_episodes(raw,report['boundaries'])
    ep=next(e for e in episodes if e['id']==episode_id)
    if 'gesture_indices' not in ep: raise ValueError('no source gesture partition available')
    b=next(b for b in report['boundaries'] if b['recording']==ep['recording'])
    pos=b['groups'].index(ep['gesture_indices'])
    affected={ep['id']}
    if merge:
        if pos+1>=len(b['groups']): raise ValueError('no following sequence in this clip')
        following=next(e for e in episodes if e['recording']==ep['recording'] and e.get('gesture_indices')==b['groups'][pos+1])
        affected.add(following['id'])
        b['groups'][pos:pos+2]=[b['groups'][pos]+b['groups'][pos+1]]
    else:
        values=gestures_for(raw)[ep['recording']]
        cut=next((j for j,i in enumerate(ep['gesture_indices']) if values[i]['onset_s']>=split_s),None)
        if cut is None or cut==0 or values[ep['gesture_indices'][cut-1]]['release_s']>split_s:
            raise ValueError('split must fall between complete gestures')
        group=b['groups'][pos];b['groups'][pos:pos+1]=[group[:cut],group[cut:]]
    # Membership changes produce new IDs and blank reviews; old rows stay retained.
    retained={json.dumps(r,sort_keys=True) for r in report['prior_episodes']}
    for row in report['episodes']:
        identity=json.dumps(row,sort_keys=True)
        if row['id'] in affected and identity not in retained:
            report['prior_episodes'].append(deepcopy(row));retained.add(identity)
    return template(raw,report)
