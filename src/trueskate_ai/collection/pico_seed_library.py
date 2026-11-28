"""Recover operator-derived path proposals and isolate their descendants by source recording."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

LIBRARIES = (
    ('SCENE-ROUTINE-20261029', 'labels', 'intake/intake.json'),
    ('SCENE-ROUTINE-20261102', 'labels', 'intake/intake.json'),
    ('SCENE-ROUTINE-20261102', 'labels-failed', 'intake-failed/intake.json'),
    ('SCENE-ROUTINE-20261102', 'labels-plain2', 'intake/intake-plain2.json'),
)
SPLITS = ('train', 'validation', 'test')


def _read(path):
    return json.loads(path.read_text())


def _roles_for(record, review, gestures):
    if not review:
        return [None] * len(gestures)
    if (review['video_sha256'] != record['video_sha256'] or
            review['gesture_sha256'] != record['gesture_sha256']):
        raise ValueError(f"operator review belongs to a different source: {record['source_recording']}")
    assignments = [None] * len(gestures)
    seen = set()
    for row in review['gestures']:
        index = row['gesture_index']
        if type(index) is not int or not 0 <= index < len(gestures) or index in seen:
            raise ValueError('invalid or duplicate reviewed gesture index')
        seen.add(index)
        if row['role'] not in ('index', 'middle', 'invalid', 'unsure', None):
            raise ValueError('unrecognized operator role')
        for field in ('onset_s', 'release_s'):
            if abs(row[field] - gestures[index][field]) > 1e-6:
                raise ValueError('gesture times changed since role review')
        assignments[index] = row['role']
    return assignments


def _sha(path):
    from hashlib import file_digest
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def _group_splits(records):
    # Associate original-file copies and any declared fragments of the same source.
    by_key = defaultdict(list)
    for i, r in enumerate(records):
        for key in (('video',r['video_sha256']),('source',r['source_recording'])):
            by_key[key].append(i)
    groups = list(range(len(records)))
    def group(index):
        while groups[index] != index:
            groups[index] = groups[groups[index]]
            index = groups[index]
        return index
    for indices in by_key.values():
        for i in indices[1:]:
            groups[group(i)] = group(indices[0])
    families=defaultdict(list)
    for i, r in enumerate(records):
        families[group(i)].append(r)
    for rows in families.values():
        identity=min(r['video_sha256'] for r in rows)
        legacy={r['source_split'] for r in rows}
        bucket=int(identity[:12],16)%10
        assigned = ('test' if 'test' in legacy else 'validation' if 'validation' in legacy
                    else 'test' if bucket==0 else 'validation' if bucket==1 else 'train')
        for r in rows:
            r.update(seed_family=identity,split=assigned)
    return records


def _broad_groups(report, raw):
    verdicts={r['id']:r for r in report['episodes']}
    episodes=defaultdict(list)
    for ep in raw['episodes']:
        episodes[ep['recording']].append(ep['id'])
    groups={}
    for row in report['boundaries']:
        source=row['recording']
        entries=[]
        if len(row['groups'])!=len(episodes[source]):
            raise ValueError('review groups changed; original episode-to-verdict mapping needs verification')
        for eid, indices in zip(episodes[source],row['groups'],strict=True):
            r=verdicts[eid]
            entries.append(dict(id=eid,indices=indices,verdict=r.get('verdict') or 'unchecked',
                boundaries_checked=bool(r.get('boundaries_checked')),reviewer=r.get('reviewer_provenance')))
        groups[source]=entries
    return groups


def human_catalog(evidence_root):
    """The original human recording and complete teacher touch path for each source.

    The Oct 26 raw index supersedes the October 17 copy of its first 30 sources.
    October/November routine raw indexes retain even historical exclusions for
    operator review. Derived NPZ, movie transcodes and robot collections are excluded.
    """
    root=Path(evidence_root)
    v4 = _read(root/'SCENE-ROUTINE-20261102'/'touchstate-v4'/'manifest.json')
    retained={r['id']:r for r in v4['recordings']}
    libraries = (('SCENE-PLAYER-20261018','labels-20261026','intake-20261026/intake.json'),*LIBRARIES)
    records=[]
    for campaign,labels,intake in libraries:
        directory = root/campaign
        imported = _read(directory/intake)
        aliases = {a['id']:a for a in imported['mapping']}
        raw = _read(directory/labels/'raw.json')
        broad = labels == 'labels-20261026'
        historical_groups = (_broad_groups(_read(directory/labels/'review-20261026T022119796578Z.json'),raw)
                             if broad else {})
        for row in raw['recordings']:
            if row['origin'] != 'human':
                continue
            rid=row['id']
            source=row['source_recording']
            if not source or row['split'] not in SPLITS:
                raise ValueError(f'invalid historical source split for {rid}')
            original=Path(row['video'])
            path=Path(raw['gesture_files'][rid])
            if not original.is_file() and broad and rid.startswith('workshop-attempt-'):
                original=root/'SCENE-POLICY-20261017'/original.name
            if not path.is_file() and broad and rid.startswith('workshop-attempt-'):
                path=root/'SCENE-POLICY-20261017'/'labels-v1'/path.name
            if not path.is_file():
                path=directory/labels/path.name
            if not original.is_file() and rid in aliases:
                original=directory/Path(intake).parent/'clips'/Path(aliases[rid]['copy']).name
            movie_hash=_sha(original)
            archived_hash=aliases.get(rid,{}).get('sha256')
            if archived_hash and archived_hash != movie_hash:
                raise ValueError(f'original video digest differs from intake: {rid}')
            blob=path.read_bytes()
            strokes=json.loads(blob)
            incomplete=[i for i,g in enumerate(strokes) if not
                (g['release_s']>g['onset_s'] and len(g.get('times_ms',()))==len(g.get('points',()))>=2)]
            groups=(historical_groups[rid] if broad else
                    [dict(id=rid,indices=list(range(len(strokes))),verdict='not-assessed')])
            flat=[n for g in groups for n in g['indices']]
            if len(set(flat))!=len(flat) or any(type(n)!=int or not 0<=n<len(strokes) for n in flat):
                raise ValueError('invalid original gesture membership')
            retained_row=retained.get(rid,{})
            if retained_row and retained_row['split']!=row['split']:
                raise ValueError(f'inconsistent historical source split for {rid}')
            records.append(dict(source_id=rid,source_recording=source,source_split=row['split'],
                source_class='varied_play' if broad else 'kickflip_routine',
                source_outcome=row.get('outcome') or ('unrated' if broad else 'nominal-success'),
                source_park=row['park'],source_device=row['device'],
                source_deck=retained_row.get('deck',row.get('deck','unknown')),
                seed_eligible=broad or bool(retained_row),source_groups=groups,unplayable_indices=incomplete,
                source_collection=campaign,origin='human',label_origin='model1-inferred',
                teacher=raw['model1'],video_path=str(original.resolve()),gesture_path=str(path.resolve()),
                source_filename=Path(aliases[rid]['original']).name if rid in aliases else original.name,
                video_sha256=movie_hash,gesture_sha256=sha256(blob).hexdigest(),
                teacher_flags=sorted({f for s in strokes for f in s['flags']}),gestures=strokes))
    return _group_splits(records)


def load_parents(evidence_root, split, roles=None):
    """Split-aware eligible proposals. The anatomical evidence is optional."""
    if split not in SPLITS:
        raise ValueError('invalid source split')
    reviews = {}
    if roles is not None:
        sidecar = roles if isinstance(roles, dict) else _read(Path(roles))
        if sidecar.get('schema')!='human_gesture_roles_v1':
            raise ValueError('unknown role export version')
        for r in sidecar['recordings']:
            key=r['source_recording']
            if key in reviews:
                raise ValueError('duplicate operator review source')
            reviews[key]=r
    selected=[]
    for parent in human_catalog(evidence_root):
        if parent['split']!=split or not parent['seed_eligible']:
            continue
        review=reviews.get(parent['source_recording'])
        strokes=parent['gestures']
        parent['roles']=_roles_for(parent,review,strokes)
        parent['seed_geometry_status']=(review or {}).get('seed_geometry_status','as_proposed')
        if parent['seed_geometry_status'] not in ('as_proposed','needs_geometry_review'):
            raise ValueError('unknown seed geometry status')
        details=[{} for _ in strokes]
        for item in (review or {}).get('gestures',[]):
            fields={k:item[k] for k in ('role_source','phase','geometry_status') if k in item}
            if fields.get('role_source') not in (None,'manual','manual_pattern','operator_rule','review_exclusion','unassigned'):
                raise ValueError('unknown role assignment source')
            details[item['gesture_index']]=fields
        parent['role_details']=details
        selected.append(parent)
    return selected
