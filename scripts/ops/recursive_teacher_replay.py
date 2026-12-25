#!/usr/bin/env python3
"""Prepare additional human footage and finite measured-replay proposals from a timed teacher.

No hardware, labels, training or cloud calls. Predicted source anatomy remains
unknown unless the operator reviews it; the simulated track is explicit.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from itertools import zip_longest
from pathlib import Path
import random

from collect_timed_pico_capture import verify_plan, file_hash
from compact_timed_pico_plan import compact_plan
from plan_timed_teacher_replay import load_sources, replace_sequence
from trueskate_ai.collection.pico_seed_library import human_catalog
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.excluded_footage import why_excluded


USED_SCHEMA = 'pico-recursive-used-families-v1'
SOURCE_SCHEMA = 'pico-recursive-human-recordings-v1'
SPLITS = ('train', 'validation')  # never adapt a checkpoint using its test footage
# Every replayed excerpt gets a seeded global position/time perturbation (recorded per sequence).
MIXED_VARIATION = {'mild': .75, 'broad': .25}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def used_families(coverage, training_bundle=None):
    """Capture a portable exclusion manifest from an assembled v1 corpus."""
    coverage = Path(coverage)
    data = read(coverage)
    families, videos, seeds, paths = {}, {}, set(), {}
    if not data.get('source_plans') or not data.get('bundle_sha256'):
        raise ValueError('need an assembled corpus coverage report with actual source plans')
    training_identity = data['bundle_sha256']
    if training_bundle is not None:
        from trueskate_ai.idm.timed_dataset import load_bundle
        training_identity, rows = load_bundle(training_bundle)
        bundle = read(training_bundle)
        if (training_identity != data['bundle_sha256'] and
                bundle.get('compact_of') != data['bundle_sha256']):
            raise ValueError('training bundle is not this assembled corpus or its compact descendant')
        if {row[0]['id'] for row in rows} != set(data['source_plans']):
            raise ValueError('training bundle and coverage source membership differ')
    for name, relative in data['source_plans'].items():
        path = (coverage.parent/relative).resolve()
        plan = read(path)
        verify_plan(plan)
        key = (plan['split'], plan['seed'])
        if key in seeds:
            raise ValueError('duplicate admitted source plan seed')
        seeds.add(key)
        paths[name] = file_hash(path)
        for seq in plan['sequences']:
            if seq['origin'] != 'human-derived':
                continue
            for values, value in ((families, seq['seed_family']), (videos, seq['video_sha256'])):
                if values.setdefault(value, plan['split']) != plan['split']:
                    raise ValueError('used human family or video crosses splits')
    return dict(schema=USED_SCHEMA, prior_bundle=training_identity,
                assembled_bundle=data['bundle_sha256'],
                coverage_sha256=file_hash(coverage), families=families, videos=videos,
                admitted_plan_seeds=sorted(seeds), source_plan_sha256=paths)


def prepare_manifest(catalog, used, *, train=18, validation=6, seed=20261129):
    """Choose previously unused original families; retain the canonical source split."""
    if used.get('schema') != USED_SCHEMA or not used.get('prior_bundle'):
        raise ValueError('invalid used-family report')
    if train < 0 or validation < 0 or not train+validation:
        raise ValueError('choose a nonempty train/validation source quota')
    groups = {}
    for p in catalog:
        for key in (('family', p['seed_family']), ('video', p['video_sha256']),
                    ('recording', p['source_recording'])):
            if groups.setdefault(key, p['split']) != p['split']:
                raise ValueError('catalogued source identity crosses splits')
        for field, values in (('seed_family', used['families']), ('video_sha256', used['videos'])):
            if p[field] in values and values[p[field]] != p['split']:
                raise ValueError('prior corpus and original source disagree on split')
    selected, counts = [], {}
    by_split = defaultdict(list)
    for p in catalog:
        if (p.get('origin') != 'human' or not p.get('seed_eligible', True) or p['split'] not in SPLITS
                or p['seed_family'] in used['families'] or p['video_sha256'] in used['videos']):
            continue
        # Keep historically eligible gameplay originals. Their old teacher
        # geometry and role review are not prerequisites: the new checkpoint
        # supplies the proposals from the original movie.
        by_split[p['split']].append(p)
    for split, count in (('train',train),('validation',validation)):
        rng = random.Random(f'recursive-human/{seed}/{split}')
        pool = sorted(by_split[split], key=lambda p:p['source_id'])
        rng.shuffle(pool)
        pool.sort(key=lambda p:p['source_class'] != 'varied_play')
        seen = set()
        sources = []
        for p in pool:
            if len(sources) >= count:
                break
            if p['seed_family'] in seen:
                continue
            seen.add(p['seed_family'])
            sources.append(dict(id=p['source_id'], video=p['video_path'], origin='human',
                source_collection=p['source_collection'], source_recording=p['source_recording'],
                seed_family=p['seed_family'], split=split, video_sha256=p['video_sha256'],
                source_class=p['source_class'], park=p.get('source_park'),
                device=p.get('source_device'), deck=p.get('source_deck','unknown')))
        if len(sources) != count:
            raise ValueError(f'only {len(sources)} additional {split} families for requested {count}')
        selected.extend(sources)
        counts[split] = dict(Counter(r['source_class'] for r in sources))
    return dict(schema=SOURCE_SCHEMA, prior_bundle=used['prior_bundle'],
                prior_families=sorted(used['families']), prior_videos=sorted(used['videos']),
                admitted_plan_seeds=used['admitted_plan_seeds'], source_counts=counts,
                selection_seed=seed, recordings=selected)


def candidate_intervals(labels, max_us=2_500_000, max_contacts=8):
    """Find whole contact components, never cut an overlapping contact.

    Adjacent components may be combined if they fit a bounded sequence slot.
    Intervals with >2 concurrent source tracks (or unsupported native time) are
    unavailable; complete segments nearby remain candidates.
    """
    if not all(labels['tracks_known']):
        return []
    components=[]
    for c in sorted(labels['contacts'], key=lambda c:(c['down_us'],c['track'])):
        if not components or c['down_us']>=components[-1][1]:
            components.append([c['down_us'],c['up_us'],[c]])
        else:
            components[-1][1] = max(components[-1][1], c['up_us'])
            components[-1][2].append(c)

    result=[]
    for i,(lo,_,_) in enumerate(components):
        contents=[]
        for _,hi,contacts in components[i:]:
            contents.extend(contacts)
            if hi-lo>max_us or len(contents)>max_contacts:
                break
            if not any(a<=lo<hi<=b+1 for a,b in labels['valid_intervals_us']):
                break
            boundaries=[(c['down_us'],1) for c in contents]+[(c['up_us'],-1) for c in contents]
            active, maximum=0,0
            for _,delta in sorted(boundaries):
                active+=delta
                maximum=max(maximum,active)
            if maximum>2:
                break
            # Preserve the same authored XR contact stagger as the physical
            # planner; no source contact gets shortened or dropped to fit it.
            bad=any(a['track']!=b['track'] and
                    max(a['down_us'],b['down_us'])<min(a['up_us'],b['up_us']) and
                    abs(a['down_us']-b['down_us'])<122_000
                    for j,a in enumerate(contents) for b in contents[j+1:])
            if bad:
                break
            # A board track lifting under 25 ms before touching down again is
            # one continuous path in the game; drop such excerpts (GESTURES.md).
            last,close={},False
            for c in sorted(contents,key=lambda c:c['down_us']):
                if c['track'] in (0,1):
                    close|=c['track'] in last and c['down_us']-last[c['track']]<sched.MIN_SAME_FINGER_GAP_MS*1000
                    last[c['track']]=c['up_us']
            if close:
                break
            result.append((lo,hi))
    return result


def interleave_sources(eligible, seen, frequency):
    """Use the physical preflight attempt budget across distinct source movies."""
    groups = defaultdict(list)
    for key in eligible:
        if key not in seen:
            groups[key[0]].append(key)
    movies = sorted(groups, key=lambda movie: frequency[movie])
    return (key for layer in zip_longest(*(groups[m] for m in movies)) for key in layer if key is not None)


def adapt_template(template, sources, seen, *, template_sha256, variation='exact',
                   replace_count=3, max_attempts=100, prior_bundle=None, require_5ms=False):
    verify_plan(template)
    if (template.get('reviewed_only') is not True or
            template.get('requested_mix') != {'procedural':.5,'human-derived':.5}
            or template.get('contact_profile') != 'two-active'):
        raise ValueError('recursive template must be a fresh reviewed-only two-active 50:50 plan')
    split = template['split']
    if split not in SPLITS or replace_count<1:
        raise ValueError('only train/validation plans may be adapted')
    slots = [s['sequence_id'] for s in template['sequences'] if s.get('source_class')=='varied_play']
    if not slots:
        raise ValueError('no varied human-derived slot in template')
    eligible = [(source_id, lo, hi) for source_id,(labels,source,intervals) in sources.items()
                if source['split']==split for lo,hi in intervals]
    if not eligible:
        return None, Counter({'no bounded complete prediction excerpts':1})
    rng = random.Random(f'teacher-replay/{split}/{template["seed"]}')
    rng.shuffle(eligible)
    # Prefer original movies with fewer accepted excerpts, rather than allowing
    # the longest movie (and therefore most candidate windows) to dominate.
    plan, replaced, rejected = deepcopy(template), [], Counter()
    # The original library gestures remain reviewed; the prediction anatomy is
    # deliberately unknown. This turns off ONLY the all-source-review assertion,
    # never receipt, timing, contact-capacity or dataset admission checks.
    plan['reviewed_only'] = False
    for slot in slots[:replace_count]:
        attempts = 0
        frequency = Counter(source_id for source_id,_,_ in seen)
        order = (interleave_sources(eligible, seen, frequency) if require_5ms else
                 sorted(eligible, key=lambda candidate: frequency[candidate[0]]))
        for source_id,lo,hi in order:
            key=(source_id,lo,hi)
            if key in seen:
                continue
            attempts+=1
            labels,source,_=sources[source_id]
            try:
                chosen=(sched.choose(random.Random(f'teacher-replay-variation/{template["seed"]}/{slot}/{source_id}/{lo}'),
                                     MIXED_VARIATION) if variation=='mixed' else variation)
                candidate=replace_sequence(plan,slot,labels,source,lo,hi,chosen,smooth=require_5ms)
                if require_5ms:
                    group = [g for g in candidate['gestures'] if g['sequence_id'] == slot]
                    sched.replay_shift_5ms(group, 0)
                compact_plan(candidate)
            except ValueError as error:
                rejected[str(error)] += 1
                if attempts>=max_attempts:
                    break
                continue
            plan=candidate
            seen.add(key)
            replaced.append(dict(sequence_id=slot,source_id=source_id,interval_us=[lo,hi],variation=chosen))
            break
    if not replaced:
        return None, rejected or Counter({'prediction excerpts exhausted':1})
    plan['recursive_replay'] = dict(schema='pico-recursive-replay-proposal-v1',
        template_sha256=template_sha256, prior_bundle=prior_bundle,
        source_anatomy='unknown', execution_channels='predicted-track-0/1/2',
        original_template_reviewed_only=True, replaced=replaced)
    verify_plan(plan)
    compact_plan(plan)
    return plan, rejected


def propose(recordings, export, templates, out, *, replace_count=3, max_attempts=100, variation='exact',
            teacher_version='v2', prior_proposals=None):
    if teacher_version not in ('v2','v3'):
        raise ValueError('unknown replay teacher version')
    manifest=read(recordings)
    if manifest.get('schema') != SOURCE_SCHEMA:
        raise ValueError('expected additional human recordings manifest')
    raw=read(export)
    ruled_out={r['id'] for r in manifest['recordings'] if why_excluded((recordings.parent/r['video']).resolve())}
    expected={r['id'] for r in manifest['recordings']}-ruled_out
    if set(raw['gesture_files'])-ruled_out != expected:
        raise ValueError('teacher export must cover exactly the additional human manifest')
    used_families,used_videos=set(manifest['prior_families']),set(manifest['prior_videos'])
    sources={}
    for ident,(labels,source) in load_sources(recordings,export).items():
        if source['split'] not in SPLITS or source['seed_family'] in used_families or source['video_sha256'] in used_videos:
            raise ValueError('recursive source was used previously or belongs to held-out test')
        if source['teacher']['training_bundle'] != manifest['prior_bundle']:
            raise ValueError('prediction checkpoint was not trained on the stated v1 corpus')
        sources[ident]=(labels,source,candidate_intervals(labels))
    index=read(templates)
    out.mkdir(parents=True,exist_ok=False)
    result={stage:{split:[] for split in (*SPLITS,'test')} for stage in index}
    used_seeds={seed for _,seed in manifest['admitted_plan_seeds']}
    seen, stats, rejects = set(), Counter(), Counter()
    placed = {split: [0, 0] for split in SPLITS}
    if prior_proposals is not None:
        for splits in read(prior_proposals).values():
            for split, entries in splits.items():
                for entry in entries:
                    prior = read(prior_proposals.parent / entry['plan'])
                    if (entry['seed'] != prior['seed'] or prior['split'] != split
                            or prior['recursive_replay']['prior_bundle'] != manifest['prior_bundle']):
                        raise ValueError('prior proposal split, seed or training corpus differs')
                    used_seeds.add(prior['seed'])
                    for seq in prior['sequences']:
                        if seq.get('label_origin') == 'model1-prediction':
                            if seq['teacher']['checkpoint'] != raw['checkpoint']:
                                raise ValueError('prior proposal belongs to another teacher')
                            seen.add((seq['source_id'], *seq['source_interval_us']))
        stats['previous_excerpts'] = len(seen)
    for stage, splits in index.items():
        stats['excluded_test_templates']+=len(splits.get('test',[]))
        for split in SPLITS:
            for entry in splits.get(split,[]):
                path=(templates.parent/entry['plan']).resolve()
                template=read(path)
                key=(template['split'],template['seed'])
                if key[1] in used_seeds or key!=(split,entry['seed']):
                    raise ValueError('recursive template repeats a used seed or has inconsistent identity')
                used_seeds.add(key[1])
                stats[f'attempted/{split}']+=1
                plan,rejected=adapt_template(template,sources,seen,template_sha256=file_hash(path),
                    replace_count=replace_count,max_attempts=max_attempts,prior_bundle=manifest['prior_bundle'],
                    variation=variation,require_5ms=teacher_version=='v3')
                rejects.update(rejected)
                if plan is None:
                    stats[f'no_candidate/{split}']+=1
                    continue
                ident=f'recursive-{teacher_version}-{template["seed"]:05d}'
                target=out/f'{ident}.json'
                write(target,plan)
                placed[split] = [a+b for a, b in zip(placed[split], sched.replay_movement([plan]))]
                result[stage][split].append(dict(id=ident,plan=str(target.resolve()),
                                                  seed=template['seed'],split=split))
                stats[f'accepted/{split}']+=1
                stats[f'replaced/{split}']+=len(plan['recursive_replay']['replaced'])
    movement = {}
    for split in SPLITS:
        lengths = [sched.path_length([s[1:] for s in c['samples']]+[c['lift_xy']])
                   for labels, source, _ in sources.values() if source['split'] == split
                   for c in labels['contacts'] if c['track'] < 2]
        movement[split] = dict(replayed_moving=placed[split][0], replayed=placed[split][1],
                               source_moving=sum(v >= sched.MOVED for v in lengths), source=len(lengths))
    write(out/'summary.json',dict(movement=movement,attempts=dict(stats),rejections=dict(rejects),
         checkpoint=raw['checkpoint'],prior_bundle=manifest['prior_bundle'],
         source_candidates={i:len(v[2]) for i,v in sources.items()},
         source_excerpts=dict(Counter(source_id for source_id,_,_ in seen))))
    # The index is what makes a pool usable, so write it only once the pool passes.
    for row in movement.values():
        sched.check_replay_movement(row['replayed_moving'], row['replayed'],
                                    source_share=row['source_moving']/max(1, row['source']))
    write(out/'index.json',result)
    return dict(stats)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    used=sub.add_parser('used',help='export source exclusions from actual v1 corpus coverage')
    used.add_argument('--coverage',type=Path,required=True)
    used.add_argument('--out',type=Path,required=True)
    used.add_argument('--training-bundle',type=Path,
                      help='exact training bundle.json when v1 used compact admitted frame slices')
    prep=sub.add_parser('prepare',help='select additional original human videos for timed_teacher.py export')
    for name in ('evidence-root','used','out'):
        prep.add_argument('--'+name,type=Path,required=True)
    prep.add_argument('--train',type=int,default=18)
    prep.add_argument('--validation',type=int,default=6)
    prep.add_argument('--seed',type=int,default=20261129)
    replay=sub.add_parser('propose',help='automatically replace fresh 50:50 plan slots with complete predicted excerpts')
    for name in ('recordings','export','templates','out'):
        replay.add_argument('--'+name,type=Path,required=True)
    replay.add_argument('--teacher-version',choices=('v2','v3'),default='v2')
    replay.add_argument('--prior-proposals',type=Path,help='previous short proposal index to exclude used seeds and excerpts')
    replay.add_argument('--replace-count',type=int,choices=(1,2,3),default=3)
    replay.add_argument('--max-attempts',type=int,default=100)
    replay.add_argument('--variation',choices=(*sched.VARIANT_MIX,'mixed'),default='exact',
                        help="perturbation per replayed excerpt; 'mixed' draws mild/broad per slot")
    args=p.parse_args()
    if args.action=='used':
        result=used_families(args.coverage,args.training_bundle)
        write(args.out,result)
        print(len(result['families']),'used original families')
    elif args.action=='prepare':
        used=read(args.used)
        result=prepare_manifest(human_catalog(args.evidence_root),used,train=args.train,
                                validation=args.validation,seed=args.seed)
        result['used_manifest_sha256']=file_hash(args.used)
        write(args.out,result)
        print(json.dumps(result['source_counts']))
    else:
        if args.max_attempts < 1:
            p.error('--max-attempts must be positive')
        print(json.dumps(propose(args.recordings,args.export,args.templates,args.out,
                                 replace_count=args.replace_count,max_attempts=args.max_attempts,
                                 variation=args.variation,teacher_version=args.teacher_version,prior_proposals=args.prior_proposals)))


if __name__=='__main__':
    main()
