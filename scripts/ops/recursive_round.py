#!/usr/bin/env python3
"""Bind a fresh recursive collection round to its own qualified Pico image.

Round 1 was the exact 50-clip pilot plus 550-clip bulk; its smoke and 5 ms
epoch tools only accept those quotas. A later round has its own quotas, its
own campaign root and, here, a new collection image (spin-jitter guard). Before
any campaign row is attempted it needs, in an isolated folder:

- the candidate image installed and verified, then the stock image restored and
  verified (`physical_profile_epoch.qualification`),
- a fresh 5 ms moving receiver measured on that image with all six layouts,
- one or more isolated stock captures, admitted by the ordinary independent
  timing and registration path with that receiver, that together cover the
  120/300/600-frame clip lengths (this replaces the runner's first-recording
  three-length smoke) and include a supported spin contact away from the old
  centre point (the reason for this round).

`bind` writes the new campaign ledger with that binding and the consecutive
clean-fault cap. The runner then treats the round as already smoke-qualified.
The binding does not pin the manifest bytes: the ledger's manifest hash does,
so `extend_round_manifest.py` can append rows later. No hardware operations.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

from collect_timed_pico_capture import file_hash, load, save, verify_plan
from trueskate_ai.control import pico_timed_path as timed
from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.collection.skateboards import quotas

SCHEMA = 'recursive-round-epoch-v1'
STEP = 5000
LENGTHS = {120, 300, 600}


def _smoke(raw, receiver, *, deep):
    from prior_pilot_smoke import stock_capture, smoke_material
    raw = Path(raw).resolve()
    _, plan = stock_capture(raw, STEP)
    verify_plan(plan)
    admission = load(raw / 'admission.json')
    scene = load(raw / 'scene.json')
    clock = load(raw / 'clock-evidence.json')
    if (admission.get('schema') != 'pico-timed-capture-admission-v1' or admission.get('status') != 'admitted'
            or not admission['episodes'] or (raw / clock['receiver']).resolve() != Path(receiver).resolve()):
        raise ValueError('isolated round smoke needs an ordinary positive admission with the round receiver')
    entry = dict(id=admission['id'], plan=str(raw / 'plan.json'), park=scene['park']['park'],
                 skateboard=scene['skateboard']['id'])
    material = smoke_material(raw, entry, admission, expected_step=STEP)
    if deep:
        from assemble_timed_pico_corpus import registered
        if registered(raw, entry, plan)['bundle_digest'] != admission['bundle_digest']:
            raise ValueError('isolated round smoke did not reproduce its registered bundle')
    centre = tuple(round(v * 10000) / 10000 for v in SPIN_POINT)
    spins = [c['samples'][0][1:] for c in load(raw / 'labels.json')['contacts'] if c['track'] == 2]
    jittered = [xy for xy in spins if max(abs(xy[0] - centre[0]), abs(xy[1] - centre[1])) > .001]
    return dict(raw=str(raw), id=admission['id'], seed=plan['seed'], park=entry['park'],
                skateboard=entry['skateboard'], episodes=admission['episodes'],
                admission_sha256=file_hash(raw / 'admission.json'), material=material,
                supported_spin_contacts=len(spins), jittered_spin_contacts=len(jittered))


def qualify(summary_path, *, deep=True):
    from physical_profile_epoch import qualification
    summary_path = Path(summary_path).resolve()
    base = qualification(summary_path, deep=deep)
    summary = load(summary_path)
    receiver = base['receiver']
    smokes = [_smoke(base['stock_smoke'], receiver, deep=deep)]
    for rel in summary.get('additional_smokes', []):
        smokes.append(_smoke((summary_path.parent / rel).resolve(), receiver, deep=deep))
    if len({s['id'] for s in smokes}) != len(smokes) or len({s['seed'] for s in smokes}) != len(smokes):
        raise ValueError('duplicate isolated round smoke')
    lengths = {n for s in smokes for _, n in s['episodes']}
    if not LENGTHS <= lengths:
        raise ValueError(f'isolated round smokes admit only {sorted(lengths)}; need 120, 300 and 600')
    if not any(s['jittered_spin_contacts'] for s in smokes):
        raise ValueError('no isolated round smoke has a supported spin contact away from the old centre')
    return dict(base=base, smokes=smokes, episode_lengths=sorted(lengths), long_600_demonstrated=600 in lengths)


def _check_rows(manifest, proof):
    from run_timed_pico_campaign import read_campaign
    rows = read_campaign(manifest)
    smoke_ids = {s['id'] for s in proof['smokes']}
    smoke_seeds = {s['seed'] for s in proof['smokes']}
    for row in rows:
        plan = load(Path(row['plan']))
        if row['id'] in smoke_ids or plan['seed'] in smoke_seeds:
            raise ValueError('isolated round smoke source cannot enter the campaign: ' + row['id'])
        if timed.physical_step(plan, require_version=True) != STEP or not row.get('display_cadence_qualification'):
            raise ValueError('round rows must use the qualified stock 5 ms capture route: ' + row['id'])
    return rows


def make_binding(manifest, summary, *, deep=True):
    manifest = Path(manifest).resolve()
    summary = Path(summary).resolve()
    proof = qualify(summary, deep=deep)
    _check_rows(manifest, proof)
    return _binding_record(summary, proof)


def _binding_record(summary, proof):
    return dict(schema=SCHEMA, summary=str(summary), summary_sha256=file_hash(summary),
                candidate_sha256=proof['base']['candidate_sha256'],
                original_sha256=proof['base']['original_sha256'],
                receiver=proof['base']['receiver'], report_step_us=STEP,
                trajectory_version=timed.VERSION_5MS, qualification=proof)


def validate_binding(manifest, root, state):
    proof = state.get('round_epoch')
    if not isinstance(proof, dict) or proof.get('schema') != SCHEMA:
        raise ValueError('missing round epoch binding')
    if state['manifest_sha256'] != file_hash(manifest):
        raise ValueError('round ledger does not bind this manifest')
    def check():
        current = make_binding(manifest, proof['summary'], deep=False)
        if current != proof:
            raise ValueError('round epoch qualification, receiver or smoke evidence changed')
        return proof
    import collect_timed_pico_capture, physical_profile_epoch, prior_pilot_smoke, round_binding_memo, run_timed_pico_campaign
    code = [Path(m.__file__).resolve() for m in (sys.modules[__name__], collect_timed_pico_capture, physical_profile_epoch,
                                                 prior_pilot_smoke, round_binding_memo, run_timed_pico_campaign)]
    if (os.environ.get('TRUESKATE_SPLIT_ROUND_MEMO') == '1'
            and os.environ.get(round_binding_memo.ENV)):
        # The selector updates the manifest directory. Keep that parent in
        # the row check while tracking all qualification dependencies in a
        # separate memo. Both keys bind the full proof, manifest and code.
        def check_qualification():
            summary = Path(proof['summary']).resolve()
            if _binding_record(summary, qualify(summary, deep=False)) != proof:
                raise ValueError('round epoch qualification, receiver or smoke evidence changed')

        def check_rows():
            _check_rows(Path(manifest).resolve(), proof['qualification'])

        # Recheck the qualification identities after a potentially slow row pass.
        qualification = ('qualification', check_qualification)
        for scope, action in (qualification, ('rows', check_rows), qualification):
            if state['manifest_sha256'] != file_hash(manifest):
                raise ValueError('round manifest changed during binding checks')
            material = dict(round_epoch=proof, binding_scope=scope)
            def verified(action=action, material=material):
                action()
                return material
            if round_binding_memo.memoized(manifest, material, verified, code) != material:
                raise ValueError('round binding check returned unexpected evidence')
        if state['manifest_sha256'] != file_hash(manifest):
            raise ValueError('round manifest changed during binding checks')
        return proof
    return round_binding_memo.memoized(manifest, proof, check, code)


def bind(manifest, root, summary, *, retry_clean_faults):
    manifest, root = Path(manifest).resolve(), Path(root).resolve()
    ledger = root / 'campaign.json'
    if ledger.exists():
        raise ValueError('round campaign ledger already exists')
    if retry_clean_faults not in (2, 3):
        raise ValueError('consecutive clean-fault cap must be 2 or 3')
    if not quotas(load(manifest).get('quotas', [])):
        raise ValueError('round manifest needs explicit quotas')
    binding = make_binding(manifest, summary, deep=True)
    state = dict(manifest_sha256=file_hash(manifest), recordings={}, round_epoch=binding,
                 retry_clean_faults=retry_clean_faults, capture_failures={})
    save(ledger, state)
    return binding


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    b = sub.add_parser('bind')
    b.add_argument('--manifest', type=Path, required=True)
    b.add_argument('--run-root', type=Path, required=True)
    b.add_argument('--qualification', type=Path, required=True, help='isolated round qualification summary.json')
    b.add_argument('--retry-clean-faults', type=int, required=True)
    q = sub.add_parser('check')
    q.add_argument('--qualification', type=Path, required=True)
    a = p.parse_args()
    if a.command == 'check':
        proof = qualify(a.qualification, deep=True)
        print(json.dumps(dict(candidate=proof['base']['candidate_sha256'], lengths=proof['episode_lengths'],
                              smokes=[{k: s[k] for k in ('id', 'episodes', 'supported_spin_contacts',
                                                          'jittered_spin_contacts')} for s in proof['smokes']]),
                         indent=2))
        return
    os.umask(0o077)
    a.run_root.mkdir(parents=True, exist_ok=True)
    with (a.run_root / 'campaign.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = bind(a.manifest, a.run_root, a.qualification, retry_clean_faults=a.retry_clean_faults)
    print(json.dumps(dict(candidate=binding['candidate_sha256'], receiver=binding['receiver'],
                          lengths=binding['qualification']['episode_lengths'],
                          smokes=[s['id'] for s in binding['qualification']['smokes']]), indent=2))


if __name__ == '__main__':
    main()
