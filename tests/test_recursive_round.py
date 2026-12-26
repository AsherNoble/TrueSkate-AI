from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'ops'))
import build_recursive_round_manifest as manifest_builder
import build_recursive_round_plans as plan_builder
import extend_round_manifest as extension
import recursive_round
from collect_timed_pico_capture import file_hash, load, save
from supervise_recursive_bulk import campaign_progress
from trueskate_ai.collection.skateboards import PARKS, SLOTS, quotas
from trueskate_ai.control import pico_timed_path as timed
from test_pico_training_schedule import parents


def _sources(split):
    rows = parents()
    for i, row in enumerate(rows):
        row['roles'] = ['index', 'middle']
        row['role_details'] = [dict(role_source='manual', geometry_status='as_proposed') for _ in range(2)]
        row['video_sha256'] = str(i + 1) * 64
        row['source_collection'] = 'fixture'
        row['seed_family'] = f'{split}-family-{i}'
        row['source_split'] = split
        row['split'] = split
    return rows


def _pool(tmp_path, monkeypatch, counts, start):
    monkeypatch.setattr(plan_builder, 'load_parents', lambda root, split, sidecar: _sources(split))
    roles = tmp_path / f'roles-{start}.json'
    save(roles, dict(schema='human_gesture_roles_v1', revision=1))
    out = tmp_path / f'pool-{start}'
    plan_builder.build(tmp_path, roles, out, start_seed=start, counts=counts)
    return out


@pytest.fixture
def round_campaign(tmp_path, monkeypatch):
    pool = _pool(tmp_path, monkeypatch, (8, 2, 2), 20000)
    ref = tmp_path / 'ref.png'
    ref.write_bytes(b'park')
    diagnostic = tmp_path / 'diagnostic'
    diagnostic.mkdir()
    inputs = {p: dict(park_reference=str(ref), display_cadence_qualification=str(diagnostic)) for p in PARKS}
    # Fixture pool is small: one row per cell from 12 plans needs 30, so
    # monkeypatch the cell list down to two parks' worth of one board each.
    monkeypatch.setattr(manifest_builder, 'PARKS', PARKS[:2])
    monkeypatch.setattr(manifest_builder, 'SLOTS', SLOTS[:3])
    data = manifest_builder.build(pool / 'index.json', inputs, clips=33, rows_per_cell=2, name='fixture')
    manifest = tmp_path / 'manifest-01.json'
    save(manifest, data)
    root = tmp_path / 'captures'
    root.mkdir()
    proof = dict(base=dict(candidate_sha256='c' * 64, original_sha256='o' * 64, receiver=str(tmp_path / 'rx')),
                 smokes=[dict(id='recursive-19000', seed=19000, episodes=[[1, 120], [2, 300], [3, 600]])],
                 episode_lengths=[120, 300, 600], long_600_demonstrated=True)
    monkeypatch.setattr(recursive_round, 'qualify', lambda summary, deep=True: deepcopy(proof))
    summary = tmp_path / 'qualification' / 'summary.json'
    summary.parent.mkdir()
    save(summary, dict(qualified=True))
    return manifest, root, summary, pool, proof, monkeypatch


def test_round_plans_are_continuous_5ms_with_jittered_spin(round_campaign):
    manifest, *_ = round_campaign
    plans = [load(Path(r['plan'])) for r in load(manifest)['recordings']]
    assert all(timed.physical_step(p, require_version=True) == 5000 for p in plans)
    assert all(p['timing_profile'] == 'compact-42s-continuous-stock-v1' for p in plans)
    assert all(p['spin_tap']['version'] == 'spin-tap-uniform-inset16-v1' for p in plans)


def test_manifest_keeps_cells_contiguous_and_mixes_first_row_splits(round_campaign):
    manifest, *_ = round_campaign
    data = load(manifest)
    cells = [(r['park'], r['skateboard']) for r in data['recordings']]
    assert list(dict.fromkeys(cells)) == list(quotas(data['quotas']))
    assert Counter(cells) == {c: 2 for c in quotas(data['quotas'])}
    firsts = [load(Path(r['plan']))['split'] for i, r in enumerate(data['recordings']) if i % 2 == 0]
    assert set(firsts) == {'train', 'validation', 'test'}


def test_bind_sets_smoke_and_fault_cap_and_rejects_smoke_rows(round_campaign):
    manifest, root, summary, pool, proof, monkeypatch = round_campaign
    binding = recursive_round.bind(manifest, root, summary, retry_clean_faults=3)
    state = load(root / 'campaign.json')
    assert state['retry_clean_faults'] == 3 and state['round_epoch'] == binding
    assert binding['candidate_sha256'] == 'c' * 64
    progress = campaign_progress(manifest, root, quotas(load(manifest)['quotas']))
    assert progress['smoke'] and progress['clips'] == 0
    with pytest.raises(ValueError, match='already exists'):
        recursive_round.bind(manifest, root, summary, retry_clean_faults=3)
    first = load(manifest)['recordings'][0]
    bad = deepcopy(proof)
    bad['smokes'][0]['seed'] = load(Path(first['plan']))['seed']
    monkeypatch.setattr(recursive_round, 'qualify', lambda summary, deep=True: bad)
    with pytest.raises(ValueError, match='cannot enter'):
        recursive_round.validate_binding(manifest, root, state)


def test_changed_qualification_fails_validation(round_campaign):
    manifest, root, summary, pool, proof, monkeypatch = round_campaign
    recursive_round.bind(manifest, root, summary, retry_clean_faults=3)
    state = load(root / 'campaign.json')
    save(summary, dict(qualified=True, changed=1))
    with pytest.raises(ValueError, match='changed'):
        recursive_round.validate_binding(manifest, root, state)


def test_extension_appends_rows_and_quota_without_touching_old_rows(round_campaign, tmp_path):
    manifest, root, summary, pool, proof, monkeypatch = round_campaign
    recursive_round.bind(manifest, root, summary, retry_clean_faults=3)
    before = load(manifest)
    extra = _pool(tmp_path, monkeypatch, (2, 0, 0), 30000)
    cell = before['quotas'][1]
    additions = tmp_path / 'additions.json'
    save(additions, dict(cells=[dict(park=cell['park'], skateboard=cell['skateboard'], add_clips=20,
        recordings=[dict(id=r['id'], plan=str(extra / r['plan'])) for r in load(extra / 'index.json')['bulk']['train']])]))
    out = tmp_path / 'manifest-02.json'
    result = extension.extend(manifest, root, additions, out)
    after = load(out)
    old_ids = [r['id'] for r in before['recordings']]
    assert [r for r in after['recordings'] if r['id'] in old_ids] == before['recordings']
    assert [r['id'] for r in after['recordings']][2:6] == [old_ids[2], old_ids[3], 'recursive-30000', 'recursive-30001']
    assert after['quotas'][1]['clips'] == 53 and after['quotas'][0]['clips'] == 33
    state = load(root / 'campaign.json')
    assert state['manifest_sha256'] == file_hash(out) and state['manifest_migrations'][-1] == result
    recursive_round.validate_binding(out, root, state)
    with pytest.raises(ValueError, match='not fresh'):
        extension.extend(out, root, additions, tmp_path / 'manifest-03.json')


def test_interleave_alternates_with_untouched_rows_only(round_campaign, tmp_path):
    manifest, root, summary, pool, proof, monkeypatch = round_campaign
    recursive_round.bind(manifest, root, summary, retry_clean_faults=3)
    before = load(manifest)
    first = before['recordings'][0]['id']
    state = load(root / 'campaign.json')
    state['recordings'][first] = 'admitted'
    save(root / 'campaign.json', state)
    extra = _pool(tmp_path, monkeypatch, (2, 0, 0), 30000)
    cell = before['quotas'][0]
    additions = tmp_path / 'additions.json'
    save(additions, dict(cells=[dict(park=cell['park'], skateboard=cell['skateboard'], add_clips=10,
        recordings=[dict(id=r['id'], plan=str(extra / r['plan'])) for r in load(extra / 'index.json')['bulk']['train']])]))
    out = tmp_path / 'manifest-02.json'
    extension.extend(manifest, root, additions, out, interleave=True)
    ids = [r['id'] for r in load(out)['recordings']]
    old = [r['id'] for r in before['recordings']]
    assert ids[:5] == [first, 'recursive-30000', old[1], 'recursive-30001', old[2]]


@pytest.mark.parametrize("split", ["0", "1"])
def test_binding_memo_skips_only_unchanged_exact_evidence(round_campaign, tmp_path, split):
    import round_binding_memo
    manifest, root, summary, pool, proof, monkeypatch = round_campaign
    recursive_round.bind(manifest, root, summary, retry_clean_faults=3)
    state = load(root / 'campaign.json')
    monkeypatch.setenv(round_binding_memo.ENV, str(tmp_path / 'memo'))
    monkeypatch.setenv("TRUESKATE_SPLIT_ROUND_MEMO", split)
    calls = []
    real = recursive_round.qualify
    monkeypatch.setattr(recursive_round, 'qualify', lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    recursive_round.validate_binding(manifest, root, state)
    recursive_round.validate_binding(manifest, root, state)
    assert len(calls) == 1
    memos = list((tmp_path / 'memo').glob('*.json'))
    assert len(memos) == 1 + int(split)
    assert any(str(summary.resolve()) in load(memo)['files'] for memo in memos)
    save(summary, dict(qualified=True, changed=1))
    with pytest.raises(ValueError, match='changed'):
        recursive_round.validate_binding(manifest, root, state)
    assert len(calls) == 2
    monkeypatch.setattr(round_binding_memo, 'MAX_AGE_S', -1)
    with pytest.raises(ValueError, match='changed'):
        recursive_round.validate_binding(manifest, root, state)


def test_replan_swaps_only_untouched_rows_and_keeps_ledger(round_campaign, tmp_path):
    import replan_round_rows as replan
    manifest, root, summary, pool, proof, monkeypatch = round_campaign
    recursive_round.bind(manifest, root, summary, retry_clean_faults=3)
    before = load(manifest)
    first, second = (r['id'] for r in before['recordings'][:2])
    state = load(root / 'campaign.json')
    state['recordings'][first] = 'admitted'
    save(root / 'campaign.json', state)
    extra = _pool(tmp_path, monkeypatch, (2, 0, 0), 30000)
    cell = before['quotas'][0]
    request = tmp_path / 'replan.json'
    new = [dict(id=r['id'] + '-3m', plan=str(extra / r['plan'])) for r in load(extra / 'index.json')['bulk']['train']]
    save(request, dict(profile='compact-42s-continuous-stock-v1', note='fixture',
                       cells=[dict(park=cell['park'], skateboard=cell['skateboard'], recordings=new)]))
    out = tmp_path / 'manifest-02.json'
    result = replan.replan(manifest, root, request, out)
    after = load(out)
    ids = [r['id'] for r in after['recordings']]
    old = [r['id'] for r in before['recordings']]
    assert ids[:3] == [first, new[0]['id'], new[1]['id']] and ids[3:] == old[2:]
    assert [r['id'] for r in result['retired']] == [second] and after['quotas'] == before['quotas']
    state = load(root / 'campaign.json')
    assert state['recordings'] == {first: 'admitted'} and state['manifest_sha256'] == file_hash(out)
    assert state['manifest_migrations'][-1] == result and (root / result['audit_dir'] / 'manifest-before.json').exists()
    recursive_round.validate_binding(out, root, state)
    # every row of the cell is now touched or new; a second re-plan reuses no ID or seed
    with pytest.raises(ValueError, match='not fresh|already used'):
        replan.replan(out, root, request, tmp_path / 'manifest-03.json')
