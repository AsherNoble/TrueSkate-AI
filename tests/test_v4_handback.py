import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from v4_handback import check_release, check_settled


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def batch():
    manifest = b'{"recordings":[{"id":"one"},{"id":"two"}]}'
    ledger = dict(manifest_sha256=digest(manifest), pending_exports=[],
                  recordings={'one':'admitted', 'two':'withheld'})
    progress = dict(smoke=True, stop=None, complete=False, clips=73)
    restored = dict(receipt_sha256='a'*64, clock_sha256='b'*64)
    gate = dict(tranche='b', manifest_sha256=digest(manifest), bundle_digest='c'*64,
                ledger_sha256=digest(json.dumps(ledger).encode()), rig_released=True,
                recordings_verified=1, bundle_index_sha256='d'*64)
    row = dict(id='one', clips=73, trainable_clips=72, admission_sha256='e'*64)
    handoff = dict(manifest_sha256=digest(manifest), ledger_sha256=gate['ledger_sha256'],
                   bundle_digest=gate['bundle_digest'], progress=progress.copy(), admitted=[row],
                   recording_ids=['one'], reserved_ids=['one','two'], restoration=restored.copy())
    result = dict(status=dict(status='finished', progress=progress, restoration=restored),
                  safe_to_release=True, handoff=handoff, pack_error=None)
    return result, gate, manifest, ledger


def test_verified_partial_has_exact_admissions_and_no_outstanding_work(batch):
    result, gate, manifest, ledger = batch
    h = check_release(result, gate, 'b')
    check_settled(h, manifest, json.dumps(ledger).encode())
    with pytest.raises(ValueError):
        check_settled(h, manifest+b' ', json.dumps(ledger).encode())


@pytest.mark.parametrize('stop', ['consecutive hardware fault cap','initial smoke attempt cap','missing',''])
def test_even_matching_receipts_need_an_explicit_clear_stop(batch,stop):
    result, gate, *_ = batch
    for source in (result['status'],result['handoff']):
        if stop == 'missing':
            source['progress'].pop('stop')
        else:
            source['progress']['stop'] = stop
    with pytest.raises(ValueError):
        check_release(result, gate, 'b')


@pytest.mark.parametrize('path,value', [
    ('safe_to_release',False), ('status.status','blocked'), ('status.operator_hold',True),
    ('status.progress.smoke',False), ('error','dispatch failed'), ('pack_error','missing file'),
    ('handoff.restoration.clock_sha256',''), ('handoff.recording_ids',['one','one']),
    ('handoff.reserved_ids',['two']), ('gate.recordings_verified',0), ('gate.rig_released',False),
    ('gate.tranche','other'), ('gate.ledger_sha256','1'*64), ('gate.manifest_sha256','2'*64),
    ('gate.bundle_index_sha256',''), ('gate.bundle_digest','f'*64),
])
def test_stop_or_mismatched_receipt_refused(batch,path,value):
    result, gate, *_ = batch
    target = result
    if path.startswith('gate.'):
        target = gate
        path = path.removeprefix('gate.')
    *keys, last = path.split('.')
    for key in keys:
        target = target[key]
    target[last] = value
    with pytest.raises(ValueError):
        check_release(result, gate, 'b')


@pytest.mark.parametrize('field,value',[
    ('pending_exports',[{'id':'two'}]), ('physical_epoch',{'id':'two'}),
    ('recordings',{'two':'admitted'}), ('manifest_sha256','f'*64),
])
def test_matching_hash_cannot_authorize_an_unsettled_campaign(batch,field,value):
    result, gate, manifest, ledger = batch
    ledger[field] = value
    raw = json.dumps(ledger).encode()
    result['handoff']['ledger_sha256'] = gate['ledger_sha256'] = digest(raw)
    with pytest.raises(ValueError):
        check_settled(check_release(result,gate,'b'),manifest,raw)
