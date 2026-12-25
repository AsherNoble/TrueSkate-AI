"""Check a closed V4 collection against the storage agent's release receipt.

These checks bind the two receipts. The new owner must still check live bookings,
take the physical lease and verify that the archived local inputs have not changed.
"""
import hashlib
import json
import re


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def closed_result(result):
    """A partial quota can close. A missing stop field, hold or failed smoke cannot."""
    h = result.get('handoff')
    status = result.get('status') or {}
    progress = status.get('progress') or {}
    if (not h or status.get('status') != 'finished' or result.get('safe_to_release') is not True
            or result.get('error') or result.get('pack_error')
            or status.get('operator_hold') or result.get('operator_hold')
            or 'stop' not in progress or progress['stop'] is not None
            or progress.get('smoke') is not True or progress != h.get('progress')):
        raise ValueError('collector is stopped, held or missing a successful closure')
    restoration = status.get('restoration') or {}
    if (restoration != h.get('restoration')
            or not all(_sha(restoration.get(k)) for k in ('receipt_sha256', 'clock_sha256'))
            or not all(_sha(h.get(k)) for k in ('manifest_sha256', 'ledger_sha256', 'bundle_digest'))):
        raise ValueError('missing or different restoration or closed inputs')
    rows = h['admitted']
    ids = set(h['recording_ids'])
    if (not ids or len(ids) != len(h['recording_ids']) or len(ids) != len(rows)
            or ids != {r['id'] for r in rows} or not ids.issubset(h['reserved_ids'])
            or len(h['reserved_ids']) != len(set(h['reserved_ids']))
            or not all(_sha(r.get('admission_sha256')) and r['clips'] > 0
                       and 0 <= r['trainable_clips'] <= r['clips'] for r in rows)
            or not any(r['trainable_clips'] for r in rows)
            or sum(r['clips'] for r in rows) != progress.get('clips')):
        raise ValueError('admitted identities or counts differ from the closed result')
    return h


def check_release(result, gate, tranche):
    h = closed_result(result)
    if (gate.get('rig_released') is not True or gate.get('tranche') != tranche
            or any(h[k] != gate.get(k) for k in ('manifest_sha256', 'ledger_sha256', 'bundle_digest'))
            or gate.get('recordings_verified') != len(h['recording_ids'])
            or not _sha(gate.get('bundle_index_sha256'))):
        raise ValueError('storage release differs from the closed tranche')
    return h


def check_settled(h, manifest_bytes, ledger_bytes):
    """Recheck the live rig bytes before giving a new collector the physical lease."""
    if (hashlib.sha256(ledger_bytes).hexdigest() != h['ledger_sha256']
            or hashlib.sha256(manifest_bytes).hexdigest() != h['manifest_sha256']):
        raise ValueError('closed inputs changed after handoff')
    ledger = json.loads(ledger_bytes)
    reserved = [r['id'] for r in json.loads(manifest_bytes)['recordings']]
    if (ledger.get('manifest_sha256') != h['manifest_sha256']
            or sorted(reserved) != sorted(h['reserved_ids'])
            or ledger.get('pending_exports') != [] or ledger.get('physical_epoch')
            or set(h['recording_ids']) != {k for k,v in ledger['recordings'].items() if v == 'admitted'}):
        raise ValueError('unsettled ledger or unexpected recording identities')
