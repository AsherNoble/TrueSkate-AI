"""Estimate UIKit sample time directly from disjoint, matched HID contacts on one boot.

Offline diagnostic on a timed signed-helper recording. Output predicts the sample
timestamp assigned by iOS. It cannot time a physical touch, a callback or a game frame.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .acquisition_clock import load
from .analyze import analyze_trace, completed, contacts, phone_contacts, PHONE_XY_TOLERANCE
from .clock_envelope import read_lines, usb_exchanges
from .export_game_labels import source_contacts


def match_contacts(folder, *, require_complete=False):
    plan = load(folder / 'plan.json')
    if plan.get('target') != 'standalone-touch-receiver':
        raise ValueError('expected a signed-helper timed capture')
    ledger = load(folder / 'receipts.json')
    checked = analyze_trace(folder)
    if not checked['usb_matches_schedule']:
        raise ValueError('scheduled path differs from USB reports')
    if require_complete and not (checked['raw_lifts_match'] and checked['phone_endpoints_within_tolerance']
                                 and checked['all_usb_positions_resolved']):
        raise ValueError('signed-helper anchor endpoints, USB lifts or received samples failed')
    observations = {r['id']: r for r in checked['observations']}
    if plan.get('version') == 1 and 'scheduled_knots' in plan and 'trajectory_version' not in ledger['summary']:
        # This archived 60 Hz schedule predates raw lift reporting. The analysis
        # above checks its actually completed positions and all press/lift times.
        actual = contacts(completed(ledger['execution_receipts']))
        for contact, gesture in zip(actual, sorted(plan['gestures'], key=lambda g: (g['onset_ms'], g['finger'])), strict=True):
            if contact['finger'] != gesture['finger']:
                raise ValueError('legacy finger order differs from schedule')
            contact['gesture'] = gesture
    else:
        actual = source_contacts(ledger, plan)
    phone = phone_contacts(read_lines(folder / 'phone.jsonl'), {})
    matched = []
    excluded = Counter()
    for contact in actual:
        gid = contact['gesture']['gesture_id']
        observed = observations[gid]
        if not observed['phone_matched'] or not observed.get('all_usb_positions_resolved'):
            excluded['unmatched, cancelled or unresolved path'] += 1
            continue
        events = phone[observed['phone_id']]
        positions = []
        for event in events:
            xy = event['x'], event['y']
            if event['phase'] != 'ended' and (not positions or xy != positions[-1][1]):
                positions.append((event['sample_uptime_s'], xy))
        if len(positions) != len(contact['path']):
            excluded['different number of changed positions'] += 1
            continue
        pairs = []
        for (stamp, xy), (_, completed_us, x, y) in zip(positions, contact['path'], strict=True):
            if np.linalg.norm(np.asarray(xy) - np.array([x, y]) / 10000) > PHONE_XY_TOLERANCE:
                raise ValueError('accepted phone path differs from completed USB coordinates')
            pairs.append((completed_us / 1e6, stamp))
        pairs.append((contact['lift'][1] / 1e6, events[-1]['sample_uptime_s']))
        lo, hi = contact['path'][0][1], contact['lift'][1]
        solo = all(other is contact or other['lift'][1] < lo or other['path'][0][1] > hi
                   for other in actual)
        matched.append((gid, solo, np.asarray(pairs)))
    return matched, dict(excluded)


def score(contacts, *, allow_insufficient=False):
    ids = set()
    for gid, _, pairs in contacts:
        if (gid in ids or pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < 2
                or not np.isfinite(pairs).all() or (np.diff(pairs[:, 0]) <= 0).any()
                or pairs[0, 1] >= pairs[-1, 1]):
            raise ValueError('invalid matched contact identity or timestamps')
        ids.add(gid)
    solos = sorted(((p[0, 0], gid, p) for gid, solo, p in contacts if solo), key=lambda row: row[0])
    if len(solos) < 2:
        if allow_insufficient:
            return None
        raise ValueError('need two distinct isolated bracketing contacts')
    _, first_id, first = solos[0]
    _, last_id, last = solos[-1]
    anchors = np.concatenate([first[[0, -1]], last[[0, -1]]])
    if (np.diff(anchors, axis=0) <= 0).any():
        raise ValueError('bracketing press/lift timestamps overlap or reversed')
    origin = anchors[0]
    x, y = (anchors - origin).T
    slope, intercept = np.polyfit(x, y, 1)
    def residual_ms(pairs):
        return 1000 * ((pairs[:, 1] - origin[1]) - ((pairs[:, 0] - origin[0]) * slope + intercept))
    rows = []
    residuals = []
    edges = []
    for gid, solo, pairs in contacts:
        if gid in (first_id, last_id) or not (anchors[1, 0] < pairs[0, 0] < pairs[-1, 0] < anchors[2, 0]):
            continue
        error = residual_ms(pairs)
        residuals.extend(error)
        edges.extend(error[[0, -1]])
        rows.append(dict(gesture=gid, solo=solo, samples=len(error), down_ms=error[0], lift_ms=error[-1],
                         worst_absolute_ms=float(np.max(abs(error)))))
    if not rows:
        if allow_insufficient:
            return None
        raise ValueError('no complete matched gesture between the held-out boundaries')
    absolute = np.abs(residuals)
    return dict(anchors=[first_id, last_id], anchor_span_s=float(x[-1]),
                board_origin_s=origin[0], phone_sample_origin_s=origin[1]+intercept, slope=float(slope),
                anchor_residuals_ms=residual_ms(anchors).tolist(), withheld_gestures=len(rows),
                withheld_samples=len(absolute), median_absolute_ms=float(np.median(absolute)),
                p95_absolute_ms=float(np.quantile(absolute, .95)), worst_absolute_ms=float(absolute.max()),
                worst_edge_ms=float(np.max(np.abs(edges))), gestures=rows)


def analyze(folder):
    contacts, excluded = match_contacts(folder)
    return dict(schema='xr2-direct-touch-clock-diagnostic-v1', excluded=excluded, **score(contacts))


def score_stock_brackets(folder):
    """Check a proposed cross-app clock using six unused helper taps across the two ends."""
    from .touch_anchors import build
    from trueskate_ai.control.pico_timed_path import physical_step
    step = physical_step(load(folder / 'plan.json'))
    link = load(folder / 'touch-anchors.json')
    if (link.get('schema') != 'xr2-same-boot-touch-anchors-v1'
            or link.get('recording_uuid') != load(folder / 'recording.json')['uuid']
            or (link.get('before'), link.get('after')) != ('anchors-before', 'anchors-after')):
        raise ValueError('touch anchors are not bound to this stock recording')
    boot = link['board_boot_challenge']
    before, after = folder / 'anchors-before', folder / 'anchors-after'
    paths = [part / f'clock-{stage}.json' for part in (before, folder, after)
             for stage in ('preflight', 'postflight')]
    usb_exchanges(paths, expected_boot=boot)
    groups = []
    for part in (before, after):
        if (load(part / 'plan.json') != build(report_step_us=step) or load(part / 'player.json')['board_boot_challenge'] != boot
                or load(part / 'receipts.json')['summary'].get('board_boot_challenge') != boot):
            raise ValueError('helper schedule or board identity differs')
        matched, excluded = match_contacts(part, require_complete=True)
        if excluded or len(matched) != 4 or any(not solo for _, solo, _ in matched):
            raise ValueError('anchors did not deliver four isolated contacts')
        groups.append({gid: pairs for gid, _, pairs in matched})
    ledger = load(folder / 'receipts.json')
    if ledger['summary'].get('board_boot_challenge') != boot:
        raise ValueError('stock playback used a different board boot')
    actual = source_contacts(ledger, load(folder / 'plan.json'))
    start = min(c['path'][0][1] for c in actual) / 1e6
    end = max(c['lift'][1] for c in actual) / 1e6
    old, new = groups
    if any(set(group) != {1, 2, 3, 4} for group in groups):
        raise ValueError('unexpected helper tap identity')
    lo, hi = old[4][-1, 0], new[1][0, 0]
    if not (lo < start < end < hi and old[4][-1, 1] < new[1][0, 1]):
        raise ValueError('stock contacts fall outside the bracketing clock measurements')
    # The two outer contacts (one per side) are the only fitted press/lifts.
    # The other six taps, including both moving-finger tracks, stay independent.
    contacts = [(f'{stage}-{gid}', True, pairs) for stage, group in zip(('before', 'after'), groups)
                for gid, pairs in group.items()]
    fitted = score(contacts)
    if fitted['anchors'] != ['before-1', 'after-4'] or fitted['withheld_gestures'] != 6:
        raise ValueError('six independent bracketing helper taps were not verified')
    return dict(schema='xr2-stock-touch-clock-diagnostic-v1', recording_uuid=link['recording_uuid'],
                supported_board_s=[lo, hi], board_start_s=start, board_end_s=end,
                target='estimated UIKit sample time', **fitted)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--stock', action='store_true', help='check same-boot before/after helper runs around stock play')
    args = parser.parse_args()
    report = score_stock_brackets(args.folder) if args.stock else analyze(args.folder)
    print(json.dumps(report, indent=2, allow_nan=False))
