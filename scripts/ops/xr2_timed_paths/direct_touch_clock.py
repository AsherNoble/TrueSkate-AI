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
from .clock_envelope import read_lines
from .export_game_labels import source_contacts


def match_contacts(folder):
    plan = load(folder / 'plan.json')
    if plan.get('target') != 'standalone-touch-receiver':
        raise ValueError('expected a signed-helper timed capture')
    ledger = load(folder / 'receipts.json')
    checked = analyze_trace(folder)
    if not checked['usb_matches_schedule']:
        raise ValueError('scheduled path differs from USB reports')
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


def score(contacts):
    solos = sorted(((p[0, 0], gid, p) for gid, solo, p in contacts if solo), key=lambda row: row[0])
    if len(solos) < 2:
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder), indent=2, allow_nan=False))
