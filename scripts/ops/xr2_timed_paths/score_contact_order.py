"""Locate XR2 contact loss or cancellation relative to the last completed USB down."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from .analyze import PHONE_XY_TOLERANCE, delta_ms
from .clock_envelope import fit, phone_exchanges, read_lines, usb_exchanges
from .export_game_labels import connected, load, source_contacts


def trials(actual, events, phone_clock, board_clock):
    by_id = defaultdict(list)
    for row in events:
        if row.get('kind') == 'touch':
            if row['touch_type'] != 0:
                raise ValueError('expected direct UIKit touches')
            by_id[row['contact_id']].append(row)
    for rows in by_id.values():
        rows.sort(key=lambda r: (r['sample_uptime_s'], r['callback_id']))
    groups = connected([(c['finger'], c['path'][0][1], c['lift'][1]) for c in actual])
    assigned = set()
    result = []
    for group in groups:
        strokes = [actual[i] for i in group]
        last_down = strokes[-1]['path'][0][1]
        rows = []
        for c in strokes:
            _, down, x, y = c['path'][0]
            matches = []
            for key, trace in by_id.items():
                first = trace[0]
                if key in assigned or first['phase'] != 'began':
                    continue
                lag = delta_ms(phone_clock, board_clock, first['sample_uptime_s'], down)
                if lag[0] <= 100 and lag[1] >= -100 and math.dist((first['x'], first['y']), (x/10000, y/10000)) <= .025:
                    matches.append(key)
            row = dict(finger=c['finger'], gesture_id=c['gesture']['gesture_id'],
                       status='ambiguous' if matches else 'absent')
            rows.append(row)
            if len(matches) != 1:
                continue
            key, = matches
            assigned.add(key)
            trace = by_id[key]
            first, last = trace[0], trace[-1]
            edges = [r['phase'] for r in trace if r['phase'] in ('began', 'ended', 'cancelled')]
            terminal = edges[-1] if edges in (['began', 'ended'], ['began', 'cancelled']) else 'incomplete'
            row.update(status=terminal, phone_id=key, phone_began_s=first['sample_uptime_s'],
                       phone_last_s=last['sample_uptime_s'],
                       last_sample_minus_final_usb_down_ms=delta_ms(phone_clock, board_clock, last['sample_uptime_s'], last_down),
                       last_sample_minus_usb_lift_ms=delta_ms(phone_clock, board_clock, last['sample_uptime_s'], c['lift'][1]))
            if 'callback_uptime_s' in first:
                row['began_callback_minus_began_sample_ms'] = 1000 * (first['callback_uptime_s'] - first['sample_uptime_s'])
            if len(c['path']) == 1:
                row['stationary_off_path_samples'] = [
                    dict(x=r['x'], y=r['y'], phase=r['phase'], sample_uptime_s=r['sample_uptime_s'])
                    for r in trace if math.dist((r['x'], r['y']), (x/10000, y/10000)) > PHONE_XY_TOLERANCE]
            if terminal == 'cancelled' and 'callback_uptime_s' in last:
                row['cancel_callback_minus_final_usb_down_ms'] = delta_ms(
                    phone_clock, board_clock, last['callback_uptime_s'], last_down)
        overlap = None
        if all(r['status'] == 'ended' for r in rows):
            overlap = 1000 * (min(r['phone_last_s'] for r in rows) - max(r['phone_began_s'] for r in rows))
        order = [r['finger'] for r in rows]
        observed = [r['finger'] for r in sorted((r for r in rows if 'phone_id' in r), key=lambda r: r['phone_began_s'])]
        result.append(dict(order=order, phone_onset_order=observed, phone_overlap_ms=overlap,
                           usb_overlap_ms=(min(c['lift'][1] for c in strokes) - last_down)/1000,
                           complete_ordered_overlap=overlap is not None and overlap > 0 and order == observed,
                           contacts=rows))
    return dict(trials=result, unassigned_phone_ids=sorted(set(by_id)-assigned))


def score(folder):
    phone = fit(phone_exchanges(folder/'phone-clock.jsonl'))
    board = fit(usb_exchanges([folder/'clock-preflight.json', folder/'clock-postflight.json']))
    if any(c.metrics['heldout_centerline_max_violation_ms'] > .01 for c in (phone, board)):
        raise ValueError('independent clock exchange holdout failed')
    plan = load(folder/'plan.json')
    if plan.get('target') != 'standalone-touch-receiver':
        raise ValueError('requires standalone touch receiver capture')
    actual = source_contacts(load(folder/'receipts.json'), plan)
    events = read_lines(folder/'phone.jsonl')
    if {(r['width'], r['height']) for r in events if r.get('kind') == 'geometry'} != {(414, 896)}:
        raise ValueError('expected XR2 native receiver geometry')
    return trials(actual, events, phone, board)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(score(parser.parse_args().folder), indent=2, allow_nan=False))
