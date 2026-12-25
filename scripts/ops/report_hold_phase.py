#!/usr/bin/env python3
"""Per-take display-hold phase against the phone's 5 s uptime cycle (read-only).

Round 1 lost many takes to holds at a fixed phase of the phone uptime modulo
5 s (HELD-FRAMES-20261207); a phone reboot cleared most. For every capture in
ROOT that has marker bookends, this writes ROOT/hold-phase.json with each
take's hold count, the share inside the two round-1 hot phases and the phone
uptime, so a reappearance is visible. It never changes a capture or ledger.
"""
import argparse
import json
from pathlib import Path
from uuid import UUID

import numpy as np

HOT = ((.14, .24), (1.33, 1.41))


def take(folder):
    from xr2_timed_paths.frame_witness.cadence import physical_recording
    from xr2_timed_paths.acquisition_clock import load
    uid = UUID(load(folder / 'recording.json')['uuid'])
    windows = load(folder / 'marker-bookends.json')['windows']
    phys, *_ = physical_recording(folder, uid, windows, .005)
    phys = np.asarray(phys, dtype=float)
    period = float(np.median(np.diff(phys)))
    steps = np.rint(np.diff(phys) / period).astype(int)
    holds = phys[np.flatnonzero(steps >= 2)]
    phase = holds % 5
    hot = int(sum(((phase > lo) & (phase < hi)).sum() for lo, hi in HOT))
    return dict(holds=int(len(holds)), hot_phase_holds=hot,
                hot_share=round(hot / len(holds), 3) if len(holds) else 0.,
                phase_histogram_0p5s=np.histogram(phase, bins=10, range=(0, 5))[0].tolist(),
                phone_uptime_h=round(float(phys[0]) / 3600, 2), frames=int(len(phys)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    a = p.parse_args()
    ledger = json.loads((a.root / 'campaign.json').read_text()) if (a.root / 'campaign.json').exists() else {}
    out = {}
    for folder in sorted(x for x in a.root.iterdir() if (x / 'marker-bookends.json').is_file()):
        try:
            row = take(folder)
        except Exception as exc:  # report, never stop
            row = dict(error=f'{type(exc).__name__}: {exc}'[:200])
        row['disposition'] = ledger.get('recordings', {}).get(folder.name)
        out[folder.name] = row
    (a.root / 'hold-phase.json').write_text(json.dumps(out, indent=1) + '\n')
    for rid, row in out.items():
        print(rid, row.get('disposition'), {k: row[k] for k in ('holds', 'hot_phase_holds', 'phone_uptime_h') if k in row}
              or row.get('error'))


if __name__ == '__main__':
    main()
