"""Tunnel-batch timing for a round wrapper, sized by recording length and Wi-Fi tunnel lifetime.

One tunnel batch runs capture-ahead for `minutes` (takes, then admission), then a
bounded native drain. No new take starts after `cutoff_minutes`. With the native
handoff the batch ends once the last movie is saved and the next batch's worker
decodes it, so the drain is only needed for the final batch.

Measured per take (LONG-RECORDING-20261208, rounds 2-3b): ~40 s setup before the
recorder, the recording, ~17 s of post-stop proofs, then the exact pull over the
Wi-Fi tunnel (~45-60 s for two minutes, ~80 s for three, ~14 s for one). The
last take must finish its pull inside `minutes`.

The strict full decode that follows the pull (~200 s for two minutes, ~265-300 s
for three, two threads) runs in the native worker while the next take records;
with at most two stopped movies on the phone, a take waits for native capacity
(--native-capacity-wait) rather than starting a third. For three-minute takes
the worker (pull + decode ~350 s) is slower than the physical take (~255 s), so
two-movie waits are expected and bounded by the physical cutoff. Undrained
movies at the final batch are recovered by the next wrapper's exact native
recovery on a fresh tunnel (unchanged).
"""
import math

DRAIN_S = 180          # wrapper --native-drain-seconds (capture-ahead allows 30..180)
CONNECT_S = 40         # tunnel connect, firmware/phone checks before the first take
SETUP_S = 40
POST_S = 17
PULL_S_PER_RECORDED_MIN = 27   # ~80 s for a 3-minute HEVC movie (~430 MB)
SAFETY_S = 30


def take_seconds(recording_minutes):
    return SETUP_S + 60 * recording_minutes + POST_S + PULL_S_PER_RECORDED_MIN * recording_minutes


def batch_timing(recording_minutes, tunnel_seconds, *, remaining_seconds=None):
    """Return wrapper parameters for one batch: minutes, cutoff_minutes, max_takes."""
    if recording_minutes not in (1, 2, 3) or tunnel_seconds not in (900, 1800):
        raise ValueError('supported: 1-, 2- or 3-minute recordings; 900 s or 1800 s tunnel')
    # The batch (takes + admission) and its drain must fit inside the tunnel.
    budget = tunnel_seconds - DRAIN_S - SAFETY_S
    if remaining_seconds is not None:
        budget = min(budget, remaining_seconds)
    take = take_seconds(recording_minutes)
    # Latest start such that the take (incl. its pull) still ends inside the batch.
    cutoff = budget - take
    if cutoff <= CONNECT_S:
        raise ValueError('no complete take fits in this batch')
    max_takes = 1 + math.floor((cutoff - CONNECT_S) / take)
    return dict(minutes=round(budget / 60, 2), cutoff_minutes=round(cutoff / 60, 2),
                max_takes=max_takes, take_seconds=take, native_drain_seconds=DRAIN_S)


if __name__ == '__main__':
    import json
    for tunnel in (900, 1800):
        for minutes in (1, 2, 3):
            print(tunnel, minutes, json.dumps(batch_timing(minutes, tunnel)))
