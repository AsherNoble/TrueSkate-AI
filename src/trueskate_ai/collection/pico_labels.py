"""Onset initialization and historical Pico label inspection.

New training labels use pico_trajectory and pico_motion_alignment. frame_states is
retained only to inspect historical labels; it is never a fallback for new runs.

The Pico stamps every touch report on its clock. A report shows on video a fixed delay
later, so one line maps the two clocks: video time = board time x (1 + drift) + offset.
The offset is fitted per recording on gestures whose glow is bright in its first frame
(fast ones; slow ones fade in and read late). The drift belongs to the two crystals, so
it is fitted once over many recordings and passed in. Labels follow the agreed
convention: a touch belongs to the first frame that shows it.
"""
from __future__ import annotations

import numpy as np

WIDTH, HEIGHT = 414, 896                 # masks are measured at the phone's logical size
ORANGE_LOW, ORANGE_HIGH = (5, 120, 140), (35, 255, 255)   # OpenCV HSV, the finger glow
DISC_PX = 12                             # where a touch-down's glow is looked for
CLEAR_PX = 60                            # the other finger must stay this far from the disc
BRIGHT = 60                              # orange pixels in the disc: a crisp first frame
MIN_FIT, MAX_SD_MS = 8, 15.              # a recording needs this many bright onsets, this tight
HALF_FRAME_S = .5 / 60


def board_seconds(meta):
    """Transitions as (seconds since the session origin, [finger, (down, x, y)]) arrays."""
    rows = np.asarray(meta['transitions'], float)
    seconds = (rows[:, 0] - meta['player']['origin_board_us']) / 1e6
    states = rows[:, 1:7].reshape(-1, 2, 3).copy()
    states[:, :, 1:] /= 10000.
    return seconds, states


def touch_downs(meta):
    """One row per gesture: board time and position of its first report, and whether the
    other finger comes within CLEAR_PX of that point from 0.1 s before to 0.35 s after."""
    seconds, states = board_seconds(meta)
    first = meta['player']['first_tick']
    rows = []
    for gesture in meta['gestures']:
        finger = gesture['finger']
        planned = (first + gesture['down_tick']) / 60
        hits = np.flatnonzero((seconds >= planned - .003) & (states[:, finger, 0] == 1))
        if not len(hits):
            raise ValueError('a planned gesture has no touch report')
        i = hits[0]
        x, y = states[i, finger, 1:]
        near = (seconds >= seconds[i] - .1) & (seconds <= seconds[i] + .35) & (states[:, 1 - finger, 0] == 1)
        other = states[near, 1 - finger, 1:]
        crowded = bool(len(other) and np.min(np.hypot((other[:, 0] - x) * WIDTH, (other[:, 1] - y) * HEIGHT)) < CLEAR_PX)
        overlaps = any(o is not gesture and o['onset_ms'] < gesture['onset_ms'] + gesture['times_ms'][-1] + 250
                       and gesture['onset_ms'] < o['onset_ms'] + o['times_ms'][-1] + 250 for o in meta['gestures'])
        rows.append(dict(board_s=float(seconds[i]), x=float(x), y=float(y), finger=finger,
                         duration_ms=float(gesture['times_ms'][-1]), overlaps=overlaps, crowded=crowded))
    return rows


def coarse_lag(meta, pts, counts):
    """Seconds from board time to video time, to the nearest frame: the lag at which
    'a finger is down' best matches the orange pixel count above its recent floor."""
    seconds, states = board_seconds(meta)
    grid = np.arange(0, pts[-1], 1 / 60)
    floor = np.array([counts[max(0, i - 45):i + 1].min() for i in range(len(counts))])
    orange = np.clip(np.interp(grid, pts, counts - floor), 0, 3000)
    down = np.zeros_like(grid)
    relative = seconds - seconds[0]
    for a, b, d in zip(relative[:-1], relative[1:], states[:-1, :, 0].any(axis=1)):
        if d:
            down[(grid >= a) & (grid < b + .1)] = 1
    down -= down.mean()
    score = [float((orange[k:] * down[:len(orange) - k]).sum()) for k in range(min(480, len(orange)))]
    return int(np.argmax(score)) / 60 - seconds[0]


def onset_samples(meta, pts, mask):
    """For each gesture, the first frame its glow shows at the touch-down point.

    `mask(i)` is frame i's boolean orange mask at WIDTH x HEIGHT. Returns the touch_downs
    rows that were seen, with 'video_s' and 'first_count' added.
    """
    counts = np.array([int(mask(i).sum()) for i in range(len(pts))], float)
    lag = coarse_lag(meta, pts, counts)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    seen = []
    for row in touch_downs(meta):
        if row['crowded']:
            continue
        disc = (xs - row['x'] * WIDTH) ** 2 + (ys - row['y'] * HEIGHT) ** 2 < DISC_PX ** 2
        start = int(np.searchsorted(pts, row['board_s'] + lag - .10))
        if start < 2 or start + 20 >= len(pts):
            continue
        before = max(int((mask(i) & disc).sum()) for i in range(start - 2, start + 1))
        if before > 10:                    # an earlier trail is still glowing there
            continue
        for i in range(start + 1, start + 20):
            count = int((mask(i) & disc).sum())
            if count >= before + 3:
                seen.append(dict(row, video_s=float(pts[i]), first_count=count))
                break
    return seen


def fit_offset(samples, drift):
    """Offset (s) for one recording at a given drift, on bright single-finger onsets.

    Returns {'offset_s', 'in_fit', 'sd_ms', 'ok'}; `ok` is the admission rule.
    """
    rows = [s for s in samples if s['first_count'] >= BRIGHT and not s['overlaps']]
    if len(rows) < MIN_FIT:
        return dict(offset_s=None, in_fit=len(rows), sd_ms=None, ok=False)
    delta = np.array([s['video_s'] - s['board_s'] * (1 + drift) for s in rows])
    keep = np.abs(delta - np.median(delta)) < .030
    offset = float(delta[keep].mean())
    sd = float(delta[keep].std() * 1000)
    return dict(offset_s=offset, in_fit=int(keep.sum()), sd_ms=sd,
                ok=bool(keep.sum() >= MIN_FIT and sd <= MAX_SD_MS))


def pooled_drift(recordings):
    """One drift for many recordings: the slope of onset delay against board time, each
    recording about its own mean. `recordings` is a list of onset_samples results."""
    xs, ys = [], []
    for samples in recordings:
        rows = [s for s in samples if s['first_count'] >= BRIGHT and not s['overlaps']]
        if len(rows) < MIN_FIT:
            continue
        board = np.array([s['board_s'] for s in rows])
        delta = np.array([s['video_s'] - s['board_s'] for s in rows])
        keep = np.abs(delta - np.median(delta)) < .030
        xs.append(board[keep] - board[keep].mean())
        ys.append(delta[keep] - delta[keep].mean())
    if not xs:
        raise ValueError('no recording has enough bright onsets')
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())


def frame_states(meta, pts, offset, drift):
    """[frame, finger, (down, x, y)]: the last report each frame shows.

    The offset is the mean wait until the first frame that shows a report, which includes
    half a frame of waiting for the next frame; hence the half-frame allowance.
    """
    seconds, states = board_seconds(meta)
    shown = seconds * (1 + drift) + offset
    index = np.searchsorted(shown, np.asarray(pts) + HALF_FRAME_S, side='right') - 1
    result = np.zeros((len(pts), 2, 3), np.float32)
    valid = index >= 0
    result[valid] = states[index[valid]]
    result[result[:, :, 0] == 0] = 0
    return result


def gesture_events(meta, offset, drift):
    """Per gesture: finger, touch-down and lift in video seconds (sub-frame), from reports."""
    seconds, states = board_seconds(meta)
    first = meta['player']['first_tick']
    events = []
    for gesture in meta['gestures']:
        finger = gesture['finger']
        down = np.flatnonzero((seconds >= (first + gesture['down_tick']) / 60 - .003) & (states[:, finger, 0] == 1))[0]
        up = down + np.flatnonzero(states[down:, finger, 0] == 0)[0]
        events.append(dict(finger=finger, down_s=float(seconds[down] * (1 + drift) + offset),
                           up_s=float(seconds[up] * (1 + drift) + offset)))
    return events
