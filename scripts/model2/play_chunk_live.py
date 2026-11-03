"""Play the chunked Model 2 live on XR2: 60 fps capture -> model -> BLE digitizer.

Preconditions (see scripts/ops/ioscap and gui_run): the services agent is booted out,
hid_bridge.py runs for the digitizer, the capture app streams 207x448 frames to --fifo,
and this player was launched with gui_run AFTER the capture app.

Each episode: reset tap, settle, then play for --episode-seconds with one decision per
model.cfg.chunk frames sampled on a 60 Hz clock (the capture only sends frames when the screen changes).
Stops at once if the stuck monitor or the frame guard fires. Saves a review video and the
decisions per episode.
"""
from pathlib import Path
import argparse
import json
import time

import cv2
import numpy as np


GLOW_HSV = ((5, 25), 120, 150)    # True Skate's orange touch glow: hue range, min saturation, min value
DEAD_INPUT_FRAMES = 20             # planned touch frames, under 10% glowing -> the phone is not taking input


RESET_GRACE_S = 2.                 # a single frame after a reset can fail the guard (one stop, 2026-11-03); look again


def visible_within(reader, seconds, sleep=time.sleep):
    """Gameplay on screen in some frame within `seconds` (checked every 0.1 s); the guard itself is unchanged."""
    from trueskate_ai.model2.live_guard import gameplay_visible
    end = time.monotonic()+seconds
    while not gameplay_visible(reader.latest()[2]):
        if time.monotonic() >= end:
            return False
        sleep(.1)
    return True


def glow_pixels(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    (h0, h1), s0, v0 = GLOW_HSV
    return int(((hsv[..., 0] > h0) & (hsv[..., 0] < h1) & (hsv[..., 1] > s0) & (hsv[..., 2] > v0)).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True); p.add_argument('--fifo', required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--episode-seconds', type=float, default=6.); p.add_argument('--settle-seconds', type=float, default=3.)
    p.add_argument('--command-delay', type=float, default=.16)
    p.add_argument('--seed', type=int, help='planner: draw presses from their probability with this seed (default: threshold)')
    p.add_argument('--release', type=float, help='a down finger lifts only below this probability (default: press threshold); plain chunked models only')
    p.add_argument('--max-chunks', type=int, help="trained context in chunks (checkpoints from before 2026-10-29's fix lack it in meta)")
    args = p.parse_args()
    import torch
    from trueskate_ai.control.live_touch import LiveTouch
    from trueskate_ai.model2.chunk_player import FRAME_S, Player, Sender
    from trueskate_ai.model2.plan_policy import load_any as load
    from trueskate_ai.model2.live_capture import CaptureReader, StuckMonitor
    from trueskate_ai.model2.live_guard import gameplay_visible
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    model, meta = load(args.checkpoint)
    max_chunks = args.max_chunks or meta.get('max_chunks')
    if not max_chunks: raise SystemExit('--max-chunks required: longest training clip in chunks')
    chunk = model.cfg.chunk
    if args.episode_seconds/(chunk*FRAME_S) > max_chunks:
        raise SystemExit(f'--episode-seconds exceeds the trained context ({max_chunks*chunk*FRAME_S:.1f} s)')
    player = Player(model, meta['lag'], command_delay_s=args.command_delay, release=args.release, max_chunks=max_chunks, seed=args.seed)
    reader = CaptureReader(args.fifo).start()
    t0 = time.monotonic()
    while reader.latest() is None:
        if time.monotonic()-t0 > 15: raise RuntimeError('no capture frames')
        time.sleep(.01)
    if not gameplay_visible(reader.latest()[2]): raise RuntimeError('True Skate not on screen at start')
    summary = dict(checkpoint=str(args.checkpoint), meta={k: v for k, v in meta.items() if k != 'val'}, episodes=[])
    stop_reason = None
    with LiveTouch() as touch:
        for ep in range(args.episodes):
            touch.frame([(0, 0, 0), (0, 0, 0)]); time.sleep(.3)   # a hold cut off by the reset tap can wedge XR1's touch input
            touch.reset_tap(); time.sleep(args.settle_seconds)
            if not visible_within(reader, RESET_GRACE_S):
                cv2.imwrite(str(args.out/f'episode-{ep:02d}-not-visible.jpg'), cv2.cvtColor(reader.latest()[2], cv2.COLOR_RGB2BGR))
                stop_reason = 'True Skate not on screen after reset'; break
            player.reset()
            monitor = StuckMonitor(gameplay_visible=gameplay_visible)
            sender = Sender(touch, lambda: player.timeline, args.command_delay,
                            on_touch=lambda t: monitor.touched(t, reader.latest()[2]))
            ticks, video, late, glow, planned_down = [], [], 0, 0, 0
            sender.start(); start = time.monotonic(); next_tick = start
            while time.monotonic()-start < args.episode_seconds:
                now = time.monotonic()
                if now < next_tick: time.sleep(next_tick-now); continue
                if now-next_tick > 2*FRAME_S: late += 1; next_tick = now   # fell behind: skip, never replay stale frames
                latest = reader.latest()
                ticks.append((next_tick, len(ticks), latest[2])); video.append(latest[2])
                planned_down += player.timeline.at(next_tick)[0] > .5; glow += glow_pixels(latest[2]) > 15
                next_tick += FRAME_S
                if len(ticks) % chunk == 0:
                    player.decide(ticks[-chunk:])
                reason = sender.error and f'sender: {sender.error}' or (reader.closed.is_set() and 'capture closed') \
                    or monitor.check(time.monotonic(), latest, reader.since(time.monotonic()-.6))
                if reason: stop_reason = reason; break
            sender.stop_event.set(); sender.join(1)
            if sender.is_alive(): stop_reason = stop_reason or 'sender did not stop'
            try:
                touch.frame([(0, 0, 0), (0, 0, 0)])
            except Exception as exc:          # board already lifted and locked (ABORT); keep the evidence
                stop_reason = stop_reason or f'final lift: {exc}'
            path = args.out/f'episode-{ep:02d}.mp4'
            size = (video[0].shape[1]//2*2+2, video[0].shape[0])   # H.264 needs an even width (207 -> 208)
            w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'avc1'), 60, size)   # rig OpenCV: AVFoundation only
            if not w.isOpened(): raise RuntimeError(f'cannot write {path}')
            for f in video: w.write(cv2.cvtColor(cv2.resize(f, size), cv2.COLOR_RGB2BGR))
            w.release()
            if stop_reason: cv2.imwrite(str(args.out/f'episode-{ep:02d}-stop.png'), cv2.cvtColor(video[-1], cv2.COLOR_RGB2BGR))
            if planned_down >= DEAD_INPUT_FRAMES and glow < .1*planned_down:   # live-04 ep 2: 5 glow / 79 planned
                stop_reason = stop_reason or f'no touch glow on {planned_down} planned touch frames: the phone is not taking digitizer input'
            infer = [d['infer_ms'] for d in player.decisions]
            row = dict(episode=ep, ticks=len(ticks), late_skips=late, decisions=len(player.decisions), frames_sent=sender.sent,
                       region_refusals=len(sender.refusals), planned_down_frames=int(planned_down), glow_frames=int(glow), infer_ms_p50=float(np.median(infer)) if infer else None,
                       infer_ms_max=max(infer, default=None), stop_reason=stop_reason, video=str(path))
            (args.out/f'episode-{ep:02d}-decisions.json').write_text(json.dumps(player.decisions))
            summary['episodes'].append(row); print(json.dumps(row), flush=True)
            if stop_reason: break
    summary['stop_reason'] = stop_reason
    (args.out/'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
