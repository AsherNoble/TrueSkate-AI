"""Model 1 window signals are joined on original PTS before any episode decoding."""
from pathlib import Path
import json
import subprocess
import cv2
import numpy as np
import torch
from trueskate_ai.model1.trick.decoder import fit_segments, refine, sample
from .sequence import Gesture, Sequence
from trueskate_ai.sim.timed_waypoints import TimedWaypoints

SIGNALS = ("xy", "contact", "down", "up")


def video_times(path):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "frame=best_effort_timestamp_time", "-of", "json", str(path)],
                            check=True, capture_output=True, text=True)
    times = np.array([float(f["best_effort_timestamp_time"]) for f in json.loads(result.stdout)["frames"]])
    if (len(times) < 120 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or not 58 <= 1/np.median(np.diff(times)) <= 62 or np.max(np.diff(times)) > .05):
        raise ValueError("need native ~60 Hz video, at least 120 frames, without large timing gaps")
    return times


def window_starts(length):
    if length < 120:
        raise ValueError("at least 120 native frames required")
    # Final partial window is padded only for inference, never emitted as real data.
    return list(range(0, max(1, length-60), 60))


def join_windows(windows, length):
    """Choose one window for ALL signals at a frame; equal margins favour earlier start."""
    output = {k: np.empty((length, 2) if k == "xy" else length) for k in SIGNALS}
    quality = np.full(length, -1)
    owner = np.full(length, -1, dtype=int)
    for start, values in sorted(windows, key=lambda x: x[0]):
        n = min(120, length-start)
        for j in range(n):
            margin = min(j, n-1-j)
            i = start+j
            if margin > quality[i]:
                for key in SIGNALS:
                    output[key][i] = values[key][j]
                quality[i], owner[i] = margin, start
    if np.any(owner < 0) or not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError("incomplete or nonfinite window signals")
    return dict(**output, window_start=owner)


@torch.inference_mode()
def infer_video(path, checkpoint, device="cpu"):
    from trueskate_ai.model1.trick.model import TrickModel
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    recipe = data["config"]["recipe"]
    if (data.get("schema") != "model1_trick_v1" or data["epoch"] != 46
            or data["config"]["identity"].get("bundle") !=
            "840aa6dba396c74100e79ff6274125b1972c8fe71c704c8c74a65f5a39de02ad"):
        raise ValueError("sprint requires Trick Model 1 MVP v0, 128×288, epoch 46")
    model = TrickModel(recipe["base_channels"]).to(device).eval()
    model.load_state_dict(data["model"])
    times = video_times(path)
    cap = cv2.VideoCapture(str(path))
    windows, buffer, decoded, base = [], [], 0, 0
    try:
        for start in window_starts(len(times)):
            while decoded < min(start+120, len(times)):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("decoded frame count differs from PTS")
                buffer.append(cv2.cvtColor(cv2.resize(frame, (128, 288)), cv2.COLOR_BGR2RGB))
                decoded += 1
            frames = buffer[start-base:start-base+120]
            n = len(frames)
            local_times = times[start:start+n]-times[start]
            if n < 120:
                frames += [frames[-1]]*(120-n)
                local_times = np.r_[local_times, local_times[-1]+np.arange(1, 121-n)/60]
            video = torch.from_numpy(np.stack(frames).transpose(0, 3, 1, 2))[None].to(device)
            prediction = model(video, torch.tensor(local_times, dtype=torch.float32, device=device)[None])
            windows.append((start, {k: prediction[k][0].cpu().numpy() for k in SIGNALS}))
            remove = min(60, len(buffer))
            buffer, base = buffer[remove:], base+remove
        if cap.read()[0]:
            raise ValueError("decoded video contains more frames than PTS")
    finally:
        cap.release()
    return dict(times=times, **join_windows(windows, len(times)))


def decode_recording(signals):
    """Contact runs on the WHOLE recording, split at paired lift/down peaks.

    Unlike the short-clip Model 1 decoder, this never imposes a four-gesture or
    600 ms ceiling. Out-of-training-support durations remain visible and flagged.
    Boundaries are proposals requiring episode review, not touch ground truth.
    """
    times, xy = signals["times"], signals["xy"]
    contact = np.asarray(signals["contact"]) >= 0
    edges = np.diff(np.r_[False, contact, False].astype(int))
    spans = []
    for a, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        # Adjacent touches can lack a negative-contact frame. Split only with both events.
        cuts = [i for i in range(a+2, stop-1) if signals["down"][i] > 0
                and signals["down"][i] > signals["down"][i-1]
                and signals["down"][i] >= signals["down"][i+1]
                and max(signals["up"][i-2:i]) > 0]
        starts = [int(a), *cuts]
        spans.extend(zip(starts, [c-1 for c in cuts]+[int(stop)-1]))
    gestures = []
    for a, b in spans:
        flags = []
        if a == 0 or b == len(times)-1:
            flags.append("touch_at_source_boundary")
        if b <= a:
            gestures.append(dict(onset_s=float(times[a]), release_s=float(times[b]),
                                 flags=flags+["single_frame_contact"], sequence_gesture=None))
            continue
        onset, release = refine(times, signals["down"], a), refine(times, signals["up"], b)
        duration = release-onset
        if not .05 <= duration <= .6:
            flags.append("outside_model1_50_600ms_training")
        grid = np.linspace(onset, release, max(2, round(duration*200)+1))
        dense = sample(times[a:b+1], xy[a:b+1], grid)
        indices, relative, residual = fit_segments(grid, dense)
        if residual > .01:
            flags.append("model1_four_segment_fit_inadequate")
        gestures.append(dict(onset_s=float(onset), release_s=float(release), flags=flags,
                             points=dense[indices].tolist(), times_ms=relative[indices].tolist(),
                             fit_residual=float(residual)))
    return gestures


def assemble_episodes(gestures, idle_s=1.):
    """Propose boundaries across idle gaps; no truncation or independent-window decoding."""
    groups = []
    for gesture in gestures:
        if not groups or gesture["onset_s"]-groups[-1][-1]["release_s"] > idle_s:
            groups.append([])
        groups[-1].append(gesture)
    return [episode_from_gestures(group) for group in groups]


def episode_from_gestures(gestures):
    first = gestures[0]["onset_s"]
    flags = sorted({flag for g in gestures for flag in g["flags"]})
    sequence = None
    try:
        sequence = Sequence(tuple(Gesture(round((g["onset_s"]-first)*1000), TimedWaypoints(
            tuple(tuple(p) for p in g["points"]), tuple(g["times_ms"]))) for g in gestures)).to_dict()
    except (KeyError, ValueError) as exc:
        flags.append(f"unrepresentable: {exc}")
    return dict(onset_s=first, end_s=gestures[-1]["release_s"], sequence=sequence, flags=flags)
