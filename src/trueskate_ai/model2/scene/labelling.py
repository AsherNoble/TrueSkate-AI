"""Model 1 window signals are joined on original PTS before any episode decoding."""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import json
import os
import subprocess
import tempfile
from functools import lru_cache
import numpy as np
import torch
from trueskate_ai.model1.trick.decoder import fit_segments, refine, sample
from .sequence import Gesture, Sequence
from trueskate_ai.sim.timed_waypoints import TimedWaypoints

SIGNALS = ("xy", "contact", "down", "up")
ENDPOINT_SIGNALS = (*SIGNALS, "down_xy", "up_xy")
from trueskate_ai.model1.trick.model import ENDPOINT_ARCHITECTURE, COMMAND_TARGETS


def signal_names(values):
    if ("down_xy" in values) != ("up_xy" in values):
        raise ValueError("both endpoint signals required")
    return ENDPOINT_SIGNALS if "down_xy" in values else SIGNALS

MODEL1_SCHEMA = "model1_trick_v1"
MODEL1_BUNDLE = "840aa6dba396c74100e79ff6274125b1972c8fe71c704c8c74a65f5a39de02ad"


def _validate_checkpoint(data, *, endpoint=False):
    if endpoint:
        config = data.get("config", {})
        if (data.get("schema") != MODEL1_SCHEMA or config.get("architecture") != ENDPOINT_ARCHITECTURE
                or config.get("target_semantics") != COMMAND_TARGETS
                or data.get("validated_teacher") is not True):
            raise ValueError("opt-in teacher requires validated endpoint architecture and WDA command semantics")
        return data
    if (data.get("schema") != MODEL1_SCHEMA or data.get("epoch") != 46
            or data["config"]["identity"].get("bundle") != MODEL1_BUNDLE):
        raise ValueError("sprint requires Trick Model 1 MVP v0, 128×288, epoch 46")
    return data


def _build_model(data, device):
    from trueskate_ai.model1.trick.model import TrickModel
    recipe = data["config"]["recipe"]
    options = dict(endpoints=True) if data["config"].get("architecture") == ENDPOINT_ARCHITECTURE else {}
    model = TrickModel(recipe["base_channels"], **options).to(device).eval()
    model.load_state_dict(data["model"])
    return model


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class LoadedModel:
    """The fixed sprint checkpoint, loaded once and safe to share across clips."""

    model: torch.nn.Module
    checkpoint: Path
    checkpoint_identity: str
    device: str


def load_model1(checkpoint, device="cpu", *, endpoint=False):
    """Load the approved epoch-46 checkpoint once and retain its content identity."""
    checkpoint = Path(checkpoint).resolve()
    data = _validate_checkpoint(torch.load(checkpoint, map_location="cpu", weights_only=False), endpoint=endpoint)
    identity = _file_sha256(checkpoint)
    return LoadedModel(_build_model(data, device), checkpoint, identity, str(device))


def _validate_signals(signals, expected_length=None):
    times = np.asarray(signals["times"])
    n = len(times)
    if n < 2 or (expected_length is not None and n != expected_length):
        raise ValueError("cached inference frame count does not match source")
    if np.asarray(signals["xy"]).shape != (n, 2):
        raise ValueError("cached xy shape does not match source")
    for name in signal_names(signals):
        expected = (n, 2) if name.endswith("xy") else (n,)
        if np.asarray(signals[name]).shape != expected:
            raise ValueError(f"cached {name} shape does not match source")
    for name in ("contact", "down", "up", "window_start"):
        if np.asarray(signals[name]).shape != (n,):
            raise ValueError(f"cached {name} shape does not match source")
    if not all(np.isfinite(np.asarray(signals[name])).all()
               for name in ("times", *signal_names(signals))):
        raise ValueError("cached inference contains nonfinite values")
    return {name: np.asarray(signals[name]) for name in ("times", *signal_names(signals), "window_start")}


class InferenceCache:
    """Resumable per-source inference cache keyed by source stat and checkpoint bytes."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key_for(source, loaded):
        source = Path(source).resolve()
        stat = source.stat()
        identity = dict(source=str(source), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                        inode=getattr(stat, "st_ino", None),
                        checkpoint_sha256=loaded.checkpoint_identity,
                        checkpoint_epoch=46, checkpoint_schema=MODEL1_SCHEMA,
                        checkpoint_bundle=MODEL1_BUNDLE)
        if getattr(loaded.model, "endpoints", False) is True:
            identity.pop("checkpoint_epoch")
            identity.pop("checkpoint_bundle")
            identity.update(checkpoint_architecture=ENDPOINT_ARCHITECTURE,
                            checkpoint_target_semantics=COMMAND_TARGETS)
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest(), identity

    def infer(self, source, loaded, device=None):
        if not isinstance(loaded, LoadedModel):
            raise TypeError("InferenceCache requires a LoadedModel from load_model1")
        if device is None:
            device = loaded.device
        if str(device) != loaded.device:
            raise ValueError("inference device differs from the loaded checkpoint device")
        source = Path(source).resolve()
        key, identity = self.key_for(source, loaded)
        target = self.directory/f"{key}.npz"
        expected_times = video_times(source)
        expected = len(expected_times)
        stat = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != (identity["size"], identity["mtime_ns"]):
            raise ValueError("source video changed during cache lookup; retry with a stable file")
        if target.is_file():
            try:
                with np.load(target, allow_pickle=False) as saved:
                    metadata = json.loads(str(saved["cache_identity"].item()))
                    names = ENDPOINT_SIGNALS if getattr(loaded.model, "endpoints", False) is True else SIGNALS
                    signals = {name: saved[name] for name in ("times", *names, "window_start")}
                if metadata == identity:
                    checked=_validate_signals(signals, expected)
                    if not np.array_equal(checked['times'],expected_times): raise ValueError('cached timestamps differ from source')
                    return checked
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                # An interrupted or old cache entry is disposable; its source remains intact.
                pass
        before = (source.stat().st_size, source.stat().st_mtime_ns)
        if before != (identity["size"], identity["mtime_ns"]):
            raise ValueError("source video changed during cache lookup; retry with a stable file")
        signals = infer_video(source, loaded.checkpoint, device, model=loaded.model)
        after = (source.stat().st_size, source.stat().st_mtime_ns)
        if before != after or after != (identity["size"], identity["mtime_ns"]):
            raise ValueError("source video changed during inference; refusing to cache stale signals")
        signals = _validate_signals(signals, expected)
        if not np.array_equal(signals['times'],expected_times): raise ValueError('inference timestamps differ from source')
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".npz", delete=False) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, cache_identity=json.dumps(identity, sort_keys=True), **signals)
            os.replace(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return signals


def _ffprobe_video_times(path):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "frame=best_effort_timestamp_time", "-of", "json", str(path)],
                            check=True, capture_output=True, text=True)
    return result.stdout


def _validated_video_times(stdout):
    times = np.array([float(f["best_effort_timestamp_time"]) for f in json.loads(stdout)["frames"]])
    # ffprobe decimal PTS can subtract to 0.050000000000000266 for exactly 50 ms.
    if (len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or not 58 <= 1/np.median(np.diff(times)) <= 62 or np.max(np.diff(times)) > .05+1e-9):
        raise ValueError("need native ~60 Hz video, at least two frames, without large timing gaps")
    return times


def _probe_video_times(path):
    return _validated_video_times(_ffprobe_video_times(path))


def _video_identity(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, getattr(stat, "st_ino", None)


def _identity_matches(path, expected):
    try:
        return _video_identity(path) == expected
    except FileNotFoundError:
        return False


@lru_cache(maxsize=128)
def _cached_video_times(path, size, mtime_ns, inode):
    source = Path(path)
    identity = (size, mtime_ns, inode)
    if not _identity_matches(source, identity):
        raise ValueError("source video changed before timestamp probe; retry with a stable file")
    stdout = _ffprobe_video_times(source)
    if not _identity_matches(source, identity):
        raise ValueError("source video changed during timestamp probe; retry with a stable file")
    return _validated_video_times(stdout)


def video_times(path):
    source = Path(path).resolve()
    try:
        identity = _video_identity(source)
    except FileNotFoundError:
        # Keep the historical probe behavior for virtual or not-yet-created paths;
        # without a stat identity there is no safe cache key.
        return _probe_video_times(source)
    times = _cached_video_times(str(source), *identity)
    if not _identity_matches(source, identity):
        raise ValueError("source video changed during timestamp lookup; retry with a stable file")
    return times.copy()


def window_starts(length):
    if length < 2:
        raise ValueError("at least two native frames required")
    # Final partial window is padded only for inference, never emitted as real data.
    return list(range(0, max(1, length-60), 60))


def join_windows(windows, length):
    """Choose one window for ALL signals at a frame; equal margins favour earlier start."""
    names = signal_names(windows[0][1])
    if any(signal_names(values) != names for _, values in windows):
        raise ValueError("teacher signals differ between windows")
    output = {k: np.empty((length, 2) if k.endswith("xy") else length) for k in names}
    quality = np.full(length, -1)
    owner = np.full(length, -1, dtype=int)
    for start, values in sorted(windows, key=lambda x: x[0]):
        n = min(120, length-start)
        for j in range(n):
            margin = min(j, n-1-j)
            i = start+j
            if margin > quality[i]:
                for key in names:
                    output[key][i] = values[key][j]
                quality[i], owner[i] = margin, start
    if np.any(owner < 0) or not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError("incomplete or nonfinite window signals")
    return dict(**output, window_start=owner)


@torch.inference_mode()
def infer_video(path, checkpoint, device="cpu", *, model=None):
    """Infer a source clip; callers may pass a loaded model to amortize setup."""
    if isinstance(model, LoadedModel):
        if Path(checkpoint).resolve() != model.checkpoint or str(device) != model.device:
            raise ValueError("loaded Model 1 does not match the requested checkpoint/device")
        model = model.model
    if model is None:
        data = _validate_checkpoint(torch.load(checkpoint, map_location="cpu", weights_only=False))
        model = _build_model(data, device)
    else:
        model = model.to(device).eval()
    times = video_times(path)
    stderr = tempfile.TemporaryFile()
    process = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
                                "-vf", "scale=128:288:flags=area", "-fps_mode", "passthrough",
                                "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                               stdout=subprocess.PIPE, stderr=stderr)
    frame_bytes = 128*288*3
    windows, buffer, decoded, base = [], [], 0, 0
    try:
        for start in window_starts(len(times)):
            while decoded < min(start+120, len(times)):
                raw = process.stdout.read(frame_bytes)
                if len(raw) != frame_bytes:
                    raise ValueError("decoded frame count differs from PTS")
                buffer.append(np.frombuffer(raw, np.uint8).reshape(288, 128, 3))
                decoded += 1
            frames = buffer[start-base:start-base+120]
            n = len(frames)
            local_times = times[start:start+n]-times[start]
            if n < 120:
                frames += [frames[-1]]*(120-n)
                local_times = np.r_[local_times, local_times[-1]+np.arange(1, 121-n)/60]
            video = torch.from_numpy(np.stack(frames).transpose(0, 3, 1, 2))[None].to(device)
            prediction = model(video, torch.tensor(local_times, dtype=torch.float32, device=device)[None])
            windows.append((start, {k: prediction[k][0].cpu().numpy() for k in (ENDPOINT_SIGNALS if getattr(model, "endpoints", False) is True else SIGNALS)}))
            remove = min(60, len(buffer))
            buffer, base = buffer[remove:], base+remove
        if process.stdout.read(1):
            raise ValueError("decoded video contains more frames than PTS")
        if process.wait():
            stderr.seek(0)
            raise ValueError("FFmpeg decode failed: " + stderr.read().decode(errors="replace"))
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.kill(); process.wait()
        stderr.close()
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
        if release <= onset:
            # Opposing sub-frame refinements can meet for a two-frame run.
            # Keep its observed span visible instead of crashing the whole import.
            onset, release = float(times[a]), float(times[b])
            flags.append("nonpositive_refined_duration")
        duration = release-onset
        if not .05 <= duration <= .6:
            flags.append("outside_model1_50_600ms_training")
        grid = np.linspace(onset, release, max(2, round(duration*200)+1))
        dense = sample(times[a:b+1], xy[a:b+1], grid)
        if "down_xy" in signals:
            dense[0] = sample(times, signals["down_xy"], [onset])[0]
            dense[-1] = sample(times, signals["up_xy"], [release])[0]
        from trueskate_ai.model1.trick.decoder import ENDPOINT_FIT_TOLERANCE, FIT_TOLERANCE, compiler_validity
        tolerance = ENDPOINT_FIT_TOLERANCE if "down_xy" in signals else FIT_TOLERANCE
        indices, relative, residual = fit_segments(grid, dense, tolerance=tolerance)
        valid, failure = compiler_validity(dense[indices], relative[indices], residual, tolerance=tolerance)
        if "down_xy" in signals and not valid:
            flags.append("compiler_invalid: "+failure)
        if residual > tolerance:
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
