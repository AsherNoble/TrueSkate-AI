"""Exactly the same causal 6-frame/30-Hz sampler and RGB transform offline/live."""
import numpy as np
from trueskate_ai.model2.frame_prep import prep_frame_rgb

FRAME_COUNT, FPS, HEIGHT, WIDTH = 6, 30, 448, 207


def sample_indices(times, end_s):
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or not np.isfinite(end_s)):
        raise ValueError("finite strictly increasing frame times required")
    targets = end_s - np.arange(FRAME_COUNT-1, -1, -1)/FPS
    indices = np.searchsorted(times, targets, side="right")-1
    if indices[0] < 0:
        raise ValueError("insufficient 167 ms of observation history")
    if end_s-times[indices[-1]] > 1/FPS+.005:
        raise ValueError("missing recent observation frame")
    # Missing frames must not silently expand the effective observation window.
    if np.max(targets-times[indices]) > 1/FPS+.005:
        raise ValueError("gap in observation stream")
    return indices


def prepare(frames_bgr):
    if len(frames_bgr) != FRAME_COUNT:
        raise ValueError("six frames required")
    # Match cached training arrays and the fused encoder's warm-up input layout.
    # Stacking transposed HWC frames otherwise silently produces channels-last strides.
    return np.ascontiguousarray(np.stack([
        prep_frame_rgb(f, HEIGHT, WIDTH).transpose(2, 0, 1) for f in frames_bgr]))
