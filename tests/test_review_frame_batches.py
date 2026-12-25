import json
import shutil
import struct
import subprocess

import cv2
import numpy as np
import pytest

from trueskate_ai.policy.scene.review_frame_batches import NativeFrameBatches
from trueskate_ai.policy.scene.review import NativeFrames


@pytest.fixture(scope="module")
def movies(tmp_path_factory):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required for native frame review")
    directory = tmp_path_factory.mktemp("batch-native")
    source = directory / "original.mp4"
    rotated = directory / "rotated.mp4"
    # Each frame has a different center intensity, plus a bright band on its left.
    images = np.broadcast_to(15 + 3*np.arange(64, dtype=np.uint8)[:, None, None],
                             (64, 512, 96)).copy()
    images[:, :, :16] = 245
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", "96x512", "-r", "60", "-i", "pipe:0",
                    "-vf", r"select=not(eq(n\,20))", "-fps_mode", "vfr",
                    "-output_ts_offset", "1.25", "-c:v", "libx264", "-crf", "1",
                    "-threads", "1", str(source)], input=images.tobytes(), check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-copyts", "-display_rotation:v:0", "90",
                    "-i", str(source), "-c", "copy", str(rotated)], check=True)
    rows = {}
    for movie in (source, rotated):
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                         "-show_entries", "frame=best_effort_timestamp_time",
                                         "-of", "json", str(movie)])
        times = [float(f["best_effort_timestamp_time"]) for f in json.loads(probe)["frames"]]
        assert len(times) == 63 and times[0] > 1 and times[20] - times[19] > .03
        rows[movie.stem] = {"video": movie, "times": times}
    return rows


def unpack(data):
    frames = []
    offset = 0
    while offset < len(data):
        size, = struct.unpack_from(">I", data, offset)
        offset += 4
        image = cv2.imdecode(np.frombuffer(data[offset:offset+size], dtype=np.uint8),
                             cv2.IMREAD_GRAYSCALE)
        assert image is not None
        frames.append(image)
        offset += size
    assert offset == len(data)
    return frames


@pytest.mark.parametrize("source,shape", [("original", (512, 96)), ("rotated", (90, 480))])
def test_native_source_order_rotation_size_and_tail(movies, source, shape):
    reader = NativeFrameBatches(movies, max_bytes=100_000)
    for start in (0, 24, 60):
        payload = reader.batch(source, start)
        assert reader.batch(source, start) == payload
        frames = unpack(payload)
        assert len(frames) == min(24, 63-start)
        for index, img in enumerate(frames, start):
            assert img.shape == shape
            height, width = shape
            original_index = index + (index >= 20)
            assert abs(int(img[height//2, width//2]) - (15 + 3*original_index)) <= 3
            edge = img[height//2, 4] if source == "original" else img[-4, width//2]
            assert edge >= 240
    assert reader.cache_bytes <= reader.max_bytes
    with pytest.raises(ValueError, match="unknown native frame"):
        reader.batch(source, 63)


def test_reject_mismatched_native_timestamps(movies):
    original = movies["original"]
    shifted = list(original["times"])
    shifted[3] += .001
    reader = NativeFrameBatches({"bad": dict(original, times=shifted)})
    with pytest.raises(ValueError, match="timestamps"):
        reader.batch("bad", 0)


def test_squashed_pixels_are_shown_at_the_recorded_shape(movies, tmp_path):
    squashed = tmp_path / "squashed.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-copyts", "-i", str(movies["original"]["video"]),
                    "-c", "copy", "-bsf:v", "h264_metadata=sample_aspect_ratio=1/2", str(squashed)], check=True)
    reader = NativeFrameBatches({"s": dict(movies["original"], video=squashed)})
    assert unpack(reader.batch("s", 0))[0].shape == (1024, 96)
    for paused in (reader, NativeFrames(reader.sources)):
        image = cv2.imdecode(np.frombuffer(paused.frame("s", 0), np.uint8), cv2.IMREAD_GRAYSCALE)
        assert image.shape == (1024, 96)
