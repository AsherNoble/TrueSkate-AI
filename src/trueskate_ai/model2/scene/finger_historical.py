"""Historical human films with original, independently documented timed paths."""
import json
import math
from pathlib import Path

from trueskate_ai.model1.curved.capture import file_sha256
from .labelling import _ffprobe_video_times


SOURCE = "workshop-360-flip-20261003"
VIDEO_SHA = "2f5025d95cc2f5fcae2c8fb38de72d930ddccfc4612db232ffe1739bef7aa10b"
LABEL = (Path(__file__).resolve().parents[4] /
         "research/evidence/HID-POINTER-20261004/demo-replay-v3/strokes-v3.json")
LABEL_SHA = "8d0ee92c8ce9235def4d56e49d14f8ad4281097c9b5e9f6a69d8f554aa7ed739"
NAMES = ("push 1", "push 2", "push 3", "push 4", "push 5", "flick A", "flick B", "catch")


def historical_gestures(strokes, pts):
    if (set(strokes) != set(NAMES) or not pts or pts[0] != 0 or not all(map(math.isfinite, pts))
            or any(a >= b for a, b in zip(pts, pts[1:]))):
        raise ValueError("incompatible historical 360 flip paths or native frame times")
    gestures = []
    for name in NAMES:
        events = strokes[name]
        if len(events) < 2 or events[0]["kind"] != "press":
            raise ValueError(f"{name}: no original press")
        onset = events[0]["t"]
        points, times = [], []
        for j, event in enumerate(events):
            frame, t = event["frame"], event["t"]
            point = [event["x"], event["y"]]
            if (type(frame) != int or not 0 <= frame < len(pts) or not math.isfinite(t)
                    or not all(0 <= x <= 1 for x in point)):
                raise ValueError(f"{name}: invalid video-relative sample")
            if j == 0:
                # v3 permits a press interpolated between adjacent native frame timestamps.
                if not pts[max(0, frame - 1)] <= t <= pts[frame]:
                    raise ValueError(f"{name}: interpolated press outside the original frame interval")
            elif event["kind"] not in ("frame", "extended") or abs(pts[frame] - t) > .000002:
                raise ValueError(f"{name}: sample time differs from the original video")
            if times and t == times[-1] and point == points[-1]:
                continue  # The un-interpolated press and its first frame can be identical.
            if times and t <= times[-1]:
                raise ValueError(f"{name}: conflicting or unordered samples")
            times.append(t)
            points.append(point)
        if len(times) < 2:
            raise ValueError(f"{name}: missing motion interval")
        gestures.append(dict(name=name, onset_s=onset, release_s=times[-1],
                             times_ms=[round((t - onset) * 1000, 6) for t in times], points=points))
    return gestures


def historical_sources(evidence):
    directory = Path(evidence) / "from-tmp-20261014"
    candidates = [directory / "RPReplay_Final1791028862.MP4", directory / "demo-replay-viewer-paths/original.mp4"]
    video = next((path for path in candidates if path.is_file()), None)
    if video is None:
        return []
    if file_sha256(video) != VIDEO_SHA or file_sha256(LABEL) != LABEL_SHA:
        raise ValueError("historical 360 flip video or v3 extraction differs from the archived source")
    # This archival screen recording has an 87 ms gap. Use its true frame timestamps
    # for review. Training intake keeps its separate ~60 Hz continuity requirement.
    pts = [float(f["best_effort_timestamp_time"]) for f in json.loads(_ffprobe_video_times(video))["frames"]]
    gestures = historical_gestures(json.loads(LABEL.read_text()), pts)
    return [dict(id=SOURCE, video=video, label=LABEL, video_sha256=VIDEO_SHA, gesture_sha256=LABEL_SHA,
                 gestures=gestures, native_review_times=pts, routine="360 Flip", outcome="360 Flip on source HUD",
                 park="The Workshop", source_filename=video.name, source_class="historical_trick",
                 source_split="unassigned", split="review-only", seed_eligible=False,
                 source_collection="CURVE-AUDIT-20261003 / HID-POINTER-20261004",
                 label_origin="v3 trail-edge extraction; operator checked the earlier centroid overlay",
                 contact_timing="press estimated from visible trail; release estimated at final v3 path sample",
                 source_groups=[dict(id=SOURCE, indices=list(range(len(gestures))), verdict="360 Flip",
                                     reviewer="operator demo; game HUD")])]
