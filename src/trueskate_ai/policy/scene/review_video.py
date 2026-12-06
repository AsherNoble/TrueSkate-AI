"""Browser-compatible playback copies for scene review recordings.

The originals remain authoritative for labels and native-frame stepping. This
cache only supplies an H.264 preview for continuous browser playback.
"""
from pathlib import Path
from urllib.parse import quote
import json
import math
import os
import subprocess
import tempfile

from .labelling import video_times


CACHE_SCHEMA = "scene_review_video_cache_v1"
CACHE_CONFIG_ID = "h264-full-size-native-pts-v1"
CACHE_CONFIG = {
    "codec": "libx264",
    "preset": "ultrafast",
    "crf": 18,
    "pixel_format": "yuv420p",
    "threads": 4,
    "frame_mode": "passthrough",
    "encoder_time_base": "1:60000",
    "track_timescale": 60000,
    "timestamps": "copyts; avoid_negative_ts=disabled",
    "audio_subtitle_data": "drop",
    "resolution": "source",
    "container": "mp4; faststart",
}
TIMESTAMP_TOLERANCE_S = 1 / 60000 + 1e-6


def _identity(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "inode": getattr(stat, "st_ino", None),
    }


def _same_identity(path, expected):
    try:
        return _identity(path) == expected
    except (OSError, RuntimeError):
        return False


def _atomic_json(path, payload):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_reusable_index(path):
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if (not isinstance(saved, dict)
            or saved.get("schema") != CACHE_SCHEMA
            or saved.get("config_id") != CACHE_CONFIG_ID
            or saved.get("config") != CACHE_CONFIG
            or not isinstance(saved.get("entries"), dict)):
        return {}
    return saved["entries"]


def _preview_name(source_id):
    # IDs normally contain only letters, digits, dots and dashes. Quote all
    # other bytes so a malformed ID cannot escape the output directory.
    return f"{quote(source_id, safe='')}.mp4"


def _recordings(raw_path):
    try:
        raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read raw scene labels: {raw_path}") from exc
    rows = raw.get("recordings") if isinstance(raw, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("raw scene labels must contain at least one recording")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each raw recording must be an object")
        source_id = row.get("id")
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("raw recording IDs must be nonempty strings")
        if source_id in by_id:
            raise ValueError(f"duplicate raw recording ID: {source_id}")
        video = row.get("video")
        if not isinstance(video, str) or not video:
            raise ValueError(f"raw recording {source_id} has no video path")
        source = Path(video).resolve()
        if not source.is_file():
            raise ValueError(f"raw recording video is missing: {source}")
        by_id[source_id] = source
    return by_id


def _entry_is_reusable(entry, source_identity, target, frame_count):
    if not isinstance(entry, dict):
        return False
    video = entry.get("video")
    video_identity = entry.get("video_identity")
    error = entry.get("max_timestamp_error_s")
    if (entry.get("source_identity") != source_identity
            or video != str(target.resolve())
            or entry.get("frame_count") != frame_count
            or not isinstance(error, (int, float))
            or not math.isfinite(error)
            or error < 0
            or error > TIMESTAMP_TOLERANCE_S
            or not isinstance(video_identity, dict)
            or video_identity.get("path") != video
            or not _same_identity(target, video_identity)):
        return False
    return True


def _encode_preview(source, target, source_identity, source_times):
    """Encode one full-resolution preview and return its validated cache row."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.stem}.", suffix=".mp4", delete=False,
        ) as stream:
            temporary = Path(stream.name)

        command = [
            "ffmpeg", "-v", "error", "-y", "-copyts", "-i", str(source),
            "-map", "0:v:0", "-an", "-sn", "-dn",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-threads", "4", "-fps_mode", "passthrough",
            "-enc_time_base", "1:60000", "-video_track_timescale", "60000",
            "-avoid_negative_ts", "disabled", "-movflags", "+faststart", str(temporary),
        ]
        subprocess.run(command, check=True, capture_output=True)

        if not _same_identity(source, source_identity):
            raise ValueError(f"source video changed during preview encode: {source}")
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise ValueError(f"FFmpeg produced an empty preview for {source}")

        preview_times = video_times(temporary)
        if not _same_identity(source, source_identity):
            raise ValueError(f"source video changed during preview timing check: {source}")
        if len(preview_times) != len(source_times):
            raise ValueError(
                f"preview frame count differs from source for {source}: "
                f"{len(preview_times)} != {len(source_times)}"
            )
        max_error = float(max(abs(float(a) - float(b))
                              for a, b in zip(source_times, preview_times)))
        if not math.isfinite(max_error) or max_error > TIMESTAMP_TOLERANCE_S:
            raise ValueError(
                f"preview PTS differs from source for {source}: "
                f"{max_error:.9f}s > {TIMESTAMP_TOLERANCE_S:.9f}s"
            )

        os.replace(temporary, target)
        temporary = None
        video_identity = _identity(target)
        if not _same_identity(source, source_identity):
            raise ValueError(f"source video changed before cache entry write: {source}")
        return {
            "source_identity": source_identity,
            "video": str(target.resolve()),
            "video_identity": video_identity,
            "frame_count": len(source_times),
            "max_timestamp_error_s": max_error,
        }
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare_playback_cache(raw_path, out=None):
    """Build or resume H.264 previews for all recordings in a raw label file.

    The adjacent ``review-video-cache.json`` is written progressively with
    ``complete: false`` and atomically marked complete only after every source
    has a validated preview. Source files and label JSON are read-only inputs.
    """
    raw_path = Path(raw_path).resolve()
    recordings = _recordings(raw_path)
    output_dir = Path(out).resolve() if out is not None else raw_path.parent / "review-videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = {source_id: output_dir / _preview_name(source_id) for source_id in recordings}
    original_paths = set(recordings.values())
    if any(target.resolve() in original_paths for target in targets.values()):
        raise ValueError("preview output would overwrite a source video")
    index_path = raw_path.parent / "review-video-cache.json"
    reusable = _read_reusable_index(index_path)
    entries = {}

    def snapshot(complete=False):
        return {
            "schema": CACHE_SCHEMA,
            "config_id": CACHE_CONFIG_ID,
            "config": CACHE_CONFIG,
            "complete": complete,
            "entries": entries,
        }

    # Invalidate any previously complete index before replacing or checking a
    # preview. A crash cannot leave a stale complete index in service.
    _atomic_json(index_path, snapshot())

    for number, (source_id, source) in enumerate(recordings.items(), start=1):
        source_identity = _identity(source)
        source_times = video_times(source)
        if not _same_identity(source, source_identity):
            raise ValueError(f"source video changed during timestamp lookup: {source}")
        target = targets[source_id]

        previous = reusable.get(source_id)
        if _entry_is_reusable(previous, source_identity, target, len(source_times)):
            entry = previous
            action = "cached"
        else:
            entry = _encode_preview(source, target, source_identity, source_times)
            action = "encoded"
        entries[source_id] = entry
        _atomic_json(index_path, snapshot())
        print(f"[{number}/{len(recordings)}] {source_id}: {action}", flush=True)

    _atomic_json(index_path, snapshot(complete=True))
    return index_path


def _source_map(sources):
    if not hasattr(sources, "items"):
        raise ValueError("playback sources must be a mapping of IDs to recording rows")
    result = {}
    for source_id, row in sources.items():
        if not isinstance(source_id, str) or not source_id or not isinstance(row, dict):
            raise ValueError("playback sources must map nonempty IDs to recording rows")
        video = row.get("video")
        if not isinstance(video, (str, os.PathLike)) or not str(video):
            raise ValueError(f"playback source {source_id} has no video path")
        result[source_id] = (row, Path(video).resolve())
    return result


def playback_paths(raw_path, sources):
    """Return ID-to-video paths, using a valid preview cache when available.

    Missing cache indexes preserve legacy playback from originals. An existing
    incomplete, incompatible, or stale index is rejected so playback cannot
    silently use preview timestamps that no longer match the source.
    """
    raw_path = Path(raw_path).resolve()
    source_map = _source_map(sources)
    originals = {source_id: source for source_id, (_, source) in source_map.items()}
    index_path = raw_path.parent / "review-video-cache.json"
    if not index_path.exists():
        return originals
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("review video cache index is unreadable") from exc
    if (not isinstance(index, dict)
            or index.get("schema") != CACHE_SCHEMA
            or index.get("config_id") != CACHE_CONFIG_ID
            or index.get("config") != CACHE_CONFIG
            or index.get("complete") is not True
            or not isinstance(index.get("entries"), dict)):
        raise ValueError("review video cache index is incomplete or incompatible")
    entries = index["entries"]
    if set(entries) != set(source_map):
        raise ValueError("review video cache does not cover the current source recordings")

    previews = {}
    for source_id, (row, source) in source_map.items():
        entry = entries[source_id]
        if not isinstance(entry, dict):
            raise ValueError(f"invalid review video cache entry for {source_id}")
        try:
            source_identity = _identity(source)
        except OSError as exc:
            raise ValueError(f"source video is missing for {source_id}") from exc
        if source_identity != entry.get("source_identity"):
            raise ValueError(f"review video cache source is stale for {source_id}")
        video_value = entry.get("video")
        if not isinstance(video_value, str) or not Path(video_value).is_absolute():
            raise ValueError(f"review video cache path is invalid for {source_id}")
        preview = Path(video_value).resolve()
        if (entry.get("video_identity", {}).get("path") != str(preview)
                or not _same_identity(preview, entry.get("video_identity", {}))):
            raise ValueError(f"review video cache preview is stale for {source_id}")
        frame_count = entry.get("frame_count")
        error = entry.get("max_timestamp_error_s")
        if (not isinstance(frame_count, int) or isinstance(frame_count, bool) or frame_count < 2
                or not isinstance(error, (int, float)) or not math.isfinite(error)
                or error < 0
                or error > TIMESTAMP_TOLERANCE_S):
            raise ValueError(f"review video cache timing metadata is invalid for {source_id}")
        times = row.get("times")
        if times is not None and len(times) != frame_count:
            raise ValueError(f"review video cache frame count is stale for {source_id}")
        if not _same_identity(source, source_identity):
            raise ValueError(f"source video changed while checking cache for {source_id}")
        previews[source_id] = preview
    return previews
