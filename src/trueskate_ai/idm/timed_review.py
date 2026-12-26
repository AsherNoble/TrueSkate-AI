"""Open admitted Pico episodes in the native-frame spot-check reviewer."""
import struct
import threading
import argparse
import json
from pathlib import Path

import numpy as np

from .curved.contract import digest, save_json
from .timed_contacts import sample_states
from .timed_contacts import validate_labels
from .timed_dataset import BUNDLE_SCHEMA, file_hash, load_bundle, oracle_episode, validate_episode_spans
from .timed_recut import RECUT_SCHEMA, clip_clear
from trueskate_ai.collection.skateboards import condition, catalogue
from .trick import review
from trueskate_ai.policy.scene.review_frame_batches import BATCH_SIZE, NativeFrameBatches


def gesture_origins(folder, source):
    plan = folder/"plan.json"
    if not plan.exists():
        return {}
    clock_file = folder/"clock-evidence.json"
    if file_hash(clock_file) != source["clock_evidence_sha256"]:
        raise ValueError("review plan clock evidence differs from the labels")
    clock = json.loads(clock_file.read_text())
    if clock.get("raw_clock_sha256", {}).get("plan.json") != file_hash(plan):
        raise ValueError("review gesture sources differ from the admitted plan")
    sequences = json.loads(plan.read_text())["sequences"]
    return {gesture: seq["origin"] for seq in sequences for gesture in seq["gesture_ids"]}


def episode_sample(row, labels, pts_us, start, length, origins, boards=None):
    times = pts_us[start:start + length]
    strokes = []
    for contact in labels["contacts"]:
        down, up = contact["down_us"], contact["up_us"]
        if not times[0] <= down < up <= times[-1]:
            continue
        samples = contact["samples"]
        track = contact["track"]
        role = contact.get("role")
        if role not in ("index", "middle", "spin"):
            role = "spin" if track == 2 else f"Board finger {track + 1}"
        strokes.append(dict(family=role, track=track, origin=origins.get(contact.get("gesture_id")),
                            onset_s=down / 1e6, release_s=up / 1e6,
                            times_ms=[(p[0]-down)/1000 for p in samples] + [(up-down)/1000],
                            command_points=[p[1:] for p in samples] + [contact["lift_xy"]]))
    strokes.sort(key=lambda s: s["onset_s"])
    board_overlap = any(a["track"] == 0 and b["track"] == 1
                        and max(a["onset_s"],b["onset_s"]) < min(a["release_s"],b["release_s"])
                        for a in strokes for b in strokes)
    metadata = condition(row)
    if metadata.get("skateboard") is not None:
        board = (boards if boards is not None else catalogue())[metadata["skateboard"]]
        metadata["skateboard_description"] = f"Slot {board['skateboard']:02d} · {board['shape']} · {board['deck']}"
    return dict(recording=row["id"], run=start, park=row["park"], **metadata, clock_rate=1.,
                board_overlap=board_overlap, spin=any(s["track"] == 2 for s in strokes),
                run_kind="Timed Pico", frame_times_s=(times/1e6).tolist(), strokes=strokes,
                frame_states=sample_states(labels,times).tolist())


def _admission(folder):
    admission = json.loads((Path(folder)/"admission.json").read_text())
    if admission.get("schema") != "pico-timed-capture-admission-v1" or admission.get("status") != "admitted":
        raise ValueError(f"{Path(folder).name} has no admitted timed episodes")
    return admission


def load_overrides(path):
    """Re-cut episode lists (timed_recut.recut_list output) keyed by recording id."""
    if path is None:
        return None
    data = json.loads(Path(path).read_text())
    if data.get("schema") != RECUT_SCHEMA:
        raise ValueError("unexpected re-cut episode list schema")
    rows = {r["id"]: r for r in data["recordings"]}
    if len(rows) != len(data["recordings"]):
        raise ValueError("duplicate recordings in the re-cut list")
    return dict(rows=rows, fade_us=data["fade_us"], end_margin_us=data["end_margin_us"])


def _episodes(folder, admission, overrides):
    if overrides is None:
        return admission["episodes"]
    row = overrides["rows"].get(admission["id"])
    if row is None:
        raise ValueError(f"{admission['id']} is missing from the re-cut list")
    if (row["old_episodes"] != admission["episodes"] or row["labels_sha256"] != admission["labels_sha256"]
            or row["video_sha256"] != admission["video_sha256"] or row["bundle_digest"] != admission["bundle_digest"]):
        raise ValueError(f"{admission['id']} re-cut list differs from its admission")
    return row["episodes"]


def random_pick(captures, count, seed, overrides=None):
    """A seeded uniform pick of `count` admitted episodes across every capture: {(folder name, start, length)}."""
    episodes = []
    for folder in captures:
        admission = _admission(folder)
        episodes += [(Path(folder).name, start, length) for start, length in _episodes(folder, admission, overrides)]
    if count > len(episodes):
        raise ValueError(f"requested {count} clips, found {len(episodes)} admitted clips")
    picked = np.random.default_rng(seed).choice(len(episodes), count, replace=False)
    return {episodes[i] for i in picked}, len(episodes)


def _review_record(folder, admission):
    """The admitted row, native times and labels. The 128×288 training frames are optional:
    a review copy without frames.npy is bound to the admission by its labels and movie hashes."""
    manifest = folder/"admitted-bundle"/"bundle.json"
    data = json.loads(manifest.read_text())
    rows = data.get("recordings") or []
    if len(rows) == 1 and (manifest.parent/rows[0]["frames"]).exists():
        identity, records = load_bundle(manifest)
        if len(records) != 1 or admission.get("bundle_digest") != identity:
            raise ValueError("recorded admission differs from its bundle")
        row, _, times, labels = records[0]
        return row, times, labels
    if data.get("schema") != BUNDLE_SCHEMA or len(rows) != 1:
        raise ValueError("expected one admitted timed recording")
    row = rows[0]
    labels_path = manifest.parent/row["labels"]
    if file_hash(labels_path) != admission.get("labels_sha256"):
        raise ValueError("review labels differ from the admitted labels")
    labels = validate_labels(json.loads(labels_path.read_text()))
    times = np.rint(np.load(manifest.parent/row["pts"], allow_pickle=False)*1e6).astype(np.int64)
    return row, times, labels


def prepare(captures, out, count, *, seed=None, overrides=None):
    """Bind the review to the exact intervals, original movie and admitted targets.

    Without a seed the first `count` episodes in collection order are reviewed; with one,
    a uniform random pick of `count` episodes across all the captures."""
    if not 1 <= count <= 99:
        raise ValueError("review 1–99 episodes")
    picked, population = random_pick(captures, count, seed, overrides) if seed is not None else (None, None)
    samples, clips, sources = [], [], {}
    seen = set()
    for folder in map(Path, captures):
        admission = _admission(folder)
        if picked is not None and not any(name == folder.name for name, _, _ in picked):
            continue
        row, times, labels = _review_record(folder, admission)
        movie = folder/"native.mp4"
        movie_id = file_hash(movie)
        if (movie_id != labels["source"]["video_sha256"] or movie_id != admission["video_sha256"]
                or row["id"] != admission["id"] or row["episodes"] != admission["episodes"]
                or movie_id in seen):
            raise ValueError("review requires distinct recordings matching their admitted movies")
        seen.add(movie_id)
        origins = gesture_origins(folder, labels["source"])
        boards = catalogue(folder/"admitted-bundle"/"skateboards.json") if "skateboard" in row else None
        episodes = _episodes(folder, admission, overrides)
        if overrides is not None:  # re-check the re-cut spans against these labels and native times
            validate_episode_spans(dict(episodes=episodes, **({"episode_selection": overrides["rows"][row["id"]]["episode_selection"]}
                                                             if overrides["rows"][row["id"]]["episode_selection"] else {})),
                                   len(times))
            for start, length in episodes:
                if not (clip_clear(times, labels, start, length, overrides["fade_us"], overrides["end_margin_us"])
                        and oracle_episode(times, labels, start, length)):
                    raise ValueError(f"{row['id']} re-cut episode {[start, length]} fails the clip rules")
        for start, length in episodes:
            if picked is not None and (folder.name, start, length) not in picked:
                continue
            number = len(samples) + 1
            code = f"{number:02d}"
            sample = episode_sample(row, labels, times, start, length, origins, boards)
            samples.append(dict(sample, id=number, code=code))
            sources[number] = dict(video=movie, times=sample["frame_times_s"], first_pts=times[0]/1e6)
            clips.append(dict(code=code, recording=row["id"], run=start, frames=length,
                              clip_sha256=movie_id, bundle_digest=admission["bundle_digest"]))
            if number == count:
                break
        if len(samples) == count:
            break

    if len(samples) != count:
        raise ValueError(f"requested {count} clips, found {len(samples)} admitted clips")
    selection = dict(experiment="timed-pico-episode-review", clips=clips)
    if overrides is not None:
        selection.update(recut=dict(fade_us=overrides["fade_us"], end_margin_us=overrides["end_margin_us"]))
    if picked is not None:
        selection.update(seed=seed, population=population)
    selection["sha256"] = digest(selection)
    out = Path(out)
    (out/"review").mkdir(parents=True, exist_ok=True)
    path = out/"review"/"selection.json"
    if path.exists():
        if review.load_selection(out) != selection:
            raise ValueError("review folder already belongs to a different set of clips")
    else:
        save_json(path, selection)
    manifest = dict(experiment=selection["experiment"], sha256=selection["sha256"],
                    title="Pico gameplay review", batch_size=BATCH_SIZE,
                    ring_pt=review.RING_PT, samples=samples)
    return manifest, PrewarmedBatches(sources)


PREWARM_CHUNK = BATCH_SIZE * 5


class PrewarmedBatches(NativeFrameBatches):
    """Decode every picked clip ahead of the reviewer in a background thread.

    One ffmpeg call per 120 native frames instead of one per 24-frame request; the
    decoded batches are held in memory (~30 KB per 480-wide frame) so playback only
    streams cached JPEGs. Requests that arrive first still decode on demand."""

    def __init__(self, sources):
        super().__init__(sources, max_bytes=1536 * 1024 * 1024)
        threading.Thread(target=self._prewarm, daemon=True).start()

    def _store(self, key, payload):
        with self.lock:
            if key not in self.cache:
                self.cache[key] = payload
                self.cache_bytes += len(payload)

    def _prewarm(self):
        for source in sorted(self.sources):
            row = self.sources[source]
            times = row["times"]
            for chunk in range(0, len(times), PREWARM_CHUNK):
                if all(self._cached((source, i)) is not None
                       for i in range(chunk, min(chunk + PREWARM_CHUNK, len(times)), BATCH_SIZE)):
                    continue
                expected = times[chunk:chunk + PREWARM_CHUNK]
                try:
                    with self.decoders:
                        payload = self._read(row, expected)
                except ValueError:
                    continue
                pos, frames = 0, []
                while pos < len(payload):
                    length = struct.unpack(">I", payload[pos:pos + 4])[0]
                    frames.append(payload[pos:pos + 4 + length])
                    pos += 4 + length
                for i in range(0, len(frames), BATCH_SIZE):
                    self._store((source, chunk + i), b"".join(frames[i:i + BATCH_SIZE]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path, help="admitted physical capture folders, in collection order")
    parser.add_argument("--out", required=True, type=Path, help="local review output folder")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, help="pick --count episodes uniformly at random across all captures")
    parser.add_argument("--episodes", type=Path, help="re-cut episode list (recut_timed_episodes.py --list) to review instead")
    parser.add_argument("--port", default=8785, type=int)
    parser.add_argument("--open", action="store_true", help="open Google Chrome")
    args = parser.parse_args()
    prepared = prepare(args.captures, args.out, args.count, seed=args.seed,
                       overrides=load_overrides(args.episodes))
    saved = review.serve(args.out, prepared=prepared, port=args.port, open_browser=args.open)
    if saved:
        print(saved, flush=True)


if __name__ == "__main__":
    main()
