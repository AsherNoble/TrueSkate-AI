"""Open admitted Pico episodes in the native-frame spot-check reviewer."""
import argparse
import json
from pathlib import Path

from .curved.contract import digest, save_json
from .timed_contacts import sample_states
from .timed_dataset import file_hash, load_bundle
from trueskate_ai.collection.skateboards import condition, catalogue
from .trick import review
from trueskate_ai.model2.scene.review_frame_batches import BATCH_SIZE, NativeFrameBatches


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


def prepare(captures, out, count):
    """Bind the review to the exact intervals, original movie and admitted targets."""
    if not 1 <= count <= 99:
        raise ValueError("review 1–99 episodes")
    samples, clips, sources = [], [], {}
    seen = set()
    for folder in map(Path, captures):
        admission = json.loads((folder/"admission.json").read_text())
        if admission.get("schema") != "pico-timed-capture-admission-v1" or admission.get("status") != "admitted":
            raise ValueError(f"{folder.name} has no admitted timed episodes")
        identity, records = load_bundle(folder/"admitted-bundle"/"bundle.json")
        if len(records) != 1 or admission.get("bundle_digest") != identity:
            raise ValueError("recorded admission differs from its bundle")
        row, _, times, labels = records[0]
        movie = folder/"native.mp4"
        movie_id = file_hash(movie)
        if (movie_id != labels["source"]["video_sha256"] or movie_id != admission["video_sha256"]
                or row["id"] != admission["id"] or row["episodes"] != admission["episodes"]
                or movie_id in seen):
            raise ValueError("review requires distinct recordings matching their admitted movies")
        seen.add(movie_id)
        origins = gesture_origins(folder, labels["source"])
        boards = catalogue(folder/"admitted-bundle"/"skateboards.json") if "skateboard" in row else None
        for start, length in row["episodes"]:
            number = len(samples) + 1
            code = f"{number:02d}"
            sample = episode_sample(row, labels, times, start, length, origins, boards)
            samples.append(dict(sample, id=number, code=code))
            sources[number] = dict(video=movie, times=sample["frame_times_s"], first_pts=times[0]/1e6)
            clips.append(dict(code=code, recording=row["id"], run=start, frames=length,
                              clip_sha256=movie_id, bundle_digest=identity))
            if number == count:
                break
        if len(samples) == count:
            break

    if len(samples) != count:
        raise ValueError(f"requested {count} clips, found {len(samples)} admitted clips")
    selection = dict(experiment="timed-pico-episode-review", clips=clips)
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
    return manifest, NativeFrameBatches(sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path, help="admitted physical capture folders, in collection order")
    parser.add_argument("--out", required=True, type=Path, help="local review output folder")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--port", default=8785, type=int)
    parser.add_argument("--open", action="store_true", help="open Google Chrome")
    args = parser.parse_args()
    prepared = prepare(args.captures, args.out, args.count)
    saved = review.serve(args.out, prepared=prepared, port=args.port, open_browser=args.open)
    if saved:
        print(saved, flush=True)


if __name__ == "__main__":
    main()
