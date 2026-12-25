"""Collect the IDM-found touches in the operator's own movies and pick batches to label.

Example: python -m trueskate_ai.policy.scene.finger_touches --catalogue ... --out BATCH
Then label with: python -m trueskate_ai.policy.scene.finger_review --touches BATCH
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

from trueskate_ai.idm import finger_labels as fl

STRETCH_GAP_S = 3.
STRETCH_MAX = 8


def frame_times(path):
    """Every displayed frame's own timestamp, the clock the IDM labels use.

    Long screen recordings have gaps which training intake refuses. Labelling only
    has to show the right frame, so read the packet timestamps without that check.
    """
    import av
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        ticks = sorted(p.pts for p in movie.demux(stream) if p.pts is not None and not p.is_discard)
        times = [float(t*stream.time_base) for t in ticks]
    if len(times) < 2 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("movie has repeated or missing frame times")
    return times


def merge(detections):
    """Detections of one physical touch by different IDM versions become one touch."""
    touches = []
    for d in sorted(detections, key=lambda d: (d["down_us"], d["track"])):
        same = next((t for t in reversed(touches) if
                     d["down_us"]-t[0]["down_us"] <= fl.SAME_TOUCH_US and
                     math.dist(d["xy"], t[0]["xy"]) <= fl.SAME_TOUCH_XY and
                     # One IDM reporting two tracks at once saw two fingers.
                     not any(m["teacher"] == d["teacher"] and m["track"] != d["track"] for m in t)), None)
        if same is None:
            touches.append([d])
        else:
            same.append(d)
    return touches


def catalogue(rows, plans, sources, movies):
    """Every model-found touch replayed in these recordings, on its original movie's clock."""
    files = {}
    for root in sources:
        for path in sorted(root.rglob("*.json")):
            files.setdefault(fl.file_sha256(path), path)
    located = {m["sha256"]: m for m in movies["recordings"]}
    detections, identity, loaded = defaultdict(dict), {}, {}
    for row, path in rows:
        for _, g, s, origin in fl.trace(json.loads(Path(path).read_text()), plans[row["id"]]):
            if origin != "model":
                continue
            digest = s["gesture_sha256"]
            if digest not in loaded:
                loaded[digest] = json.loads(files[digest].read_text())["contacts"]
            c = loaded[digest][g["source_gesture_index"]]
            if (c["down_us"], c["track"]) != (g["source_down_us"], g["source_track"]):
                raise ValueError(f"source touch moved: {row['id']}/{g['gesture_id']}")
            video = s["video_sha256"]
            if identity.setdefault(video, s["split"]) != s["split"]:
                raise ValueError("one movie in two splits")
            detections[video][(digest, g["source_gesture_index"])] = dict(
                down_us=c["down_us"], up_us=c["up_us"], track=c["track"], xy=c["samples"][0][1:],
                samples=c["samples"], lift_xy=c["lift_xy"], teacher=s["teacher"]["checkpoint"][:12],
                epoch=s["teacher"]["epoch"])
    result = []
    for video, found in sorted(detections.items()):
        movie = located[video]
        touches = [dict(id=f"{video[:16]}@{group[0]['down_us']}/{group[0]['track']}", members=group)
                   for group in merge(found.values())]
        result.append(dict(id=movie["id"], video=movie["video"], video_sha256=video,
                           split=identity[video], touches=touches))
    return dict(schema="idm-finger-touches-v1", movies=result)


def stretches(movie, skip=()):
    """Consecutive touches, so each is judged with what came before it."""
    groups = []
    for touch in movie["touches"]:
        if touch["id"] in skip:
            continue
        down = touch["members"][0]["down_us"]/1e6
        if groups and len(groups[-1]) < STRETCH_MAX and down-groups[-1][-1]["members"][0]["up_us"]/1e6 <= STRETCH_GAP_S:
            groups[-1].append(touch)
        else:
            groups.append([touch])
    return groups


def value(group):
    """Prefer touches where IDM versions disagree, then likely index touches, which are scarce."""
    def one(touch):
        tracks = {m["track"] for m in touch["members"]}
        return 3*(len(tracks) > 1)+(0 in tracks)
    return sum(map(one, group))/len(group)+.1*min(len(group), 4)


def choose(found, wanted, *, seed=0, skip=()):
    """One stretch per movie per pass until each split has enough touches.

    Validation stretches are drawn blindly: they test the finger choice, so the
    IDM's own guesses must not decide which touches are tested.
    """
    rng = random.Random(seed)
    picked = defaultdict(set)
    for split, count in wanted.items():
        queues = []
        for movie in found["movies"]:
            if movie["split"] == split:
                groups = stretches(movie, skip)
                rng.shuffle(groups)
                if split == "train":
                    groups.sort(key=value, reverse=True)
                queues.append((movie["id"], groups))
        rng.shuffle(queues)
        total = 0
        while total < count and any(groups for _, groups in queues):
            if split == "train":
                queues.sort(key=lambda q: value(q[1][0]) if q[1] else -1, reverse=True)
            for name, groups in queues:
                if groups and total < count:
                    group = groups.pop(0)
                    picked[name].update(t["id"] for t in group)
                    total += len(group)
    movies = [dict(m, touches=[t for t in m["touches"] if t["id"] in picked[m["id"]]])
              for m in found["movies"] if picked.get(m["id"])]
    rng.shuffle(movies)
    return dict(found, movies=movies)


def write_batch(batch, out):
    """Freeze a batch: one small gesture file per movie, then batch.json binding them."""
    out = Path(out)
    (out/"touches").mkdir(parents=True)
    movies = []
    for movie in batch["movies"]:
        path = out/"touches"/f"{movie['id']}.json"
        path.write_text(json.dumps(movie["touches"]))
        movies.append(dict(movie, gesture_sha256=fl.file_sha256(path)))
    (out/"batch.json").write_text(json.dumps(dict(batch, movies=movies)))


def load_batch(folder):
    """Review sources for the finger page. Validation touches carry no hint of the IDM's guess."""
    folder, sources = Path(folder), []
    for movie in json.loads((folder/"batch.json").read_text())["movies"]:
        label = folder/"touches"/f"{movie['id']}.json"
        video = Path(movie["video"])
        if fl.file_sha256(label) != movie["gesture_sha256"] or not video.is_file():
            raise ValueError(f"batch changed or movie missing: {movie['id']}")
        gestures = []
        for touch in movie["touches"]:
            first = max(touch["members"], key=lambda m: m["epoch"] if m["track"] < 2 else -1)
            down, up = first["down_us"]/1e6, first["up_us"]/1e6
            points = [s[1:] for s in first["samples"]]+[first["lift_xy"]]
            times = [(s[0]-first["down_us"])/1e3 for s in first["samples"]]+[(first["up_us"]-first["down_us"])/1e3]
            row = dict(onset_s=down, release_s=up, times_ms=times, points=points)
            if movie["split"] == "train":
                row["guesses"] = sorted({fl.FINGERS[m["track"]] for m in touch["members"]})
            gestures.append(row)
        sources.append(dict(id=movie["id"], video=video, label=label, gestures=gestures,
                            video_sha256=movie["video_sha256"], gesture_sha256=movie["gesture_sha256"],
                            source_class="original_touch", split=movie["split"], source_groups=[],
                            source_filename=video.name))
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new batch folder")
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--validation", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--previous", type=Path, nargs="*", default=(), help="earlier batch folders to skip")
    args = parser.parse_args()
    skip = {t["id"] for p in args.previous for m in json.loads((p/"batch.json").read_text())["movies"] for t in m["touches"]}
    batch = choose(json.loads(args.catalogue.read_text()), dict(validation=args.validation, train=args.train),
                   seed=args.seed, skip=skip)
    write_batch(batch, args.out)
    for split in ("train", "validation"):
        rows = [m for m in batch["movies"] if m["split"] == split]
        print(split, sum(len(m["touches"]) for m in rows), "touches in", len(rows), "movies")


if __name__ == "__main__":
    main()
