"""Recording-isolated, reviewed raw/assisted scene datasets with causal observations."""
from collections import Counter, defaultdict
from pathlib import Path
import filecmp
import hashlib
import json
import random
from trueskate_ai.excluded_footage import why_excluded
from trueskate_ai.research.audit_video import _decode_source_frames
import numpy as np
import torch
from torch.utils.data import Dataset
from .labelling import video_times
from .observation import prepare, sample_indices
from .policy import Config, encode
from .sequence import Sequence, compile_sequence

DATASET_SCHEMA = "scene_dataset_v1"
RECORDINGS_SCHEMA = "scene_recordings_v1"
REVIEW_SCHEMA = "scene_review_v1"
PROVENANCES = ("raw", "assisted", "downstream_control")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def contaminated(path):
    path = Path(path)
    markers = (".menu", ".trace_mismatch", ".contaminated")
    return any(path.with_suffix(marker).exists() or Path(str(path)+marker).exists()
               or any((parent/marker).exists() for parent in path.parents) for marker in markers)


def recordings(path, previous=None):
    manifest = read_json(path)
    if manifest.get("schema") != RECORDINGS_SCHEMA:
        raise ValueError("scene_recordings_v1 required")
    rows = manifest["recordings"]
    if previous is not None:
        old = read_json(previous)["recordings"]
        known = {str(Path(r["video"]).resolve()): r for r in old}
        new = []
        for row in rows:
            key = str(Path(row["video"]).resolve())
            if key in known:
                original = known[key]
                for field in ("id", "source_recording", "split"):
                    if row.get(field) is not None and row[field] != original[field]:
                        raise ValueError("existing clip identity/split cannot change")
            else:
                new.append(row)
        rows = [dict(r) for r in old] + new
    if not rows:
        raise ValueError("at least one complete attempt clip required")
    # User-supplied clips are the default split unit; no parent-session ID is
    # required. The intake order assigns stable IDs in recordings.json.
    used_ids = {r["id"] for r in rows if r.get("id")}
    next_id = 1
    for index, row in enumerate(rows):
        if not row.get("id"):
            while f"clip-{next_id:04d}" in used_ids:
                next_id += 1
            row["id"] = f"clip-{next_id:04d}"
            used_ids.add(row["id"])
        if not row.get("source_recording"):
            row["source_recording"] = row["id"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("unique nonempty recording ids required")
    groups = sorted({r["source_recording"] for r in rows})
    if len(groups) < 2:
        raise ValueError("at least two clip groups required for train/validation isolation")
    assignments = {}
    for row in rows:
        if row.get("split") is not None:
            if row["split"] not in ("train", "validation"):
                raise ValueError("invalid persisted split")
            group = row["source_recording"]
            if group in assignments and assignments[group] != row["split"]:
                raise ValueError("persisted source group crosses splits")
            assignments[group] = row["split"]
    if not assignments:
        random.Random(0).shuffle(groups)
        validation = set(groups[:max(1, round(len(groups)/3))])
        assignments = {g: "validation" if g in validation else "train" for g in groups}
    else:
        for group in groups:
            assignments.setdefault(group, "validation" if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 3 == 0 else "train")
    seen = []
    for row in rows:
        source = Path(row["video"])
        if not source.is_absolute() or not source.is_file() or contaminated(source):
            raise ValueError("absolute, existing, uncontaminated source video required")
        if why_excluded(source):
            raise ValueError(f"{row['id']} is excluded from every corpus: {why_excluded(source)}")
        if not row.get("device") or row.get("park") != "The Workshop" or row.get("trail_visible") is not True:
            raise ValueError("reviewed Workshop/device/trail provenance required")
        if row.get("origin") not in ("human", "executor"):
            raise ValueError("origin must be human or executor")
        for other in seen:
            if source.resolve() == Path(other["video"]).resolve() or filecmp.cmp(source, other["video"], shallow=False):
                raise ValueError("duplicate source clip; import it once")
        seen.append(row)
        row["split"] = assignments[row["source_recording"]]
    return rows


def raw_labels_authorized(review):
    policy=review.get('raw_label_authorization')
    if policy is None:return False
    if (not isinstance(policy,dict) or policy.get('allow_unreviewed_raw') is not True
            or not isinstance(policy.get('reason'),str) or not policy['reason'].strip()
            or not isinstance(policy.get('recording_ids'),list) or not policy['recording_ids']
            or any(not isinstance(i,str) or not i for i in policy['recording_ids'])):
        raise ValueError('raw-label authorization needs explicit approval and a reason')
    return True


def validate_review(raw, review):
    if raw.get("schema") != "scene_labels_v1":
        raise ValueError("scene_labels_v1 required")
    if review.get("schema") != REVIEW_SCHEMA:
        raise ValueError("scene_review_v1 required")
    original = {r["id"]: r for r in raw["episodes"]}
    if len({r["id"] for r in review["episodes"]}) != len(review["episodes"]):
        raise ValueError("duplicate episode review")
    if set(original) != {r["id"] for r in review["episodes"]}:
        raise ValueError("review must cover every proposed episode, including unsupported ones")
    authorized=raw_labels_authorized(review)
    for row in review["episodes"]:
        if row.get("verdict") not in ("usable", "incorrect", "incomplete", "unsupported"):
            raise ValueError("every episode needs a label verdict")
        admitted_raw=(authorized and row.get('review_admission')=='operator_authorized_raw'
                      and original[row['id']].get('recording') in review['raw_label_authorization']['recording_ids']
                      and row.get('reviewer')=='unchecked' and row.get('correction') is None)
        if row.get("boundaries_checked") is not True and not admitted_raw:
            raise ValueError("review complete attempt boundaries before export")
        if row.get("correction") is not None:
            correction = row["correction"]
            if not row.get("reason", "").strip():
                raise ValueError("manual corrections need a reason")
            sequence = Sequence.from_dict(correction["sequence"])
            if not 0 <= correction["onset_s"] < correction["end_s"]:
                raise ValueError("invalid corrected episode boundaries")
            last = max(g.onset_ms+g.path.times_ms[-1] for g in sequence.gestures)/1000
            if abs(correction["end_s"]-correction["onset_s"]-last) > .002:
                raise ValueError("corrected end must match the complete timed sequence")
    # Legacy sidecars may contain demonstration outcomes; they are not part
    # of action-label review or the policy training dataset.
    return {**review, "episodes": [{k: v for k, v in row.items() if k != "outcome"}
                                   for row in review["episodes"]]}


def chosen_episode(raw_episode, review, view):
    correction = review.get("correction")
    if view == "assisted" and correction is not None:
        return {**raw_episode, **correction}, "assisted"
    # Flags call for review; they are not unconditional vetoes after a
    # reviewer has checked the complete attempt. Structural, safety and causal
    # observation checks still run during dataset construction.
    if review["verdict"] != "usable":
        return None, "raw"
    return raw_episode, "raw"


def build_dataset(raw_path, review_path, out, view="raw", *, session_data=False, timed_plans=False, gameplay_review=None):
    if timed_plans:
        from .timed_data import build_timed_dataset
        return build_timed_dataset(raw_path, review_path, out, view, gameplay_review)
    if view not in ("raw", "assisted"):
        raise ValueError("view must be raw or assisted")
    raw = read_json(raw_path)
    review = read_json(review_path)
    if review.get("schema") == "scene_review_v2":
        from .boundaries import prepare_review
        raw, review = prepare_review(raw, review)
    reviewed = validate_review(raw, review)
    reviews = {r["id"]: r for r in reviewed["episodes"]}
    sources = {r["id"]: r for r in raw["recordings"]}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows, coverage = [], []
    for episode in raw["episodes"]:
        source, review = sources[episode["recording"]], reviews[episode["id"]]
        behavior = str(review.get("behavior") or "").strip()
        record = dict(id=episode["id"], behavior=behavior,
                      split=source["split"], verdict=review["verdict"], flags=episode["flags"], included=False)
        coverage.append(record)
        chosen, provenance = chosen_episode(episode, review, view)
        if chosen is None:
            record["excluded"] = "raw labels not usable in this view"
            continue
        try:
            if contaminated(source["video"]):
                raise ValueError("source has .menu contamination marker")
            if not isinstance(chosen.get('sequence'),dict):
                raise ValueError('no representable raw sequence')
            sequence = Sequence.from_dict(chosen["sequence"])
            compile_sequence(sequence)
            times = video_times(source["video"])
            # Strictly before BOTH raw and corrected touch; changing labels cannot leak frames.
            first_touch = min(episode["onset_s"], chosen["onset_s"])
            end = np.nextafter(first_touch, -np.inf)
            indices = sample_indices(times, end)
            if times[indices[-1]] >= first_touch:
                raise ValueError("future-frame leakage")
            if chosen["end_s"] > times[-1]:
                raise ValueError("episode extends beyond source")
            decoded, _, numbers = _decode_source_frames(Path(source["video"]), times,
                start=float(times[indices[0]]), end=float(times[indices[-1]]))
            images = [decoded[numbers.index(int(index))] for index in indices]
            frames = prepare(images)
            filename = f"observation-{len(rows):05d}.npz"
            np.savez_compressed(out/filename, frames=frames, times=times[indices])
            provenance = "downstream_control" if source["origin"] == "executor" else provenance
            rows.append(dict(id=episode["id"], source_recording=source["source_recording"],
                             source_video=source["video"], split=source["split"], observation=filename,
                             observation_times=times[indices].tolist(), first_touch_s=first_touch,
                             episode_end_s=chosen["end_s"],
                             sequence=sequence.to_dict(), provenance=provenance,
                             behavior=behavior, reviewer=review.get("reviewer", "human")))
            record.update(included=True, provenance=provenance)
        except (ValueError, OSError) as exc:
            record["excluded"] = str(exc)
    if not rows:
        write_json(out/"coverage.json", coverage)
        raise ValueError("no usable episodes; see coverage.json")
    sequences = [Sequence.from_dict(r["sequence"]) for r in rows]
    capacity = dict(max_gestures=max(len(s.gestures) for s in sequences),
                    max_segments=max(len(g.path.points)-1 for s in sequences for g in s.gestures))
    manifest = dict(schema=DATASET_SCHEMA, view=view, capacity=capacity, episodes=rows, coverage=coverage,
                    raw=str(Path(raw_path).resolve()), review=str(Path(review_path).resolve()))
    if raw_labels_authorized(reviewed):
        manifest['raw_label_authorization']=reviewed['raw_label_authorization']
    if session_data:
        from .session_data import add_wait_examples
        add_wait_examples(manifest, out, raw, read_json(review_path))
    validate_dataset(manifest, out)
    write_json(out/"dataset.json", manifest)
    return manifest


def validate_dataset(manifest, root):
    if manifest.get("schema") not in (DATASET_SCHEMA, "scene_dataset_v2", "scene_dataset_v3"):
        raise ValueError("not a scene_dataset_v1 dataset")
    if manifest['schema']=='scene_dataset_v3':
        if manifest.get('plan_contract',{}).get('horizon_ms')!=500:
            raise ValueError('timed dataset must declare the 500 ms horizon')
    seen, sources, touches = set(), {}, set()
    planning_inputs=set()
    for row in manifest["episodes"]:
        if row["id"] in seen or row["split"] not in ("train", "validation"):
            raise ValueError("duplicate episode or invalid split")
        seen.add(row["id"])
        identity = (str(Path(row["source_video"]).resolve()), row.get("decision_s", row.get("first_touch_s")))
        if identity in touches:
            raise ValueError("duplicate source episode")
        touches.add(identity)
        group = row["source_recording"]
        if group in sources and sources[group] != row["split"]:
            raise ValueError("source recording crosses train/validation")
        sources[group] = row["split"]
        if row["provenance"] not in PROVENANCES:
            raise ValueError("missing label provenance")
        if contaminated(row["source_video"]) or contaminated(Path(root)/row["observation"]):
            raise ValueError(".menu contamination marker")
        observed=np.asarray(row['observation_times'],dtype=float)
        if observed.shape!=(6,) or not np.isfinite(observed).all() or np.any(np.diff(observed)<0):
            raise ValueError('invalid observation timestamps')
        cutoff = row.get("decision_s", row.get("first_touch_s"))
        if not np.isfinite(cutoff) or max(row["observation_times"]) >= cutoff:
            raise ValueError("observation contains labelled touch or future frames")
        if manifest["schema"] == "scene_dataset_v2":
            if row.get("kind") not in ("act", "wait") or row.get("reviewer") not in ("human", "agent", "unchecked"):
                raise ValueError("v2 needs action kind and explicit review provenance")
            if row["kind"] == "wait":
                from .session_data import validate_wait_row
                validate_wait_row(row)
                continue
        if manifest["schema"] == "scene_dataset_v3":
            from .timed_data import validate_plan_row
            validate_plan_row(row)
            if row.get('park')!='The Workshop' or not row.get('device') or row.get('origin') not in ('human','executor'):
                raise ValueError('timed plans need source park/device/origin provenance')
            import json
            key=(str(Path(row['source_video']).resolve()),tuple(row['observation_times']),json.dumps(row['plan'],sort_keys=True))
            if key in planning_inputs: raise ValueError('duplicate input frames and timed target')
            planning_inputs.add(key)
            if row.get("reviewer") not in ("human", "agent", "unchecked") or row.get("gameplay_reviewer") not in ("human", "agent"):
                raise ValueError("timed plans need explicit label and gameplay provenance")
            from .plan import Plan
            encode(Plan.from_dict(row["plan"]), Config(**manifest["capacity"], timed_plan=True))
        else:
            encode(Sequence.from_dict(row["sequence"]), Config(**manifest["capacity"]))


class EpisodeDataset(Dataset):
    def __init__(self, path, split, cfg=None):
        self.path = Path(path)
        self.manifest = read_json(path)
        validate_dataset(self.manifest, self.path.parent)
        self.cfg = cfg or Config(**self.manifest["capacity"], action_gate=self.manifest["schema"] == "scene_dataset_v2",
                                 timed_plan=self.manifest["schema"] == "scene_dataset_v3")
        self.rows = [r for r in self.manifest["episodes"] if r["split"] == split]
        if not self.rows:
            raise ValueError(f"no reviewed {split} episodes")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if contaminated(row["source_video"]) or contaminated(self.path.parent/row["observation"]):
            raise ValueError(".menu contamination marker")
        with np.load(self.path.parent/row["observation"], allow_pickle=False) as data:
            if not np.array_equal(data["times"], row["observation_times"]):
                raise ValueError("cached observation times differ from manifest")
            frames = data["frames"].copy()
        if frames.shape != (6, 3, 448, 207) or not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 1:
            raise ValueError("invalid observation cache")
        if self.cfg.timed_plan:
            from .plan import Plan
            target = encode(Plan.from_dict(row['plan']), self.cfg)
        elif row.get("kind") == "wait":
            from .sequence import Gesture
            from trueskate_ai.sim.timed_waypoints import TimedWaypoints
            dummy = Sequence((Gesture(0, TimedWaypoints(((.5,.5),(.5,.5)),(0,100))),))
            target = encode(dummy, self.cfg)
            for key in ("gesture_mask", "segment_mask", "coordinate_mask"):
                target[key].zero_()
        else:
            target = encode(Sequence.from_dict(row["sequence"]), self.cfg)
        if self.manifest["schema"] == "scene_dataset_v2":
            target["act"] = torch.tensor(float(row["kind"] == "act"))
        return dict(frames=torch.from_numpy(frames), **target)
