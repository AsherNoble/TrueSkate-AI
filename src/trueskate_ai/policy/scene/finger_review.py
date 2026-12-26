"""Review the anatomical roles of the gestures in original human recordings.

Example: python -m trueskate_ai.policy.scene.finger_review --evidence-root ... --out ...
The original model output and footage are read-only. Each keypress is saved locally.
"""
import argparse
from collections import Counter
from contextlib import suppress
from datetime import datetime, timezone
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
from urllib.parse import urlparse

from trueskate_ai.idm.curved.capture import file_sha256
from trueskate_ai.collection.pico_seed_library import human_catalog
from .finger_historical import historical_sources
from .finger_rules import decide, kickflip_roles
from .finger_touches import frame_times, load_batch
from .finger_visible import display_gestures
from .labelling import video_times
from .review import NativeFrames, parse_byte_range
from .review_video import _atomic_json

ROLES = {"index", "middle", "unsure", "invalid"}
LIBRARY = "SCENE-ROUTINE-20261102"
STARTER = ("plain-001", "routine-001", "failed-002", "plain2-001")


def load_inventory(evidence):
    evidence = Path(evidence)
    current = evidence / LIBRARY
    training = json.loads((current / "touchstate-v4/manifest.json").read_text())["recordings"]
    approved = {r["id"]: r for r in training if r["split"] == "train"}
    manifests = (evidence / "SCENE-ROUTINE-20261029/labels", current / "labels",
                 current / "labels-plain2", current / "labels-failed")
    inventory = {}
    for folder in manifests:
        raw = json.loads((folder / "raw.json").read_text())
        for recording in raw["recordings"]:
            rid = recording["id"]
            if rid not in approved or recording["origin"] != "human" or recording["split"] != "train":
                continue
            if rid in inventory or recording.get("source_recording", rid) != rid:
                raise ValueError(f"ambiguous training recording {rid}")
            video = Path(recording["video"]).resolve(strict=True)
            label = Path(raw["gesture_files"][rid]).resolve(strict=True)
            gestures = json.loads(label.read_bytes())
            if not gestures:
                raise ValueError(f"no gestures for {rid}")
            inventory[rid] = dict(id=rid, video=video, label=label, gestures=gestures,
                                  video_sha256=file_sha256(video), gesture_sha256=file_sha256(label),
                                  routine=recording.get("routine"), deck=approved[rid].get("deck") or recording.get("deck"),
                                  outcome=recording.get("outcome"), park=recording.get("park"))
    if not inventory:
        raise ValueError("no human training recordings found")
    order = [k for k in STARTER if k in inventory]
    order.extend(sorted(inventory.keys() - set(order)))
    original_sources = [inventory[k] for k in order]
    varied = []
    for row in human_catalog(evidence):
        rid = row['source_id']
        common = {k: row[k] for k in ('source_class', 'source_groups', 'seed_eligible', 'source_split',
                  'split', 'source_collection', 'unplayable_indices', 'source_filename')}
        if rid in inventory:
            if (row['video_sha256'], row['gesture_sha256']) != (inventory[rid]['video_sha256'], inventory[rid]['gesture_sha256']):
                raise ValueError(f'inconsistent source identity for {rid}')
            inventory[rid].update(common)
        elif row['source_class'] == 'varied_play':
            varied.append(dict(id=rid, video=Path(row['video_path']), label=Path(row['gesture_path']),
                               gestures=row['gestures'], video_sha256=row['video_sha256'],
                               gesture_sha256=row['gesture_sha256'], routine='Varied play',
                               deck=row['source_deck'], outcome=row['source_outcome'], park=row['source_park'],
                               **common))
    def priority(source):
        usable = any(g['verdict'] == 'usable' and g.get('boundaries_checked') for g in source['source_groups'])
        return (('train', 'validation', 'test').index(source['split']), not usable, source['id'])
    return original_sources + sorted(varied, key=priority) + historical_sources(evidence)


def plan_targets(paths, sources, split="train"):
    """Select original varied-play gestures from the requested train or validation plans."""
    if split not in ("train", "validation"):
        raise ValueError("finger review requires a training or validation plan")
    label = "training" if split == "train" else "validation"
    files = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            matches = sorted(path.glob(f"pilot-{split}-*.json"))
            if not matches:
                raise ValueError(f"no {label} plans found in {path}")
            files.extend(matches)
        else:
            files.append(path)
    result = {}
    for path in files:
        plan = json.loads(path.read_text())
        if plan.get("split") != split:
            raise ValueError(f"review pilot requires a {label} plan: {path.name}")
        sequences = [seq for seq in plan['sequences'] if seq.get('source_class') == 'varied_play']
        # The shortest excerpt in the first plan gives the operator a quick first task.
        for sequence in sorted(sequences, key=lambda seq: len(seq['source_gesture_indices'])):
            rid = sequence['source_recording']
            source = sources.get(rid)
            if (source is None or source.get('source_class') != 'varied_play' or
                    source.get('split') != split or source['gesture_sha256'] != sequence['gesture_sha256']
                    or source['video_sha256'] != sequence['video_sha256']):
                raise ValueError(f"plan refers to a different source or split: {rid}")
            excerpt = sequence['source_gesture_indices']
            group = next((g for g in source['source_groups'] if g['id'] == sequence['source_episode_id']), None)
            if (not group or not excerpt or any(type(i) is not int or i not in group['indices']
                                                or i in source.get('unplayable_indices', ()) for i in excerpt)):
                raise ValueError(f"plan gesture outside original reviewed group: {rid}")
            selected = result.setdefault(rid, dict(hash=source['gesture_sha256'], indices=[]))
            selected['indices'].extend(i for i in excerpt if i not in selected['indices'])
    return result


class Review:
    def __init__(self, sources, out, plans=(), *, plan_split="train"):
        self.plan_split = plan_split
        self.plans = tuple(plans)
        self.sources = sources
        self.by_id = {s["id"]: s for s in sources}
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.path = self.out / "progress.json"
        self.lock = threading.RLock()
        if len(self.by_id) != len(sources):
            raise ValueError("duplicate review source")
        self.rules = {}
        for source in sources:
            decisions, notes = kickflip_roles(source)
            if source.get("source_class") == "historical_trick":
                decisions = [decide(g["name"], reason=f"{g['name']} in the original 360 Flip.")
                             for g in source["gestures"]]
            for i in source.get("unplayable_indices", ()):
                decisions[i] = decide(None, "invalid", "no_timed_path",
                                      "Single-frame detection without a timed gesture path.")
            self.rules[source["id"]] = decisions, notes
        identity = [(s["id"], s["video_sha256"], s["gesture_sha256"]) for s in sources]
        def digest(entries):
            return hashlib.sha256(json.dumps(entries).encode()).hexdigest()
        self.identities = {sid: [video, gesture] for sid, video, gesture in identity}
        self.identity = digest(identity)
        self.saved = (json.loads(self.path.read_text()) if self.path.exists() else
                      dict(identity=self.identity, revision=0, roles={}, history=[]))
        if self.saved["identity"] != self.identity:
            prior = self.saved.get("source_identities")
            if prior is None:
                # Original review format stored the digest of the ordered routine-only inventory.
                legacy = [row for row in identity if self.by_id[row[0]].get('source_class') in (None, 'kickflip_routine')]
                if digest(legacy) == self.saved["identity"]:
                    prior = {sid: [video, gesture] for sid, video, gesture in legacy}
            if not prior or any(self.identities.get(k) != v for k, v in prior.items()):
                raise ValueError("recordings or gesture files changed since this review began; choose a new output directory")
            self.saved = dict(self.saved, identity=self.identity, source_identities=self.identities,
                              revision=self.saved["revision"] + 1)
            _atomic_json(self.path, self.saved)

    def state(self):
        roles, provenance = {}, {}
        for source, (decisions, _) in self.rules.items():
            roles[source] = {str(i): row["role"] for i, row in enumerate(decisions) if row["role"]}
            provenance[source] = {str(i): row["role_source"] for i, row in enumerate(decisions) if row["role"]}
        for source, manual in self.saved["roles"].items():
            roles[source].update(manual)
            for i in manual:
                provenance[source][i] = self.saved.get("manual_methods", {}).get(source, {}).get(i, "manual")
        return dict(revision=self.saved["revision"], roles={k: v for k, v in roles.items() if v},
                    role_sources=provenance, undo_available=bool(self.saved["history"]))


    def manifest(self):
        rows = []
        for source in self.sources:
            decisions, notes = self.rules[source["id"]]
            row = {k: v for k, v in source.items() if k not in ("video", "label", "native_review_times")}
            row["gestures"] = display_gestures(source)
            rows.append(dict(**row, decisions=decisions, source_notes=notes))
        try:
            targets, error = plan_targets(self.plans, self.by_id, self.plan_split), None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            targets, error = {}, str(exc)
        return dict(sources=rows, state=self.state(), pilot_targets=targets, pilot_error=error,
                    rule_enabled=any(s.get("routine") == "3 pushes then a kickflip" for s in self.sources))


    def check_source(self, source):
        if source not in self.by_id:
            raise ValueError("unknown recording")
        return self.by_id[source]["gestures"]

    def edit(self, action, request):
        with self.lock:
            if request.get("revision") != self.saved["revision"]:
                raise RuntimeError("another tab saved a change; reload and retry")
            if action == "export":
                return self.export()
            roles = self.saved["roles"].copy()
            history = self.saved["history"].copy()
            methods = {s: dict(v) for s, v in self.saved.get("manual_methods", {}).items()}
            if action == "undo":
                if not history:
                    raise ValueError("nothing to undo")
                change = history.pop()
                source = change["source"]
                updated = roles[source].copy()
                for i, previous in change["previous"].items():
                    if previous is None:
                        updated.pop(i, None)
                    else:
                        updated[i] = previous
                    prior_method = change.get("previous_methods", {}).get(i)
                    if prior_method:
                        methods.setdefault(source, {})[i] = prior_method
                    else:
                        methods.setdefault(source, {}).pop(i, None)
            else:
                source = request.get("source")
                gestures = self.check_source(source)
                updated = roles.get(source, {}).copy()
                if action == "edit":
                    i, role = request.get("index"), request.get("role")
                    if type(i) is not int or not 0 <= i < len(gestures) or role not in ROLES:
                        raise ValueError("invalid gesture or role")
                    changes = {str(i): role}
                elif action == "pattern":
                    prior = request.get("prior")
                    reference = self.check_source(prior)
                    changes = self.state()["roles"].get(prior, {})
                    if (prior == source or len(reference) != len(gestures) or len(changes) != len(gestures)
                            or any(v not in ("index", "middle") for v in changes.values())):
                        raise ValueError("choose a fully assigned prior clip with the same gesture count")
                    if any(updated.get(i, role) != role for i, role in changes.items()):
                        raise ValueError("previous pattern would replace a different assignment")
                else:
                    raise ValueError("unknown action")
                changes = {i: v for i, v in changes.items() if updated.get(i) != v}
                if not changes:
                    return {"state": self.state()}
                previous_methods = {i: methods.get(source, {}).get(i) for i in changes}
                history.append(dict(source=source, previous={i: updated.get(i) for i in changes},
                                    previous_methods=previous_methods))
                methods.setdefault(source, {}).update(dict.fromkeys(changes, "manual" if action == "edit" else "manual_pattern"))
                updated.update(changes)
            roles[source] = updated
            new = dict(identity=self.identity, source_identities=self.identities, roles=roles, revision=self.saved["revision"] + 1, history=history,
                       manual_methods=methods)
            _atomic_json(self.path, new)
            self.saved = new
            self.publish()
            return dict(state=self.state(), changed_source=source,
                        changed_index=int(next(iter(change["previous"]))) if action == "undo" else None)

    def report(self):
        rows, counts = [], Counter()
        state = self.state()
        for source in self.sources:
            sid = source["id"]
            assigned = state["roles"].get(sid, {})
            decisions, notes = self.rules[sid]
            gestures = []
            for i, (gesture, decision) in enumerate(zip(source["gestures"], decisions)):
                key = str(i)
                role = assigned.get(key)
                counts[role or "unreviewed"] += 1
                gestures.append(dict(**{k: v for k, v in decision.items() if k not in ("role", "role_source")},
                                     gesture_index=i, onset_s=gesture["onset_s"], release_s=gesture["release_s"],
                                     role=role, role_known=role in ("index", "middle"),
                                     role_source=state["role_sources"][sid].get(key, "unassigned")))
            # Historical varied-play verdicts qualify individual groups independently.
            flagged = notes or (source.get("source_class") != "varied_play" and
                                any(g["role"] == "invalid" for g in gestures))
            provenance = {k: source[k] for k in ("source_class", "source_split", "split", "source_groups",
                          "source_collection", "seed_eligible", "source_filename", "label_origin", "contact_timing") if k in source}
            rows.append(dict(source_recording=sid, video_sha256=source["video_sha256"],
                             gesture_sha256=source["gesture_sha256"], gestures=gestures,
                             seed_geometry_status="needs_geometry_review" if flagged else "as_proposed",
                             geometry_notes=notes, **provenance))
        return dict(schema="human_gesture_roles_v1", revision=self.saved["revision"],
                    complete=counts["unreviewed"] == 0, counts=counts, recordings=rows)

    def publish(self):
        _atomic_json(self.out / "role-assignments.json", self.report())

    def export(self):
        for source in self.sources:
            if any(file_sha256(source[key]) != source[dig]
                   for key, dig in (("label", "gesture_sha256"), ("video", "video_sha256"))):
                raise ValueError(f"original changed for {source['id']}; review cannot be exported")
        report = self.report()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = self.out / f"roles-{stamp}.json"
        _atomic_json(path, report)
        return dict(path=str(path), counts=report["counts"])



def server(review, port):
    from .review_frame_batches import AheadFrameBatches, NativeFrameBatches

    sources = {str(i): dict(video=s["video"]) for i, s in enumerate(review.sources)}
    for i, source in enumerate(review.sources):
        if "native_review_times" in source:
            sources[str(i)]["times"] = source["native_review_times"]
    frames = NativeFrames(sources)
    times_lock = threading.Lock()

    def load_times(key):
        source = sources[key]
        with times_lock:
            if "times" not in source:
                own = review.sources[int(key)].get("source_class") == "original_touch"
                source["times"] = frame_times(source["video"]) if own else video_times(source["video"]).tolist()
        return source["times"]

    # The touch queue is long and plays each clip with a lead-in: decode ahead of the reviewer.
    queue = [(i, j, g) for i, s in enumerate(review.sources) if s.get("source_class") == "original_touch"
             for j, g in enumerate(s["gestures"])]

    def pending(position):
        i, j, _ = queue[position]
        with review.lock:
            return str(j) not in review.state()["roles"].get(review.sources[i]["id"], {})

    batches = (AheadFrameBatches(sources, [(str(i), g["onset_s"] - 2.1, g["release_s"] + .8) for i, _, g in queue],
                                 pending, load_times).start() if queue else NativeFrameBatches(sources))
    path = Path(__file__).with_name("finger_review.html")
    template = Path(__file__).parents[2] / "idm/trick/review.html"
    style = re.search(r"<style>(.*?)</style>", template.read_text(), re.S).group(1).encode()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json", status=200):
            if mime == "application/json":
                data = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def video(self, key):
            p = sources[key]["video"]
            with p.open("rb") as src:
                size = p.stat().st_size
                try:
                    extent = parse_byte_range(self.headers.get("Range"), size)
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                first, last = extent or (0, size - 1)
                self.send_response(206 if extent else 200)
                self.send_header("Content-Type", "video/quicktime" if p.suffix.lower() == ".mov" else "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(last - first + 1))
                if extent:
                    self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
                self.end_headers()
                if self.command == "HEAD":
                    return
                src.seek(first)
                remaining = last - first + 1
                while remaining:
                    chunk = src.read(min(remaining, 65536))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_GET(self):
            route = urlparse(self.path).path
            try:
                if route == "/":
                    return self.reply(path.read_bytes(), "text/html; charset=utf-8")
                if route == "/style.css":
                    return self.reply(style, "text/css")
                if route == "/manifest":
                    with review.lock:
                        return self.reply(review.manifest())
                match = re.fullmatch(r"/(video|times|frame|frames)/(\d+)(?:/(\d+))?", route)
                if not match:
                    return self.send_error(404)
                kind, key, frame = match.groups()
                if key not in sources or (kind in ("frame", "frames")) != (frame is not None):
                    return self.send_error(404)
                if kind == "video":
                    return self.video(key)
                load_times(key)
                if kind == "times":
                    return self.reply({"times": sources[key]["times"]})
                if kind == "frames":
                    return self.reply(batches.batch(key, int(frame)), "application/octet-stream")
                return self.reply(frames.frame(key, int(frame)), "image/jpeg")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (ValueError, OSError) as error:
                self.reply({"error": str(error)}, status=400)

        do_HEAD = do_GET

        def do_POST(self):
            action = urlparse(self.path).path.removeprefix("/")
            if action not in {"edit", "undo", "pattern", "export"}:
                return self.send_error(404)
            origin = self.headers.get("Origin")
            if self.headers.get_content_type() != "application/json" or (origin and origin != "http://" + self.headers["Host"]):
                return self.send_error(403)
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                if not 0 < size < 4096:
                    raise ValueError("invalid request size")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("invalid request")
                result = review.edit(action, data)
                self.reply(result)
                if action == "export":
                    print(f"Export saved at {result['path']}", flush=True)
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
            except RuntimeError as error:
                self.reply({"error": str(error)}, status=409)
            except (ValueError, TypeError, OSError) as error:
                self.reply({"error": str(error)}, status=400)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path)
    parser.add_argument("--touches", type=Path, help="a finger_touches.py batch; labels are saved inside it")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int, default=8784)
    parser.add_argument("--plans", type=Path, nargs="+", default=(),
                        help="explicit plan JSONs or a folder of pilot-<split>-*.json files")
    parser.add_argument("--plan-split", choices=("train", "validation"), default="train",
                        help="only select pilot targets from plans and original sources in this split")
    args = parser.parse_args()
    if args.touches:
        if args.evidence_root or args.plans:
            parser.error("--touches replaces --evidence-root and --plans")
        args.out = args.out or args.touches
    elif not args.evidence_root or not args.out:
        parser.error("--evidence-root and --out are required without --touches")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "server.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = load_batch(args.touches) if args.touches else load_inventory(args.evidence_root)
        review = Review(sources, args.out, args.plans, plan_split=args.plan_split)
        review.publish()
        with server(review, args.port) as httpd:
            print(f"http://127.0.0.1:{httpd.server_port}/  {len(review.sources)} original recordings", flush=True)
            with suppress(KeyboardInterrupt):
                httpd.serve_forever()


if __name__ == "__main__":
    main()
