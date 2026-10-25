"""Temporary native-frame review server, based on curved/trick audit review.

Uses the existing audit stylesheet, keyboard transport, timed ring overlays and
checked export/shutdown lifecycle. Corrections are a separate sidecar, never a
rewrite of Model 1's signals or raw episodes.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import datetime
import hashlib
import json
import re
import signal
import subprocess
import threading
import cv2
from collections import OrderedDict
from trueskate_ai.research.audit_video import _decode_source_frames
from .data import read_json, write_json, validate_review, REVIEW_SCHEMA
from .labelling import video_times


def execution_warnings(episodes):
    """Expose executor admission failures in the viewer without editing raw labels."""
    from .sequence import Sequence, compile_sequence
    result=[]
    for episode in episodes:
        flags=list(episode.get('flags',[]))
        try:
            if episode.get('sequence') is None:
                raise ValueError('no representable raw sequence')
            compile_sequence(Sequence.from_dict(episode['sequence']))
        except (KeyError,TypeError,ValueError) as exc:
            flags.append(f'execution: {exc}')
        result.append({**episode,'flags':sorted(set(flags))})
    return result


class NativeFrames:
    """Bounded JPEG blocks from the same exact FFmpeg source-frame decoder as audits."""
    def __init__(self, sources):
        self.sources = sources
        self.lock = threading.Lock()
        self.blocks = OrderedDict()

    def frame(self, source, index):
        row = self.sources[source]
        if not 0 <= index < len(row["times"]):
            raise ValueError("unknown native frame")
        block = index//120
        key = (source, block)
        with self.lock:
            if key not in self.blocks:
                lo, hi = block*120, min((block+1)*120, len(row["times"]))-1
                frames, _, numbers = _decode_source_frames(Path(row["video"]), row["times"],
                    start=row["times"][lo], end=row["times"][hi])
                encoded = {}
                for number, frame in zip(numbers, frames):
                    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if not ok: raise ValueError("JPEG encoding failed")
                    encoded[number] = jpeg.tobytes()
                self.blocks[key] = encoded
                while len(self.blocks) > 3: self.blocks.popitem(last=False)
            self.blocks.move_to_end(key)
            return self.blocks[key][index]

    def close(self):
        self.blocks.clear()


def serve(raw_path, *, port=8767, open_browser=False, sidecar=None):
    raw_path = Path(raw_path).resolve()
    raw = read_json(raw_path)
    sources = {r["id"]: dict(**r, times=video_times(r["video"]).tolist()) for r in raw["recordings"]}
    cache = NativeFrames(sources)
    from .boundaries import template, effective_episodes, prepare_review, edit_partition, required_review_recordings
    expanded = bool(raw.get('gesture_files'))
    prior = read_json(sidecar) if sidecar else None
    review = template(raw, prior) if expanded else validate_review(raw, prior) if prior else None
    if review is not None:
        by_id = {row["id"]: row for row in review["episodes"]}
        review = {**review, "episodes": [by_id[e["id"]] for e in (effective_episodes(raw,review["boundaries"]) if expanded else raw["episodes"])]}
    # Generated episode IDs repeat across imports. Bind browser drafts to the
    # actual label run, and to its contents if raw.json is replaced in place.
    identity = str(raw_path)+"\n"+raw_path.read_text()
    draft_key = "scene-review-"+hashlib.sha256(identity.encode()).hexdigest()
    manifest = dict(episodes=execution_warnings(effective_episodes(raw,review['boundaries']) if expanded else raw['episodes']),
                    sources=sources, review=review, draft_key=draft_key,
                    required_recordings=sorted(required_review_recordings(raw)) if expanded else [])
    page = Path(__file__).with_name("review.html")
    template = Path(__file__).parents[2]/"model1"/"trick"/"review.html"
    style = re.search(r"<style>(.*?)</style>", template.read_text(), re.S).group(1).encode()
    saved, stopping = [], threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            route = urlparse(self.path).path
            try:
                if route == "/": self.reply(page.read_bytes(), "text/html; charset=utf-8")
                elif route == "/style.css": self.reply(style, "text/css")
                elif route == "/manifest": self.reply(json.dumps(manifest).encode())
                elif route.startswith("/frame/"):
                    _, _, source, index = route.split("/")
                    # Numeric source index prevents names from becoming URL/file paths.
                    self.reply(cache.frame(list(sources)[int(source)], int(index)), "image/jpeg")
                else: self.send_error(404)
            except (ValueError, KeyError, IndexError, OSError) as exc:
                self.reply(json.dumps(dict(error=str(exc))).encode(), status=400)

        def do_POST(self):
            if self.path not in ("/export", "/boundaries") or saved:
                return self.send_error(404)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length < 2**20: raise ValueError("report size invalid")
                body=json.loads(self.rfile.read(length))
                if self.path == '/boundaries':
                    if not expanded: raise ValueError('source gesture files required for boundary edits')
                    updated=template(raw,body['review']) if body.get('preview') else edit_partition(raw,body['review'],body['episode'],split_s=body.get('split_s'),merge=body.get('merge',False))
                    return self.reply(json.dumps(dict(review=updated,episodes=execution_warnings(effective_episodes(raw,updated['boundaries'])))).encode())
                if body.get('schema')=='scene_review_v2':
                    effective, checked = prepare_review(raw,body)
                    validate_review(effective,checked)
                    review=body
                else:
                    review = validate_review(raw, body)
                stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                path = raw_path.parent/f"review-{stamp}.json"
                write_json(path, review)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return self.reply(json.dumps(dict(error=str(exc))).encode(), status=400)
            self.reply(json.dumps(dict(path=str(path))).encode())
            saved.append(path)
            stopping.set()

        def log_message(self, *args): pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.timeout = .3
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Scene review: {url}; Export saves a checked sidecar and stops this server.", flush=True)
    if open_browser: subprocess.run(["open", "-a", "Google Chrome", url], check=True)
    previous = {}
    if threading.current_thread() is threading.main_thread():
        previous = {sig: signal.signal(sig, lambda *_: stopping.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        while not stopping.is_set(): server.handle_request()
    finally:
        server.server_close(); cache.close()
        for sig, handler in previous.items(): signal.signal(sig, handler)
    if saved: print(f"REVIEW_EXPORTED {saved[0]}", flush=True)
    return saved[0] if saved else None
