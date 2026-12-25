"""Temporary native-frame review server, based on curved/trick audit review.

Uses the existing audit stylesheet, keyboard transport, timed ring overlays and
checked export/shutdown lifecycle. Corrections are a separate sidecar, never a
rewrite of IDM's signals or raw episodes.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from collections import OrderedDict
import datetime
import hashlib
import json
import mimetypes
import re
import signal
import subprocess
import threading
import os
import cv2
from trueskate_ai.research.audit_video import _decode_source_frames
from .data import read_json, write_json, validate_review, REVIEW_SCHEMA
from .labelling import video_times


VIDEO_CHUNK_SIZE = 64 * 1024
FRAME_CACHE_MAX_COUNT = 8
FRAME_CACHE_MAX_BYTES = 8 * 1024 * 1024


def parse_byte_range(value, size):
    """Parse one HTTP byte range; return (start, end), or None if absent."""
    if value is None:
        return None
    value = value.strip()
    # This endpoint serves one range per request. Ignore other units and
    # multi-range sets as HTTP permits, returning the complete file instead.
    if not value.lower().startswith("bytes=") or "," in value:
        return None
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", value, re.IGNORECASE)
    if not match or (not match.group(1) and not match.group(2)):
        raise ValueError("invalid byte range")
    first, last = match.groups()
    if not size:
        raise ValueError("range is unsatisfiable")
    if not first:
        suffix = int(last)
        if suffix <= 0:
            raise ValueError("invalid suffix range")
        return max(0, size - suffix), size - 1
    start = int(first)
    if start >= size:
        raise ValueError("range starts past end of file")
    end = int(last) if last else size - 1
    if end < start:
        raise ValueError("range ends before it starts")
    return start, min(end, size - 1)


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


def decode_native_frame(video, times, index):
    """Seek near a frame, selecting its original PTS rather than a seek approximation."""
    timestamp = float(times[index])
    seek = max(0., timestamp-float(times[0])-.5)
    tolerance = min([.000002]+[abs(timestamp-float(times[i]))/4
                              for i in (index-1,index+1) if 0 <= i < len(times)])
    selection = f"select=between(t\\,{timestamp-tolerance:.9f}\\,{timestamp+tolerance:.9f})"
    command = ["ffmpeg", "-v", "error", "-ss", str(seek), "-copyts", "-i", str(video),
               "-map", "0:v:0", "-vf", selection, "-frames:v", "1", "-fps_mode", "passthrough",
               "-threads", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"]
    try:
        result = subprocess.run(command, check=True, capture_output=True, timeout=10)
        import numpy as np
        image = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR) if result.stdout else None
        if image is not None:
            return image
    except (subprocess.SubprocessError, OSError, cv2.error):
        pass
    # Containers with unusual seek/edit-list behavior retain the canonical decoder.
    frames, _, numbers = _decode_source_frames(video, times, start=timestamp, end=timestamp)
    if numbers != [index] or len(frames) != 1:
        raise ValueError("exact native frame decode returned an unexpected frame")
    return frames[0]


def pixel_stretch(video):
    """Height multiplier that makes a recording's stored pixels square (1 for most)."""
    capture = cv2.VideoCapture(str(video))
    try:
        num, den = capture.get(cv2.CAP_PROP_SAR_NUM), capture.get(cv2.CAP_PROP_SAR_DEN)
        sideways = int(capture.get(cv2.CAP_PROP_ORIENTATION_META)) % 180 == 90
    finally:
        capture.release()
    if num <= 0 or den <= 0:
        return 1.
    return num/den if sideways else den/num


class NativeFrames:
    """Bounded JPEG LRU of exact native frames from the audit decoder."""
    def __init__(self, sources, *, max_count=FRAME_CACHE_MAX_COUNT,
                 max_bytes=FRAME_CACHE_MAX_BYTES):
        self.sources = sources
        self.lock = threading.Lock()
        self.frames = OrderedDict()
        self.stretch = {}
        self.cache_bytes = 0
        self.max_count = max_count
        self.max_bytes = max_bytes

    def frame(self, source, index):
        row = self.sources[source]
        if not 0 <= index < len(row["times"]):
            raise ValueError("unknown native frame")
        key = (source, index)
        with self.lock:
            if key in self.frames:
                self.frames.move_to_end(key)
                return self.frames[key]

            image = decode_native_frame(Path(row["video"]), row["times"], index)
            if source not in self.stretch:
                self.stretch[source] = pixel_stretch(row["video"])
            if self.stretch[source] != 1:
                image = cv2.resize(image, (image.shape[1], round(image.shape[0]*self.stretch[source])))
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError("JPEG encoding failed")
            encoded = jpeg.tobytes()
            if len(encoded) <= self.max_bytes:
                self.frames[key] = encoded
                self.cache_bytes += len(encoded)
                while len(self.frames) > self.max_count or self.cache_bytes > self.max_bytes:
                    _, evicted = self.frames.popitem(last=False)
                    self.cache_bytes -= len(evicted)
            return encoded

    def close(self):
        with self.lock:
            self.frames.clear()
            self.cache_bytes = 0


def serve(raw_path, *, port=8767, open_browser=False, sidecar=None, raw_label_authorization=None):
    raw_path = Path(raw_path).resolve()
    raw = read_json(raw_path)
    if raw_label_authorization is not None:
        raw_label_authorization={**raw_label_authorization,
            'recording_ids':raw_label_authorization.get('recording_ids',[r['id'] for r in raw['recordings']])}
    sources = {r["id"]: dict(**r, times=video_times(r["video"]).tolist()) for r in raw["recordings"]}
    from .review_video import playback_paths
    playback_videos = playback_paths(raw_path, sources)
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
    template = Path(__file__).parents[2]/"idm"/"trick"/"review.html"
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

        @staticmethod
        def source_key(index_text):
            if not re.fullmatch(r"[0-9]+", index_text):
                return None
            try:
                index = int(index_text)
            except ValueError:
                return None
            keys = list(sources)
            return keys[index] if index < len(keys) else None

        def video(self, route, *, head=False):
            parts = route.split("/")
            if len(parts) != 3 or parts[0] or parts[1] != "video":
                return self.send_error(404)
            source = self.source_key(parts[2])
            if source is None:
                return self.send_error(404)
            path = playback_videos[source]
            try:
                stream = path.open("rb")
            except OSError:
                return self.send_error(404)
            try:
                size = os.fstat(stream.fileno()).st_size
            except OSError:
                stream.close()
                return self.send_error(404)

            try:
                range_header = self.headers.get("Range")
                try:
                    byte_range = parse_byte_range(range_header, size)
                except ValueError:
                    self.send_response(416)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return

                partial = byte_range is not None
                start, end = byte_range if partial else (0, size - 1)
                length = max(0, end - start + 1)
                mime = mimetypes.guess_type(path.name)[0]
                if not mime or not mime.startswith("video/"):
                    mime = "video/mp4"
                self.send_response(206 if partial else 200)
                self.send_header("Content-Type", mime)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-store")
                if partial:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if head:
                    return
                stream.seek(start)
                remaining = length
                while remaining:
                    chunk = stream.read(min(VIDEO_CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except OSError:
                # Browsers commonly cancel a media request after seeking. The
                # connection is already unusable, so don't attempt an error body.
                return
            finally:
                stream.close()

        def do_GET(self):
            route = urlparse(self.path).path
            if route.startswith("/video/"):
                return self.video(route)
            try:
                if route == "/": self.reply(page.read_bytes(), "text/html; charset=utf-8")
                elif route == "/style.css": self.reply(style, "text/css")
                elif route == "/manifest": self.reply(json.dumps(manifest).encode())
                elif route.startswith("/frame/"):
                    parts = route.split("/")
                    if (len(parts) != 4 or parts[0] or parts[1] != "frame"
                            or not re.fullmatch(r"[0-9]+", parts[3])):
                        return self.send_error(404)
                    source = self.source_key(parts[2])
                    if source is None:
                        return self.send_error(404)
                    self.reply(cache.frame(source, int(parts[3])), "image/jpeg")
                else: self.send_error(404)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except (ValueError, KeyError, IndexError, OSError) as exc:
                self.reply(json.dumps(dict(error=str(exc))).encode(), status=400)

        def do_HEAD(self):
            route = urlparse(self.path).path
            if route.startswith("/video/"):
                return self.video(route, head=True)
            return self.send_error(404)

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
                    if raw_label_authorization is not None:
                        body={**body,'raw_label_authorization':raw_label_authorization}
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
