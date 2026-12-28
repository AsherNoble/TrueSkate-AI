"""Read qualified timed-label recordings with their original native presentation times."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import finger_labels
from .timed_contacts import STEP_US, query_targets, validate_labels
from .packed_frames import PackedFrames
from .pico_clips import MARKERS
from trueskate_ai.collection.skateboards import condition, CATALOGUE, catalogue

BUNDLE_SCHEMA = "pico-timed-model1-bundle-v1"
FRAME_SHAPE = (288,128,3)
WINDOW = 120
LEGACY_FRAME_TRANSFORM = "full-rgb24-cv2-area-128x288-v1"
DIRECT_FRAME_TRANSFORM = "pyav-area-rgb24-128x288-v1"
FRAME_TRANSFORMS = (LEGACY_FRAME_TRANSFORM,DIRECT_FRAME_TRANSFORM)

OVERLAP_PROFILE = 'native-overlap-stride-v1'
OVERLAP_STRIDES = (60,30,15)


def episode_selection(row):
    selection=row.get('episode_selection')
    if selection is None:return None
    if (not isinstance(selection,dict) or set(selection)!={'profile','stride_frames'}
            or selection['profile']!=OVERLAP_PROFILE or selection['stride_frames'] not in OVERLAP_STRIDES
            or type(selection['stride_frames']) is not int):
        raise ValueError('unsupported explicit native overlap episode selection')
    return selection


def validate_episode_spans(row,count):
    selection=episode_selection(row);spans=row['episodes']
    if not isinstance(spans,list) or not spans:raise ValueError('recording has no admitted episodes')
    before=None;prior_end=0
    for start,length in spans:
        if (type(start) is not int or type(length) is not int or length not in (120,300,600)
                or start<0 or start+length>count or (selection is None and start<prior_end)
                or (selection is not None and before is not None and (start,length)<=before)):
            raise ValueError('overlapping, duplicate or invalid admitted episodes')
        before=(start,length);prior_end=start+length
    if selection:
        # A compact bundle remaps indices after gaps; retain its original
        # exact stride grid and one-to-one source span mapping.
        original=row.get('source_episodes',spans)
        if (len(original)!=len(spans) or any(n!=m for (_,n),(_,m) in zip(original,spans))
                or any(type(a) is not int or a<0 for a,_ in original)
                or list(map(tuple,original))!=sorted(set(map(tuple,original)))):
            raise ValueError('native overlap window source grid differs')
        for n in (120,300,600):
            starts=[a for a,length in original if length==n]
            if any(b-a<selection['stride_frames'] for a,b in zip(starts,starts[1:])):
                raise ValueError('native overlap window minimum stride differs')
        if 'source_episodes' in row:
            ranges=episode_union(original,merge_adjacent=True);offset=0;locations=[]
            for a,n in ranges:locations.append((a,n,offset));offset+=n
            expected=[]
            for a,n in original:
                first,_,base=next((x,y,o) for x,y,o in locations if x<=a and a+n<=x+y)
                expected.append([base+a-first,n])
            if offset!=count or expected!=spans:
                raise ValueError('compact overlap membership differs from original native union')
    return spans


def episode_union(spans,*,merge_adjacent=False):
    """Each native frame once, merging overlap (optionally adjacent packing ranges)."""
    result=[]
    for start,length in sorted(spans):
        end=start+length
        if result and (start<result[-1][0]+result[-1][1] or
                       merge_adjacent and start==result[-1][0]+result[-1][1]):
            a,n=result[-1];result[-1][1]=max(a+n,end)-a
        else:result.append([start,length])
    return result


def evaluation_episodes(row):
    # The model scored on held-out recordings must not count the same
    # physical event or query timestamp twice because of overlapping clips.
    return episode_union(row['episodes']) if episode_selection(row) else row['episodes']



def frame_transform_version(metadata):
    transform=metadata.get("frame_transform",LEGACY_FRAME_TRANSFORM)
    if transform not in FRAME_TRANSFORMS:
        raise ValueError("unsupported timed RGB frame transform")
    return transform


def make_frame_transform(version):
    """Matching native RGB preprocessing for physical packing and human inference."""
    frame_transform_version({"frame_transform":version})
    if version==DIRECT_FRAME_TRANSFORM:
        from av.video.reformatter import Interpolation
        from trueskate_ai.collection.native_video import make_swscale_reformatter
        reformatter=make_swscale_reformatter()
        def transform(frame):
            return reformatter(frame,width=FRAME_SHAPE[1],height=FRAME_SHAPE[0],
                format="rgb24",interpolation=Interpolation.AREA).to_ndarray(format="rgb24")
    else:
        import cv2
        def transform(frame):
            return cv2.resize(frame.to_ndarray(format="rgb24"),FRAME_SHAPE[1::-1],interpolation=cv2.INTER_AREA)
    return transform


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _validate_packed_intervals(intervals, count):
    """Native [start,length] ranges actually written to a sparse RGB array."""
    if not isinstance(intervals,list) or not intervals:
        raise ValueError("invalid packed native frame ranges")
    prior_end=0
    for interval in intervals:
        if not isinstance(interval,(list,tuple)) or len(interval)!=2:
            raise ValueError("invalid packed native frame range")
        start,length=interval
        if (type(start) is not int or type(length) is not int or length<=0
                or start<prior_end or start+length>count):
            raise ValueError("overlapping or invalid packed native frame ranges")
        prior_end=start+length
    return intervals


def load_bundle(manifest, *, member_hashes=None, fingers=None):
    """Validate a bundle. ``fingers`` is a finger file covering every recording in it."""
    if fingers is not None:
        fingers = finger_labels.read(fingers)["recordings"]
    manifest = Path(manifest).resolve()
    root = manifest.parent
    data = json.loads(manifest.read_text())
    if data.get("schema") != BUNDLE_SCHEMA or not data.get("recordings"):
        raise ValueError("expected a nonempty timed teacher bundle")
    if any((root / m).exists() for m in MARKERS):
        raise ValueError("timed bundle contains contamination marker")
    groups, names, sources, records = {}, set(), set(), []
    digest = hashlib.sha256(manifest.read_bytes())
    if any("skateboard" in row for row in data["recordings"]):
        catalogue(root/"skateboards.json")
        digest.update(file_hash(root/"skateboards.json").encode())
    for row in data["recordings"]:
        frame_transform_version(row)
        group, split, name = row["group"], row["split"], row["id"]
        if (not group or not name or name in names or split not in ("train","validation","test")
                or groups.setdefault(group,split) != split or not row.get("park") or not ("skateboard" in row or row.get("deck"))):
            raise ValueError("invalid recording identity, condition, or group split")
        names.add(name)
        paths = {}
        hashes = {}
        for key in ("frames","pts","labels"):
            p = (root / row[key]).resolve()
            if (Path(row[key]).is_absolute() or not p.is_relative_to(root) or not p.is_file() or any((p.parent / m).exists()
                    or p.with_suffix(m).exists() for m in MARKERS)):
                raise ValueError("invalid or contaminated timed bundle member")
            identity = file_hash(p)
            if "member_sha256" in row and row["member_sha256"].get(key) != identity:
                raise ValueError(f"assembled timed bundle member changed: {name}/{key}")
            if key == "frames":
                if identity in sources:
                    raise ValueError("duplicate recording frames in bundle")
                sources.add(identity)
            digest.update(identity.encode())
            hashes[key] = identity
            paths[key] = p
        labels = validate_labels(json.loads(paths["labels"].read_text()))
        if fingers is not None:
            try:
                labels = validate_labels(finger_labels.apply(labels, fingers.get(name), hashes["labels"]))
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
        source=labels["source"]
        if source["kind"] != "pico-usb-completion" or source.get("admission")!="passed":
            raise ValueError("teacher training requires admitted USB execution truth")
        for key in ("video_sha256","receipts_sha256","clock_evidence_sha256"):
            val=source.get(key)
            if not isinstance(val,str) or len(val)!=64 or any(c not in "0123456789abcdef" for c in val):
                raise ValueError("missing physical capture identity")
        raw_id=("source",source["video_sha256"])
        if raw_id in sources or source.get("park",row["park"])!=row["park"] or (condition(source) != condition(row) if "skateboard" in row else source.get("deck",row["deck"])!=row["deck"]):
            raise ValueError("source or condition does not match its recording")
        sources.add(raw_id)
        frames = (PackedFrames(paths["frames"]) if paths["frames"].suffix==".mkv"
                  else np.load(paths["frames"],mmap_mode="r",allow_pickle=False))
        t = np.load(paths["pts"],allow_pickle=False)
        if (t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0)
                or frames.shape!=(len(t),*FRAME_SHAPE) or frames.dtype!=np.uint8):
            raise ValueError("native frame or timestamp mismatch")
        pts_us = np.rint(t*1e6).astype(np.int64)
        packed=None
        if "packed_intervals" in row:
            packed=_validate_packed_intervals(row["packed_intervals"],len(t))
        for start,length in validate_episode_spans(row,len(t)):
            if packed is not None and not any(a<=start and start+length<=a+n for a,n in packed):
                raise ValueError("admitted episode includes unwritten native RGB frames")
            times = pts_us[start:start+length]
            if (not any(lo <= times[0] and times[-1] <= hi for lo,hi in labels["valid_intervals_us"])
                    or np.diff(times).max()>50_000 or np.diff(times).min()<=0):
                raise ValueError("episode crosses unsupported timing or a native frame gap")
            if any(lo<=times[-1] and hi>=times[0] for lo,hi in source.get("calibration_intervals_us",[])):
                raise ValueError("calibration contact in training episode")
            if not oracle_episode(pts_us,labels,start,length):
                raise ValueError("incomplete or unrepresentable timed episode")
        records.append((row,frames,pts_us,labels))
        if member_hashes is not None:
            member_hashes[name] = hashes
    return digest.hexdigest(),records


def _verify_compact_copy(original, moved, frames, raw_times, short_frames, short_times):
    """Check every remap and each distinct source/destination pair after both flushes."""
    def signatures():
        arrays = (frames, raw_times, short_frames, short_times)
        return tuple((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                     for s in (os.stat(a.filename) for a in arrays))

    before = signatures()
    if (not original or len(original) != len(moved)
            or raw_times.ndim != 1 or short_times.ndim != 1 or short_times.dtype != raw_times.dtype
            or frames.shape != (len(raw_times), *FRAME_SHAPE) or frames.dtype != np.uint8
            or short_frames.shape != (len(short_times), *FRAME_SHAPE) or short_frames.dtype != frames.dtype):
        raise ValueError("inconsistent compact copy shape or membership")
    source_end = written = 0
    previous = (-1, 0)
    for (start, length), (offset, size) in zip(original, moved, strict=True):
        # Source episodes are sorted. Their union up to this point is a packed prefix.
        if (any(type(v) is not int for v in (start, length, offset, size))
                or (start, length) <= previous or start < 0 or size != length
                or length not in (120, 300, 600) or start+length > len(raw_times)
                or offset < 0 or offset+size > len(short_times)):
            raise ValueError("invalid compact copy span")
        overlap = max(0, source_end-start)
        if offset != written-overlap:
            raise ValueError("compact copy offset differs from native union")
        for i in range(overlap, length, 8):
            j = min(i+8, length)
            if (not np.array_equal(short_frames[offset+i:offset+j], frames[start+i:start+j])
                    or not np.array_equal(short_times[offset+i:offset+j], raw_times[start+i:start+j])
                    or short_times[offset+i:offset+j].tobytes() != raw_times[start+i:start+j].tobytes()):
                raise ValueError("compact bundle changed original admitted pixels or times")
        written += max(0, length-overlap)
        source_end = max(source_end, start+length)
        previous = start, length
    if written != len(short_times) or signatures() != before:
        raise ValueError("compact copy length or file identity changed")


def _compact_signature(p):
    import stat
    s = p.lstat()
    if not stat.S_ISREG(s.st_mode) or p.resolve() != p:
        raise ValueError("compact copy file identity changed")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _check_compact_inputs(pins, roots):
    # Keep the existing exclusive-owner requirement through publication.
    for root in roots:
        if any(os.path.lexists(root / name) for name in (*MARKERS, "timed-test-exposure.json")):
            raise ValueError("compact copy contamination or exposure marker")
    for p, before in pins.items():
        if _compact_signature(p) != before:
            raise ValueError("compact copy file identity changed")
        if any(os.path.lexists(p.parent / m) or os.path.lexists(p.with_suffix(m)) for m in MARKERS):
            raise ValueError("compact copy member contamination marker")


def _pin_compact_source(manifest, data, pins):
    root = manifest.parent
    members = {row[key] for row in data["recordings"] for key in ("frames", "pts", "labels")}
    if any("skateboard" in row for row in data["recordings"]):
        members.add("skateboards.json")
    for name in members:
        p = root / name
        if Path(name).is_absolute() or not p.resolve().is_relative_to(root) or p == manifest:
            raise ValueError("invalid compact source")
        pins[p] = _compact_signature(p)
    _check_compact_inputs(pins, (root,))


def _compact_array_start(p, offset, expected_size):
    if not 0 < offset <= 4096:
        raise ValueError("unsupported compact copy header")
    with p.open("rb") as f:
        header = f.read(offset)
    if len(header) != offset:
        raise ValueError("truncated compact copy header")
    identity = _compact_signature(p)[:3]
    if identity[2] != expected_size:
        raise ValueError("compact copy file size changed")
    return identity, header


def _compare_persisted_copy(row, episodes, frames, raw_times, targets, opened, pins):
    for name, expected in zip(targets, opened, strict=True):
        pins[name] = _compact_signature(name)
        if _compact_array_start(name, len(expected[1]), expected[0][2]) != expected:
            raise ValueError("compact copy file identity changed")
    # Compare the actual files, even if a previous mapping is still readable.
    stored_frames, stored_times = (np.load(name, mmap_mode="r", allow_pickle=False) for name in targets)
    _verify_compact_copy(row["episodes"], episodes, frames, raw_times, stored_frames, stored_times)


def compact_bundle(manifest, out):
    """Copy precisely the admitted frame slices into a separate training-only bundle.

    The source remains untouched for review. Native timestamps and label bytes
    stay unchanged; only packed frame indices move. Source identity, original
    episode indices and original file hashes stay with every compact row.
    """
    manifest, out = Path(manifest).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    unique = os.environ.get("TRUESKATE_COMPACT_UNIQUE_CHECKS") == "1"
    if unique:
        pins = {manifest: _compact_signature(manifest)}
    data = json.loads(manifest.read_text())
    if (manifest.parent/"timed-test-exposure.json").exists():
        raise ValueError("original bundle already exposed its test split")
    if "compact_of" in data:
        raise ValueError("compact an original admitted bundle, not another compact bundle")
    if unique:
        _pin_compact_source(manifest, data, pins)
    source_hashes = {}
    source_identity, records = load_bundle(manifest, member_hashes=source_hashes)
    root = manifest.parent
    source_bytes = manifest.stat().st_size
    if any("skateboard" in row for row, _, _, _ in records):
        source_bytes += (root/"skateboards.json").stat().st_size
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        dest = Path(staging)/"bundle"
        dest.mkdir()
        rows = []
        for ordinal, (row, frames, _, _) in enumerate(records):
            directory = dest/f"{ordinal:06d}"
            directory.mkdir()
            raw_times = np.load(root/row["pts"], mmap_mode="r", allow_pickle=False)
            ranges=episode_union(row["episodes"],merge_adjacent=True) if episode_selection(row) else row["episodes"]
            count=sum(length for _,length in ranges)
            short_frames = np.lib.format.open_memmap(directory/"frames.npy", mode="w+",
                dtype=frames.dtype, shape=(count,*FRAME_SHAPE))
            short_times = np.lib.format.open_memmap(directory/"pts.npy", mode="w+",
                dtype=raw_times.dtype, shape=(count,))
            if unique:
                targets = (directory/"frames.npy", directory/"pts.npy")
                opened = tuple(_compact_array_start(p, x.offset, x.offset + x.nbytes)
                               for p, x in zip(targets, (short_frames, short_times), strict=True))
            offset,locations=0,[]
            for start,length in ranges:
                short_frames[offset:offset+length]=frames[start:start+length]
                short_times[offset:offset+length]=raw_times[start:start+length]
                locations.append((start,length,offset));offset+=length
            episodes=[]
            for start,length in row["episodes"]:
                a,_,offset=next((a,n,o) for a,n,o in locations if a<=start and start+length<=a+n)
                episodes.append([offset+start-a,length])
            short_frames.flush(); short_times.flush()
            if unique:
                # macOS can update file times again when a writable mapping closes.
                del short_frames, short_times
                _compare_persisted_copy(row, episodes, frames, raw_times, targets, opened, pins)
            else:
                for (start,length), (offset,_) in zip(row["episodes"], episodes):
                    if (not np.array_equal(short_frames[offset:offset+length], frames[start:start+length])
                            or not np.array_equal(short_times[offset:offset+length], raw_times[start:start+length])):
                        raise ValueError("compact bundle changed original admitted pixels or times")
                del short_frames, short_times
            shutil.copyfile(root/row["labels"],directory/"labels.json")
            if unique:
                pins[directory/"labels.json"] = _compact_signature(directory/"labels.json")
            rewritten = dict(row, episodes=episodes, source_episodes=row["episodes"],
                             source_member_sha256=source_hashes[row["id"]])
            if "packed_intervals" in rewritten:
                rewritten["source_packed_intervals"]=rewritten.pop("packed_intervals")
            for key, name in (("frames","frames.npy"),("pts","pts.npy"),("labels","labels.json")):
                source_bytes += (root/row[key]).stat().st_size
                rewritten[key] = str((directory/name).relative_to(dest))
            rewritten["member_sha256"] = {key:file_hash(dest/rewritten[key]) for key in ("frames","pts","labels")}
            if rewritten["member_sha256"]["labels"] != source_hashes[row["id"]]["labels"]:
                raise ValueError("compact bundle changed source labels")
            rows.append(rewritten)
        if any("skateboard" in row for row in rows):
            shutil.copyfile(root/"skateboards.json",dest/"skateboards.json")
            if unique:
                pins[dest/"skateboards.json"] = _compact_signature(dest/"skateboards.json")
                if (dest/"skateboards.json").read_bytes() != (root/"skateboards.json").read_bytes():
                    raise ValueError("compact copy catalogue changed")
        index = dest/"bundle.json"
        content = json.dumps(dict(data, compact_of=source_identity, recordings=rows),indent=2)
        index.write_text(content)
        if unique:
            pins[index] = _compact_signature(index)
            if index.read_bytes() != content.encode("utf-8"):
                raise ValueError("compact copy manifest changed")
            _check_compact_inputs(pins, (root, dest))
        identity, compact = load_bundle(index)
        if len(compact)!=len(records):
            raise ValueError("compact bundle changed recording membership")
        compact_bytes = sum(path.stat().st_size for path in dest.rglob("*") if path.is_file())
        if unique:
            _check_compact_inputs(pins, (root, dest))
        dest.rename(out)
    return dict(bundle=identity, compact_of=source_identity, recordings=len(rows),
                episodes=sum(len(row["episodes"]) for row in rows),
                source_bytes=source_bytes, compact_bytes=compact_bytes)


EXCLUDED_PATH = Path(__file__).with_name("excluded_recordings.json")


def excluded_recordings():
    """Recordings kept on file but never trained on, by ID, with their reasons."""
    data = json.loads(EXCLUDED_PATH.read_text())
    if data.get("schema") != "excluded-recordings-v1":
        raise ValueError("unknown excluded-recordings schema")
    rows = {r["id"]: r["reason"] for r in data["recordings"]}
    if len(rows) != len(data["recordings"]) or not all(rows.values()):
        raise ValueError("duplicate or unexplained excluded recording")
    return rows


def refuse_excluded(manifest):
    """Training must never see a recording the operator excluded."""
    data = json.loads(Path(manifest).read_text())
    found = sorted({r["id"] for r in data["recordings"]} & set(excluded_recordings()))
    if found:
        raise ValueError(f"bundle holds {len(found)} excluded recordings; rebuild it with combine: "
                         + ", ".join(found[:5]))


def without_excluded(records):
    """Loaded records minus the recordings the operator excluded, plus the IDs left out."""
    banned = excluded_recordings()
    return [r for r in records if r[0]["id"] not in banned], sorted(r[0]["id"] for r in records if r[0]["id"] in banned)


def combine_bundles(manifests, out, *, expected_digests=None, require_hardlinks=False, exclude=None):
    """Join one-recording admitted bundles into one multi-recording bundle.

    ``exclude`` maps recording IDs to reasons. Those recordings are left out
    and listed under ``excluded`` with their source bundle, so the result
    still records them without training on them.

    Every source is checked by ``load_bundle`` first. Members are hard-linked
    (copied across filesystems), so bytes, splits and episodes stay unchanged;
    each recording keeps the split its admission assigned. A space-bounded
    collector can prohibit fallback copies by requiring hard links.
    """
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    if expected_digests is not None and len(expected_digests) != len(manifests):
        raise ValueError("source digest count differs from manifest count")
    rows, catalogues, left_out = [], set(), []
    exclude = exclude or {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        dest = Path(staging)/"bundle"
        dest.mkdir()
        for ordinal, manifest in enumerate(manifests):
            manifest = Path(manifest).resolve()
            root = manifest.parent
            data = json.loads(manifest.read_text())
            if (root/"timed-test-exposure.json").exists():
                raise ValueError(f"source bundle already exposed its test split: {manifest}")
            source_identity, _ = load_bundle(manifest)
            if expected_digests is not None and source_identity != expected_digests[ordinal]:
                raise ValueError("input bundle differs from requested digest")
            if (root/"skateboards.json").exists():
                catalogues.add((root/"skateboards.json").read_bytes())
            for row in data["recordings"]:
                if row["id"] in exclude:
                    left_out.append(dict(id=row["id"], reason=exclude[row["id"]],
                                         split=row["split"], source_bundle=source_identity))
                    continue
                folder = dest/row["id"]
                if folder.exists():
                    raise ValueError(f"duplicate recording {row['id']}")
                folder.mkdir()
                moved = dict(row)
                for key in ("frames", "pts", "labels"):
                    source = root/row[key]
                    target = folder/source.name
                    if target.exists():
                        raise ValueError("recording members share a file name")
                    try:
                        os.link(source, target)
                    except OSError:
                        if require_hardlinks:
                            raise
                        shutil.copyfile(source, target)
                    moved[key] = f"{row['id']}/{source.name}"
                rows.append(moved)
        if len(catalogues) > 1:
            raise ValueError("source bundles disagree on the skateboard catalogue")
        if catalogues:
            (dest/"skateboards.json").write_bytes(catalogues.pop())
        if not rows:
            raise ValueError("every recording is excluded")
        if len({r["id"] for r in left_out}) != len(left_out):
            raise ValueError("duplicate excluded recording")
        payload = dict(schema=BUNDLE_SCHEMA, recordings=rows)
        if left_out:
            payload["excluded"] = left_out
        (dest/"bundle.json").write_text(json.dumps(payload, indent=2))
        identity, records = load_bundle(dest/"bundle.json")
        dest.rename(out)
    return dict(bundle=identity, recordings=len(records), excluded=len(left_out),
                episodes=sum(len(r[0]["episodes"]) for r in records))


def _verify_capture(folder):
    import sys
    ops=Path(__file__).resolve().parents[3]/"scripts"/"ops"
    if str(ops) not in sys.path:
        sys.path.insert(0,str(ops))
    from xr2_timed_paths.export_game_labels import verify_export
    return verify_export(folder)


def _saved_native_clock(folder):
    """Use the strict export decoder's integer timeline to size a later RGB decode."""
    path=folder/"native-clock.json"
    if not path.exists():
        return None  # Legacy exports still require the historical count pass.
    clock=json.loads(path.read_text())
    ticks=clock["pts"]
    scale=Fraction(clock["time_base"])
    size=tuple(clock[k] for k in ("width","height"))
    if (scale<=0 or len(ticks)<2 or any(type(t) is not int for t in ticks)
            or any(a>=b for a,b in zip(ticks,ticks[1:]))
            or any(type(n) is not int or n<=0 for n in size)):
        raise ValueError("invalid saved strict native timeline")
    times=[float(t*scale) for t in ticks]
    if json.loads((folder/"native_pts.json").read_text())!=times:
        raise ValueError("saved native PTS disagree with strict decoder clock")
    return ticks,scale,size


class _RecordedFrame:
    """One frame of the strict PyAV decode recorded by native_decode_cache."""
    __slots__=("pts","time_base","width","height","packed_rgb")

    def __init__(self,pts,time_base,width,height,packed_rgb):
        self.pts,self.time_base,self.width,self.height,self.packed_rgb=pts,time_base,width,height,packed_rgb


def _packing_frames(capture,video,native_clock,frame_transform):
    """Native frames for the RGB pass: the recorded decode when one exactly matches, else decode.

    The recorded values receive the same per-frame PTS, size and count checks
    against the strict export clock as a fresh decode.
    """
    from trueskate_ai.collection.native_video import native_frames
    if native_clock is not None and frame_transform==DIRECT_FRAME_TRANSFORM:
        from trueskate_ai.collection import native_decode_cache
        if native_decode_cache.root() is not None:
            recorded=native_decode_cache.read(capture,need=("pts","ticks","rgb"))
            if recorded is not None and Path(video).resolve()==(Path(capture)/"native.mp4").resolve():
                scale=Fraction(recorded.time_base)
                return ((t,_RecordedFrame(p,scale,recorded.width,recorded.height,rgb))
                        for t,p,rgb in zip(recorded.pts.tolist(),recorded.ticks.tolist(),recorded.rgb_rows()))
    return native_frames(video)


def pack(sources_manifest,out,*,selected_only=False,frame_transform=LEGACY_FRAME_TRANSFORM):
    """Strictly decode and validate every native frame, atomically publish RGB.

    Opt-in modern recordings may write RGB only at admitted episode indices.
    Full native timestamp and array shapes are preserved; unwritten positions
    are zero-filled filesystem holes, explicitly excluded by packed_intervals.
    The full native movie remains the review source.
    """
    from trueskate_ai.collection.native_video import native_frames
    transform=make_frame_transform(frame_transform)
    sources_manifest,out=Path(sources_manifest).resolve(),Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    sources=json.loads(sources_manifest.read_text())["recordings"]
    with tempfile.TemporaryDirectory(dir=out.parent) as staging_parent:
        dest=Path(staging_parent)/"bundle"
        dest.mkdir()
        recordings=[]
        for row in sources:
            name=row["id"]
            if not name or Path(name).name!=name or name in (".",".."):
                raise ValueError("unsafe recording id")
            src=sources_manifest.parent
            video=src/row["video"]
            labels=src/row["labels"]
            if any((p.parent/m).exists() or p.with_suffix(m).exists() for p in (labels,video) for m in MARKERS):
                raise ValueError("contaminated timed source recording")
            payload=validate_labels(json.loads(labels.read_text()))
            source=payload["source"]
            clock=src/row["clock_evidence"]
            for path,key in ((video,"video_sha256"),(src/row["receipts"],"receipts_sha256"),(clock,"clock_evidence_sha256")):
                if source.get(key)!=file_hash(path):
                    raise ValueError("timed label and capture evidence identity mismatch: "+key)
            proof=json.loads(clock.read_text())
            if (proof.get("schema")!="pico-independent-video-clock-v1" or proof.get("status")!="passed"
                    or any(proof.get(key)!=source[key] for key in ("video_sha256","receipts_sha256"))):
                raise ValueError("clock evidence does not qualify this native recording")
            if not (labels.resolve()==(clock.parent/"labels.json").resolve() and
                    clock.resolve()==(clock.parent/"clock-evidence.json").resolve()):
                raise ValueError("capture folder does not own the clock evidence and labels")
            _verify_capture(clock.parent)
            folder=dest/name;folder.mkdir()
            # Current export already performed a full strict native decode. In
            # the RGB pass independently match *every* frame's rational timestamp
            # and size to it, and retain the PyAV PTS as before. Legacy exports
            # without that timeline keep the original two-decoder-pass check.
            native_clock=_saved_native_clock(clock.parent)
            if native_clock is None:
                if selected_only:
                    raise ValueError("selected-only packing requires a verified strict native clock")
                times=np.array([t for t,_ in native_frames(video)])
            else:
                ticks,scale,size=native_clock
                times=np.empty(len(ticks),dtype=float)
            selected=None
            validate_episode_spans(row,len(times))
            if selected_only:
                intervals=_validate_packed_intervals(
                    episode_union(row["episodes"],merge_adjacent=True) if episode_selection(row) else row["episodes"],len(times))
                if row.get("recut_frame_intervals"):
                    extra = _validate_packed_intervals(row["recut_frame_intervals"], len(times))
                    intervals = episode_union([*intervals, *extra], merge_adjacent=True)
                selected=np.zeros(len(times),dtype=bool)
                for start,length in intervals:
                    selected[start:start+length]=True
            frames=np.lib.format.open_memmap(folder/"frames.npy",mode="w+",dtype=np.uint8,
                                            shape=(len(times),*FRAME_SHAPE))
            count=0
            for i,(t,f) in enumerate(_packing_frames(clock.parent,video,native_clock,frame_transform)):
                if i>=len(times):
                    raise ValueError("native decode exceeds expected frame count")
                if native_clock is None:
                    if t!=times[i]:
                        raise ValueError("native decoder PTS changed on second pass")
                else:
                    if (f.pts is None or f.time_base is None or f.pts*f.time_base!=ticks[i]*scale
                            or (f.width,f.height)!=size):
                        raise ValueError("native decoder PTS or size disagrees with strict export clock")
                    times[i]=t
                # Even outside selected windows, decode and independently
                # compare actual PTS/size above; only expensive RGB conversion
                # and pixel writes are skipped.
                if selected is None or selected[i]:
                    frames[i]=f.packed_rgb if isinstance(f,_RecordedFrame) else transform(f)
                count+=1
            if count!=len(frames):
                raise ValueError("incomplete native decode")
            frames.flush();del frames
            np.save(folder/"pts.npy",times)
            (folder/"labels.json").write_bytes(labels.read_bytes())
            records={k:row[k] for k in ("id","group","split","park","episodes")} | condition(row)
            if episode_selection(row):records['episode_selection']=row['episode_selection']
            if selected_only:
                records["packed_intervals"]=intervals
            if frame_transform!=LEGACY_FRAME_TRANSFORM:
                records["frame_transform"]=frame_transform
            recordings.append(dict(**records,frames=f"{name}/frames.npy",pts=f"{name}/pts.npy",labels=f"{name}/labels.json"))
        if any("skateboard" in row for row in recordings):
            (dest/"skateboards.json").write_bytes(CATALOGUE.read_bytes())
        manifest=dest/"bundle.json"
        manifest.write_text(json.dumps(dict(schema=BUNDLE_SCHEMA,recordings=recordings),indent=2))
        identity,_=load_bundle(manifest)
        dest.rename(out)
    return identity


def query_grid(first_us,last_us):
    return np.arange(-(-int(first_us)//STEP_US)*STEP_US, int(last_us)-STEP_US+2, STEP_US, dtype=np.int64)


def _supported_episode(t,labels,a,n):
    pts=t[a:a+n]
    if len(pts)!=n or not any(lo<=pts[0] and pts[-1]<=hi for lo,hi in labels["valid_intervals_us"]):
        return False
    if np.diff(pts).min()<=0 or np.diff(pts).max()>50_000:
        return False
    if any(lo<=pts[-1] and hi>=pts[0] for lo,hi in labels["source"].get("calibration_intervals_us",[])):
        return False
    q=query_grid(pts[0],pts[-1])
    if not len(q):
        return False
    start,end=int(q[0]),int(q[-1])+STEP_US
    events=[c for c in labels["contacts"] if c["up_us"]>=pts[0] and c["down_us"]<=pts[-1]]
    return bool(events) and all(start<=c["down_us"]<c["up_us"]<end for c in events)


def oracle_episode(t,labels,a,n):
    """Check representability at actual event times, independently of video alignment quality."""
    from .timed_teacher import decode
    from .timed_training import score_episode
    if not _supported_episode(t,labels,a,n):
        return False
    q=query_grid(t[a],t[a+n-1])
    target=query_targets(labels,q)
    for key in ("level","edges","moves"):
        target[key]=np.where(target[key],12.,-12.)
    restored=decode(target,q,path="moves")
    counts,errs,_=score_episode(labels,restored,int(q[0]),int(q[-1])+STEP_US)
    return bool(counts[0] and counts[0]==counts[1]==counts[2] and
                all(on<=1 and off<=1 and xy<1e-6 for on,off,xy in errs))


def _episode_solver(pts_seconds,labels,admit=None):
    """Shared exact oracle cache across alternative finite quota requests.

    admit(t_us,labels,start,length) optionally adds a stricter per-span rule.
    """
    from functools import lru_cache
    from itertools import permutations
    validate_labels(labels)
    pts=np.asarray(pts_seconds,float)
    if pts.ndim!=1 or len(pts)<2 or not np.isfinite(pts).all() or np.any(np.diff(pts)<=0):
        raise ValueError("invalid native timestamps for episode selection")
    t=np.rint(pts*1e6).astype(np.int64)
    cache={}
    def first_episode(n,first):
        for a in range(first,len(t)-n+1):
            key=(a,n)
            if key not in cache:
                cache[key]=(admit is None or admit(t,labels,a,n)) and oracle_episode(t,labels,a,n)
            if cache[key]:
                return a,n
        return None

    lengths=(600,300,120)
    @lru_cache(None)
    def best(counts):
        if not any(counts):
            return ()
        candidates=[]
        for i,n in enumerate(lengths):
            if not counts[i]:continue
            previous=list(counts);previous[i]-=1
            prefix=best(tuple(previous))
            if prefix is None:continue
            first=sum(prefix[-1]) if prefix else 0
            episode=first_episode(n,first)
            if episode is not None:candidates.append(prefix+(episode,))
        # Earliest feasible ending dominates any later ending for remaining
        # clips of this multiset.
        return min(candidates,key=lambda x:sum(x[-1])) if candidates else None

    def select(quotas):
        if not quotas or any(n not in lengths or type(k) is not int or k<0 for n,k in quotas.items()):
            raise ValueError("invalid timed episode quotas")
        requested=[n for n,k in sorted(quotas.items(),reverse=True) for _ in range(k)]
        if not requested:return []
        if sum(requested)>len(pts):
            raise ValueError("too few native frames for nonoverlapping episode quotas")
        # Preserve the original <=3 preference/order, especially exact
        # historical smoke receipts. Four or more use the exact count DP.
        if len(requested)<=3:
            for order in dict.fromkeys(permutations(requested)):
                first=0;picked=[]
                for n in order:
                    episode=first_episode(n,first)
                    if episode is None:break
                    a,n=episode;picked.append([a,n]);first=a+n
                if len(picked)==len(order):return picked
        else:
            picked=best(tuple(quotas.get(n,0) for n in lengths))
            if picked is not None:return [list(ep) for ep in picked]
        raise ValueError("source cannot supply all requested complete, independently timed episodes")
    return select


def select_episodes(pts_seconds,labels,quotas,*,admit=None):
    """Choose nonoverlapping complete lessons, including repeated clip lengths."""
    return _episode_solver(pts_seconds,labels,admit)(quotas)


def select_episode_options(pts_seconds,labels,options,*,admit=None):
    """First exact feasible quota option, sharing unchanged per-episode checks."""
    select=_episode_solver(pts_seconds,labels,admit)
    for quotas in options:
        try:return select(quotas)
        except ValueError as exc:
            if 'cannot supply all requested' not in str(exc) and 'too few native frames' not in str(exc):raise
    return []


def select_overlapping_episodes(pts_seconds,labels,selection,cap,*,admit=None):
    """Unique grid-aligned complete native spans; same existing oracle per span."""
    checked=episode_selection({'episode_selection':selection})
    if type(cap) is not int or cap<=0:raise ValueError('positive explicit overlap quota required')
    validate_labels(labels)
    pts=np.asarray(pts_seconds,float)
    if pts.ndim!=1 or len(pts)<2 or not np.isfinite(pts).all() or np.any(np.diff(pts)<=0):
        raise ValueError('invalid native timestamps for overlap episode selection')
    t=np.rint(pts*1e6).astype(np.int64)
    stride=checked['stride_frames']
    candidates={}
    for n in (600,300,120):
        starts=[];a=0
        # Earliest genuine complete window, then at least the requested
        # separation. Invalid boundaries advance by one native frame rather
        # than discarding legitimate clips due to arbitrary movie-start phase.
        while a+n<=len(t):
            if (admit is None or admit(t,labels,a,n)) and oracle_episode(t,labels,a,n):
                starts.append(a);a+=stride
            else:a+=1
        candidates[n]=starts
    # Spread selected examples through native time within each length, and
    # distribute the finite count across all lengths that truly qualify.
    counts=dict.fromkeys(candidates,0);remaining=min(cap,sum(map(len,candidates.values())))
    while remaining:
        for n,starts in candidates.items():
            if remaining and counts[n]<len(starts):counts[n]+=1;remaining-=1
    chosen=[]
    for n,starts in candidates.items():
        count=counts[n]
        if count:
            indices=([len(starts)//2] if count==1 else np.linspace(0,len(starts)-1,count,dtype=int))
            chosen.extend([starts[i],n] for i in indices)
    result=sorted(chosen)
    if result:validate_episode_spans(dict(episodes=result,episode_selection=selection),len(t))
    return result


def choose_overlap_profile(pts_seconds,labels,cap,strides=OVERLAP_STRIDES,*,admit=None):
    """Use widest eligible stride fulfilling quota; otherwise maximize valid yield."""
    if not strides or any(s not in OVERLAP_STRIDES for s in strides) or list(strides)!=sorted(set(strides),reverse=True):
        raise ValueError('invalid descending native overlap stride policy')
    best=([],None)
    for stride in strides:
        selection=dict(profile=OVERLAP_PROFILE,stride_frames=stride)
        episodes=select_overlapping_episodes(pts_seconds,labels,selection,cap,admit=admit)
        if len(episodes)>len(best[0]):best=(episodes,selection)
        if len(episodes)==cap:return episodes,selection
    return best


class TimedWindows(Dataset):
    """Disjoint episode membership; longer episodes contribute contiguous 120-frame losses."""
    def __init__(self, records, split, *, unique_epoch=None, seed=0):
        if unique_epoch is not None and (split != "train" or unique_epoch < 1):
            raise ValueError("rotating unique windows require a positive training epoch")
        self.windows = []
        for row, frames, times, labels in records:
            if row["split"] != split:
                continue
            regions = (row["episodes"] if split == "train" and unique_epoch is None
                       else evaluation_episodes(row))
            for start, length in regions:
                end = start + length
                first_length = WINDOW
                if unique_epoch is not None:
                    # Never bridge disjoint spans which became neighbours after compaction.
                    # A stable recording phase rotates by a coprime stride across epochs.
                    key = f"{seed}/{row['id']}/{start}".encode()
                    phase = int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
                    first_length = 1 + (phase + 47 * unique_epoch) % WINDOW
                n = start
                while n < end:
                    stop = min(n + (first_length if n == start else WINDOW), end)
                    core_end = times[stop] if stop < end else times[end - 1] + 1
                    last = times[end - 1]
                    # Very short shifted tails may contain no complete 2-ms query.
                    first_q = -(-int(times[n]) // STEP_US) * STEP_US
                    if first_q < core_end and first_q + STEP_US - 1 <= last:
                        self.windows.append((row, frames, times, labels, max(start, n-7),
                                             min(end, stop+7), times[n], core_end, last))
                    n = stop

    def __len__(self):
        return len(self.windows)

    def __getitem__(self,i):
        row,frames,t,labels,a,b,start,stop,last = self.windows[i]
        q = query_grid(start, min(last, stop + STEP_US - 2))
        target = query_targets(labels,q)
        return dict(video=torch.from_numpy(np.array(frames[a:b])).permute(0,3,1,2),
                    frame_s=torch.from_numpy((t[a:b]-t[a]).astype(np.float32)/1e6),
                    query_s=torch.from_numpy((q-t[a]).astype(np.float32)/1e6),
                    **{k:torch.from_numpy(v) for k,v in target.items()})
