"""Model 1 training clips cut from Pico-played recordings.

Each labelled recording (``<segment>.labels.npz`` from label_pico_recordings.py) holds
the touch state every frame shows. A clip is 120 consecutive frames with one to four
first-finger gestures, no finger down in its first and last five frames, and the second
finger never down (operator decision: single-finger only for now). Clips give the same
per-frame targets and scoring rows as the trick dataset, so the trick model, loss and
scorer train on them unchanged. A whole recording is one split, so overlapping clips
never cross splits.

Frames are decoded once per recording at the model's input size and stored compressed
(``.npz``); ``expand`` writes them out as ``.npy`` on the training machine, where the
dataset memory-maps them, so it never holds every clip in RAM.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import zlib

import numpy as np
import torch
from torch.utils.data import Dataset

from trueskate_ai.model1.trick.contract import FRAME_COUNT, MAX_GESTURES
from trueskate_ai.model1.trick.dataset import EVENT_SIGMA_S, IMAGE_HEIGHT, IMAGE_WIDTH, SPLITS, MARKERS

KIND = "pico-model1-bundle"
VERSION = 4
from trueskate_ai.collection.pico_trajectory import VERSION as TRAJECTORY, SAMPLER, METHOD
from trueskate_ai.collection import pico_timing as timing
EDGE = 5                  # frames clear of any touch at both ends of a clip
MAX_FRAME_GAP_S = .05     # the trick contract's longest allowed frame gap
FAMILY = "random"         # scorer strata label; Pico gestures are not trick families


def split_for(recording: str) -> str:
    """A fixed split per recording name: crc32 mod 7, 1–5 train, 6 validation, 0 test."""
    rest = zlib.crc32(recording.encode()) % 7
    return "validation" if rest == 6 else "test" if rest == 0 else "train"


def runs(contact) -> list[tuple[int, int]]:
    """(first, last) frame of every run of touching frames."""
    edges = np.diff(np.concatenate([[0], np.asarray(contact, int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


def clip_starts(states, video_s, *, stride=60, contacts=None, frame_count=FRAME_COUNT) -> list[int]:
    """First frame of every admissible clip, trying a start every `stride` frames and,
    after a rejection, every frame until one passes or the next stride point is reached."""
    states, video_s = np.asarray(states), np.asarray(video_s, float)
    validate_states(states, video_s)
    if stride <= 0 or frame_count not in (120, 300, 600):
        raise ValueError('expected positive stride and a supported clip length')
    if contacts is not None: contacts = validate_contacts(contacts)
    first, second = states[:, 0, 0] > 0, states[:, 1, 0] > 0
    starts, start = [], 0
    while start + frame_count <= len(video_s):
        window = slice(start, start + frame_count)
        contact, times = first[window], video_s[window]
        gaps = np.diff(times)
        ok = (not second[window].any() and not contact[:EDGE].any() and not contact[-EDGE:].any()
              and 0 < len(runs(contact)) <= (MAX_GESTURES if frame_count == FRAME_COUNT else frame_count) and gaps.min() > 0 and gaps.max() <= MAX_FRAME_GAP_S)
        if ok and contacts is not None:
            events = contacts[(contacts[:, 1] <= times[-1]) & (contacts[:, 2] > times[0])]
            ok = not np.any(events[:, 0] == 1)
            first_events = events[events[:, 0] == 0]
            # Each source event must survive sampling as its own complete gesture.
            ok = ok and len(first_events) == len(runs(contact))
            for _, down, up in first_events:
                ok = ok and times[EDGE-1] < down and up <= times[-EDGE]
                ok = ok and bool(np.any((times >= down) & (times < up)))
        if ok:
            starts.append(start)
            start += stride
        else:
            start += 1
    return starts


def clip_meta(states, video_s, start: int, *, recording: str, source=None, frame_count=FRAME_COUNT) -> dict:
    """Complete source paths for corrected data; sampled paths for legacy inspection only."""
    window = slice(start, start + frame_count)
    times = np.asarray(video_s[window], float) - float(video_s[start])
    contact, xy = np.asarray(states[window, 0, 0]) > 0, np.asarray(states[window, 0, 1:], float)
    strokes = []
    for a, b in runs(contact):
        ms = (times[a:b + 1] - times[a]) * 1000
        if b == a:   # a one-frame tap still needs a duration for the scorer's path
            ms = np.array([0., 1000 / 60])
            points = np.repeat(xy[a:a + 1], 2, axis=0)
        else:
            points = xy[a:b + 1]
        strokes.append(dict(family=FAMILY, onset_s=float(times[a]), release_s=float(times[b]),
                            times_ms=ms.tolist(), command_points=points.tolist()))
    if source is not None:
        kt, ks, contacts = source
        strokes = []
        for finger, down, up in contacts:
            if finger or up <= video_s[start] or down > video_s[start+frame_count-1]:
                continue
            if down < video_s[start] or up > video_s[start+frame_count-1]:
                raise ValueError('incomplete source gesture in clip')
            active = (kt >= down-0.0005) & (kt < up) & (ks[:,0,0] == 1)
            points = ks[active,0,1:]
            if not len(points): raise ValueError('missing source gesture knots')
            ts = np.clip(kt[active],down,up)
            ts[0] = down
            ts = np.r_[ts,up]; points = np.vstack([points,points[-1]])
            strokes.append(dict(family=FAMILY,onset_s=float(down-video_s[start]),
                release_s=float(up-video_s[start]),times_ms=((ts-down)*1000).tolist(),
                command_points=points.tolist()))
    return dict(recording=recording, start=int(start), frame_times_s=times.tolist(), strokes=strokes,
                **({'target_version':'complete-source-v1'} if source is not None else {}))


def targets(meta: dict, states) -> dict:
    """The trick dataset's per-frame targets for one clip (states: that clip's 120 frames)."""
    times = np.asarray(meta["frame_times_s"], float)
    frame_count = len(times)
    contact = (np.asarray(states)[:, 0, 0] > 0).astype(np.float32)
    xy = np.asarray(states)[:, 0, 1:] * contact[:, None]
    down, up = np.zeros(frame_count), np.zeros(frame_count)
    for row in meta["strokes"]:
        down = np.maximum(down, np.exp(-.5 * ((times - row["onset_s"]) / EVENT_SIGMA_S) ** 2))
        up = np.maximum(up, np.exp(-.5 * ((times - row["release_s"]) / EVENT_SIGMA_S) ** 2))
    extra = {}
    if meta.get('target_version') == 'complete-source-v1':
        endpoints = np.zeros((frame_count,4),np.float32)
        endpoint_mask = np.zeros((frame_count,2),bool)
        for row in meta['strokes']:
            a = int(np.searchsorted(times,row['onset_s']))
            b = int(np.searchsorted(times,row['release_s'],side='left'))-1
            endpoints[a,:2] = row['command_points'][0]
            endpoints[b,2:] = row['command_points'][-1]
            endpoint_mask[a,0] = endpoint_mask[b,1] = True
        extra = dict(endpoints=endpoints, endpoint_mask=endpoint_mask)
    return dict(**extra, times=times.astype(np.float32), contact=contact, down=down.astype(np.float32),
                up=up.astype(np.float32), xy=xy.astype(np.float32), mask=contact.astype(bool),
                count=np.int64(len(meta["strokes"])))


def validate_states(states, video_s):
    states, times = np.asarray(states), np.asarray(video_s)
    if (times.ndim != 1 or len(times) < 2 or states.shape != (len(times),2,3)
            or not np.isfinite(states).all() or not np.isfinite(times).all()
            or np.any(np.diff(times)<=0) or not np.isin(states[:,:,0],[0,1]).all()
            or np.any(states[:,:,1:]<0) or np.any(states[:,:,1:]>1)):
        raise ValueError('invalid normalized states or frame timestamps')


def validate_contacts(contacts):
    c = np.asarray(contacts, float)
    if (c.ndim != 2 or c.shape[1] != 3 or not np.isfinite(c).all()
            or not np.isin(c[:,0],[0,1]).all() or np.any(c[:,2]<=c[:,1])):
        raise ValueError('invalid source contacts')
    for f in (0,1):
        rows = c[c[:,0]==f]
        if len(rows)>1 and np.any(rows[1:,1] < rows[:-1,2]):
            raise ValueError('unordered/overlapping source contacts')
    return c


def read_labels(path):
    with np.load(path, allow_pickle=False) as d:
        expected = dict(target_version='complete-source-v1', decoder_version='pico-path-v1', trajectory_version=TRAJECTORY, sampler_version=SAMPLER, alignment_method=METHOD, alignment_version=timing.VERSION)
        if any(k not in d or str(d[k]) != v for k,v in expected.items()):
            raise ValueError('unversioned or incompatible legacy labels')
        for k in ('source_identity','source_video_identity'):
            if k not in d or len(str(d[k])) != 64 or any(c not in '0123456789abcdef' for c in str(d[k])):
                raise ValueError('missing source identity')
        states, times, contacts = d['states'], d['video_s'], d['contacts']
        validate_states(states, times); validate_contacts(contacts)
        validate_states(d["knot_states"], d["knot_video_s"])
        validate_mapping(d)
        source_labels(path)
        return states, times, contacts, {k:str(d[k]) for k in (*expected,'source_identity','source_video_identity')}


def validate_mapping(d):
    mapping = json.loads(str(d['alignment_json']))
    if mapping.get('alignment_version') != timing.VERSION or not mapping.get('ok'):
        raise ValueError('unsupported timing mapping')
    regions = mapping['regions']
    if not 1 <= len(regions) <= 2 or [r['id'] for r in regions] != list(range(len(regions))):
        raise ValueError('invalid timing regions')
    drift = mapping['drift']
    if not np.isfinite(drift) or 1+drift <= 0: raise ValueError('invalid timing drift')
    for i,r in enumerate(regions):
        bounds=[r[k] for k in ('board_start_s','board_end_s','video_start_s','video_end_s','offset_s')]
        e=r['empirical_error']
        if (not np.isfinite(bounds).all() or bounds[0]>=bounds[1] or bounds[2]>=bounds[3]
                or len(set(r['anchor_gestures']))<4 or e['gestures']!=len(set(r['anchor_gestures']))
                or e['observations']<3*e['gestures'] or not 0<=e['p90_s']<=e['max_s']
                or not np.isfinite(e['max_s'])
                or not np.allclose(np.array(bounds[:2])*(1+drift)+bounds[4],bounds[2:4],rtol=0,atol=1e-9)):
            raise ValueError('invalid timing region evidence')
        if i and (regions[i-1]['board_end_s']>=bounds[0] or regions[i-1]['video_end_s']>=bounds[2]):
            raise ValueError('nonmonotonic timing regions')
    validate_states(d['source_states'],d['source_board_s']);validate_contacts(d['source_contacts'])
    # Reconstruct every derived field from the retained source/mapping. Masks cannot
    # be changed independently to smuggle unsupported frames into training.
    expected=timing.mapped_payload(d['source_board_s'],d['source_states'],d['source_contacts'],d['video_s'],mapping)
    for key in ('states','frame_valid','frame_region','knot_video_s','knot_states','knot_region','contacts','excluded_contacts'):
        if key not in d or d[key].shape!=np.asarray(expected[key]).shape or not np.array_equal(d[key],expected[key]):
            raise ValueError('timing mapping-derived contents changed: '+key)
    spatial=json.loads(str(d['spatial_evidence_json']))
    if spatial:
        if spatial.get('source_video_identity')!=str(d['source_video_identity']):
            raise ValueError('independent evidence video identity mismatch')
        for row in spatial.get('measurements',[]):
            frame=row['frame'];region=row['region']
            if (type(frame) is not int or frame<0 or frame>=len(d['video_s']) or region not in range(len(regions))
                    or not np.isclose(row['video_s'],d['video_s'][frame],rtol=0,atol=1e-6)
                    or not regions[region]['video_start_s']<=row['video_s']<=regions[region]['video_end_s']):
                raise ValueError('independent evidence frame outside timing support')
    return mapping


def source_labels(path):
    with np.load(path,allow_pickle=False) as d:
        source = (d['knot_video_s'], d['knot_states'], d['contacts'])
        evidence = dict(mapping=json.loads(str(d['alignment_json'])),
                        spatial=json.loads(str(d['spatial_evidence_json'])),
                        frame_valid=d['frame_valid'], frame_region=d['frame_region'])
    return source, evidence


def region_error(evidence, region_id):
    region=evidence['mapping']['regions'][region_id]
    spatial=evidence['spatial']
    if not spatial or spatial.get('method')!='independent-native-edge-v1': return None
    rows=[r for r in spatial.get('measurements',[]) if r['region']==region_id]
    if len(rows)<3 or len(set(r['gesture'] for r in rows))<2: return None
    anchors={g for q in evidence['mapping']['regions'] for g in q['anchor_gestures']}
    if any(r['gesture'] in anchors for r in rows): return None
    values=np.array([[r['spatial_error_normalized'],r['timing_error_s'],r['speed_normalized_s']] for r in rows])
    if not np.isfinite(values).all() or (values<0).any(): return None
    return dict(timing_s=max(region['empirical_error']['max_s'],float(values[:,1].max())),
                spatial=float(values[:,0].max()), speed_limit=float(values[:,2].max()))


def clip_quality(meta, states, uncertainty):
    """Separate clock uncertainty and irrecoverable frame reduction from admission."""
    from .pico_decoder import decode
    target = targets(meta,states)
    logits = lambda p: np.log(np.clip(p,1e-7,1-1e-7)/np.clip(1-p,1e-7,1))
    guesses = decode(target['xy'],logits(target['contact']),logits(target['down']),
                     logits(target['up']),np.array(meta['frame_times_s']),target['endpoints'])
    if len(guesses)!=len(meta['strokes']): return 'source gesture count lost'
    for row,guess in zip(meta['strokes'],guesses):
        t=np.array(row['times_ms'])/1000; xy=np.array(row['command_points'])
        speed=np.linalg.norm(np.diff(xy,axis=0),axis=1)/np.diff(t)
        if isinstance(uncertainty,dict):
            if speed.max(initial=0)>uncertainty['speed_limit']: return 'speed exceeds independent spatial evidence'
            error=speed.max(initial=0)*uncertainty['timing_s']+uncertainty['spatial']
        else: error=speed.max(initial=0)*uncertainty
        if error>.02: return 'timing uncertainty exceeds 2% position'
        at=np.unique(np.r_[t,np.array(guess['times_ms'])/1000])
        expected=np.column_stack([np.interp(at,t,xy[:,axis]) for axis in (0,1)])
        actual=np.column_stack([np.interp(at,np.array(guess['times_ms'])/1000,
                                   np.array(guess['points'])[:,axis]) for axis in (0,1)])
        if np.linalg.norm(expected-actual,axis=1).max()>.02: return 'frame reduction loses source path'
        if max(abs(guess['onset_s']-row['onset_s']),abs(guess['release_s']-row['release_s']))>.001:
            return 'source event recovery exceeds 1ms'
    return None


def admitted_starts(states,times,contacts,source,uncertainty,*,stride=60, frame_count=FRAME_COUNT):
    starts=clip_starts(states,times,contacts=contacts,stride=stride,frame_count=frame_count)
    accepted,rejected=[],[]
    for start in starts:
        error=uncertainty
        if isinstance(uncertainty,dict):
            window=slice(start,start+frame_count)
            ids=uncertainty['frame_region'][window]
            if not uncertainty['frame_valid'][window].all() or len(set(ids))!=1 or ids[0]<0:
                rejected.append(dict(start=start,reason='unsupported timing region or crossing contact'))
                continue
            error=region_error(uncertainty,int(ids[0]))
            if error is None:
                rejected.append(dict(start=start,reason='missing independent spatial/timing evidence'))
                continue
        meta=clip_meta(states,times,start,recording='admission',source=source,frame_count=frame_count)
        reason=clip_quality(meta,states[start:start+frame_count],error)
        if reason: rejected.append(dict(start=start,reason=reason))
        else: accepted.append(start)
    return accepted,rejected


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def frame_hash(path, *, width=IMAGE_WIDTH, height=IMAGE_HEIGHT):
    path = Path(path)
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as d: frames = d['frames']
    else: frames = np.load(path, mmap_mode='r', allow_pickle=False)
    if frames.ndim != 4 or frames.shape[1:] != (height,width,3) or frames.dtype != np.uint8:
        raise ValueError('invalid decoded frame dimensions or dtype')
    digest = hashlib.sha256(str((frames.shape,frames.dtype.str)).encode())
    for row in frames: digest.update(np.ascontiguousarray(row).tobytes())
    return digest.hexdigest(), len(frames)


def validate_bundle(bundle):
    bundle = Path(bundle)
    index = json.loads((bundle/'bundle.json').read_text())
    if index.get('kind') != KIND or index.get('version') != VERSION:
        raise ValueError('corrected versioned Pico bundle required; legacy is inspection-only')
    width, height = index.get('image_width'), index.get('image_height')
    if ((width, height) not in ((IMAGE_WIDTH, IMAGE_HEIGHT), (128, 288))
            or type(index.get('stride')) is not int or index['stride'] <= 0):
        raise ValueError('invalid bundle dimensions or stride')
    if any((bundle/m).exists() for m in MARKERS): raise ValueError('bundle contamination marker')
    seen, identities = set(), set()
    for entry in index['recordings']:
        if entry['recording'] in seen or entry['split'] not in SPLITS:
            raise ValueError('duplicate recording or invalid split')
        seen.add(entry['recording'])
        for key in ('frames','labels'):
            if not (bundle/entry[key]).resolve().is_relative_to(bundle.resolve()):
                raise ValueError('bundle path escapes root')
        label = bundle/entry['labels']
        if any((label.parent/m).exists() or label.with_suffix(m).exists() for m in MARKERS):
            raise ValueError('label contamination marker')
        states, times, contacts, provenance = read_labels(label)
        identity = provenance['source_video_identity']
        if identity in identities: raise ValueError('duplicate source recording')
        identities.add(identity)
        if provenance != entry['provenance'] or file_hash(label) != entry['labels_sha256']:
            raise ValueError('changed label contents/provenance')
        frames = bundle/entry['frames']
        if not frames.exists(): frames = frames.with_suffix('.npy')
        digest, count = frame_hash(frames, width=width, height=height)
        expected = sum(length for _, length in entry['episodes']) if entry.get('packed_frames') else len(times)
        if digest != entry['frames_sha256'] or count != expected:
            raise ValueError('changed frames or decoded frame-count mismatch')
        source,uncertainty = source_labels(label)
        if 'episodes' in entry:
            if entry['split'] != split_for(entry['recording']):
                raise ValueError('wrong episode recording split')
            end = 0
            for start, length in entry['episodes']:
                if type(start) is not int or type(length) is not int or start < end:
                    raise ValueError('invalid or overlapping episodes')
                if length not in (120, 300, 600):
                    raise ValueError('unsupported episode length')
                if start + length > len(times):
                    raise ValueError('episode exceeds recording')
                window = slice(start, start + length)
                evidence = dict(uncertainty, frame_valid=uncertainty["frame_valid"][window],
                                frame_region=uncertainty["frame_region"][window])
                admitted, _ = admitted_starts(states[window], times[window], contacts, source, evidence,
                                              stride=1, frame_count=length)
                if admitted != [0]:
                    raise ValueError('episode admission changed')
                end = start + length
        else:
            admitted,_ = admitted_starts(states,times,contacts,source,uncertainty,stride=index['stride'])
            if entry['starts'] != admitted: raise ValueError('clip admission changed')
    if 'remaining' in index:
        from collections import Counter
        actual = Counter(length for entry in index['recordings'] for _, length in entry['episodes'])
        quota = {120: 333, 300: 334, 600: 333}
        remaining = {int(k): v for k, v in index['remaining'].items()}
        if remaining != {k: v - actual[k] for k, v in quota.items()} or min(remaining.values()) < 0:
            raise ValueError('episode quota disagrees with contents')
    return index


def bundle_hash(bundle: Path) -> str:
    """Verify contents before using the manifest as upload/checkpoint identity."""
    validate_bundle(bundle)
    return file_hash(Path(bundle)/'bundle.json')


def expand(bundle: Path, dest: Path) -> Path:
    """Copy a stored bundle (frames as compressed ``.npz``) to `dest` with every frames file
    expanded to a ``.npy`` the dataset can memory-map. bundle.json is copied unchanged, so
    the bundle hash stays the stored one; the dataset swaps the suffix."""
    bundle, dest = Path(bundle), Path(dest)
    validate_bundle(bundle)
    (dest / "frames").mkdir(parents=True, exist_ok=True)
    shutil.copytree(bundle / "labels", dest / "labels", dirs_exist_ok=True)
    index = json.loads((bundle / "bundle.json").read_text())
    needed = sum(sum(n for _, n in e["episodes"]) * index["image_width"] * index["image_height"] * 3 + 256
                 for e in index["recordings"] if e.get("packed_frames"))
    if needed > shutil.disk_usage(dest).free:
        raise OSError("insufficient disk to expand selected RGB frames")
    for entry in index["recordings"]:
        target = dest / Path(entry["frames"]).with_suffix(".npy")
        if not target.exists():
            temporary = target.with_suffix(".partial")
            with np.load(bundle / entry["frames"]) as data, temporary.open("wb") as stream:
                np.save(stream, data["frames"])
            temporary.replace(target)
    shutil.copyfile(bundle / "bundle.json", dest / "bundle.json")
    validate_bundle(dest)
    return dest


class PicoClipDataset(Dataset):
    """One split of an expanded Pico bundle: ``bundle.json`` lists recordings, each with a
    frames ``.npy`` ([frames, H, W, 3] uint8), a labels ``.npz`` and its clip starts."""

    target_version = 'complete-source-v1'

    def __init__(self, bundle: Path, split: str, *, limit=None):
        bundle = Path(bundle)
        index = validate_bundle(bundle)
        if index.get("kind") != KIND or split not in SPLITS:
            raise ValueError("a Pico Model 1 bundle and a known split are required")
        self.variable = any("episodes" in entry for entry in index["recordings"])
        self.split, self.rows, self.meta, self._where = split, [], [], []
        self._frames, self._states = [], []
        for entry in index["recordings"]:
            if entry["split"] != split:
                continue
            frames = np.load(bundle / Path(entry["frames"]).with_suffix(".npy"), mmap_mode="r")
            with np.load(bundle / entry["labels"]) as data:
                states, video_s = data["states"], data["video_s"]
                source = (data["knot_video_s"], data["knot_states"], data["contacts"])
            expected = sum(n for _, n in entry["episodes"]) if entry.get("packed_frames") else len(video_s)
            if (frames.shape[1:] != (index["image_height"], index["image_width"], 3)
                    or len(frames) != expected or frames.dtype != np.uint8):
                raise ValueError(f"{entry['recording']}: frames do not match the labels")
            slot = len(self._frames)
            self._frames.append(frames)
            self._states.append(states)
            episodes = entry.get("episodes")
            if episodes is None:
                episodes = [(start, FRAME_COUNT) for start in entry["starts"]]
            offset = 0
            for start, length in episodes:
                self.rows.append(dict(id=f"{entry['recording']}/{start:05d}", device="XR2",
                                      recording=entry["recording"], run=int(start)))
                self.meta.append(clip_meta(states, video_s, start, recording=entry["recording"], source=source, frame_count=length))
                self._where.append((slot, start, length, offset if entry.get("packed_frames") else start))
                offset += length
        if limit is not None:
            self.rows, self.meta, self._where = self.rows[:limit], self.meta[:limit], self._where[:limit]
        if not self.rows:
            raise ValueError("empty partition")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        slot, start, length, offset = self._where[index]
        window = slice(start, start + length)
        video = np.array(self._frames[slot][offset:offset + length])
        label = targets(self.meta[index], self._states[slot][window])
        return dict(video=torch.from_numpy(video).permute(0, 3, 1, 2),
                    **{k: torch.as_tensor(v) for k, v in label.items()}, index=index)


__all__ = ["KIND", "IMAGE_WIDTH", "IMAGE_HEIGHT", "PicoClipDataset", "clip_meta", "clip_starts",
           "runs", "split_for", "targets"]
