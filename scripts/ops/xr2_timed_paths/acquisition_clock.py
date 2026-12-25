"""Measure native movie time against actual presentations of a signed Metal marker."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

if __name__=='__main__' and not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def marker_id(frame, top_fraction=.12):
    """White pilot, sixteen unambiguous binary cells, black pilot."""
    h, w = frame.shape
    y = round(top_fraction*h + .75*w/20)
    if w == 200 and frame.dtype == np.uint8 and 1 <= y < h-1:
        # Same 18 cells, centres 15 through 185. For 15 bytes the median is
        # element seven of a partition. Promote before subtracting black.
        cells = frame[y-1:y+2, 13:193].reshape(3,18,10)[:,:,:5]
        samples = cells.transpose(1,0,2).reshape(18,15)
        levels = np.partition(samples,7,axis=1)[:,7].astype(np.float64)
    else:
        centers = [int((1.5+i)*w/20) for i in range(18)]
        levels = np.asarray([np.median(frame[y-1:y+2, x-2:x+3]) for x in centers])
    white, black = levels[0], levels[-1]
    if white-black < 100:
        return None
    bits = (levels[1:-1]-black)/(white-black)
    if np.any((bits > .25) & (bits < .75)):
        return None
    return sum(int(v > .5) << i for i,v in enumerate(bits))


def phone_log(folder):
    manifest = folder/'marker-bookends.json'
    name = load(manifest).get('phone_log','phone.jsonl') if manifest.is_file() else 'phone.jsonl'
    if not name or Path(name).name != name:
        raise ValueError('expected marker log in recording folder')
    path = folder/name
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return path, rows


def read_movie(folder, top_fraction=.12, *, observe_frame=None, decoded=None, record=None):
    """Check every decoded PTS and read marker cells. An observer receives the same frames.

    decoded: (times, codes) recorded from this same strict decode by
    native_decode_cache; every check below is made on those recorded values.
    record: called once with the marker codes after a complete checked decode.
    """
    from trueskate_ai.collection.native_video import native_frames
    import os
    marker_reformat=None
    if 'TRUESKATE_SWSCALE_THREADS' in os.environ:
        from trueskate_ai.collection.native_video import make_swscale_reformatter
        marker_reformat=make_swscale_reformatter()
    saved = np.asarray(load(folder/'native_pts.json'), dtype=float)
    if saved.ndim != 1 or not np.isfinite(saved).all() or len(saved)<2 or np.any(np.diff(saved)<=0):
        raise ValueError('invalid saved native frame times')
    if decoded is not None:
        times,codes=decoded
        if observe_frame is not None or len(times)!=len(codes):
            raise ValueError('recorded native decode cannot feed a frame observer')
        for i,t in enumerate(times):
            if i >= len(saved) or abs(t-saved[i]) > .51e-6:
                raise ValueError('original decoded PTS differs from saved clock')
        if len(codes) != len(saved):
            raise ValueError('native PTS and frame count disagree')
        return saved, list(codes)
    codes=[]
    for i,(t,frame) in enumerate(native_frames(folder/'native.mp4')):
        if i >= len(saved) or abs(t-saved[i]) > .51e-6:
            raise ValueError('original decoded PTS differs from saved clock')
        options=dict(width=200,height=432,format='gray',interpolation='AREA')
        small=(frame.reformat(**options) if marker_reformat is None else marker_reformat(frame,**options)).to_ndarray()
        codes.append(marker_id(small,top_fraction))
        if observe_frame is not None:
            observe_frame(frame)
    if len(codes) != len(saved):
        raise ValueError('native PTS and frame count disagree')
    if record is not None:
        record(codes)
    return saved, codes


def matched_presentations(pts, codes, rows):
    presentations = {}
    dropped = 0
    runs = {r.get('run') for r in rows}
    if len(runs)!=1 or None in runs:
        raise ValueError('mixed phone marker run identity')
    for r in rows:
        if r.get('kind') != 'presented':
            continue
        t, frame = float(r['presented_uptime_s']), r['frame_id']
        if not np.isfinite(t) or t<0 or type(frame) is not int or not 0<=frame<65536 or frame in presentations:
            raise ValueError('invalid/ambiguous Metal presentation ID or time')
        presentations[frame] = t
        dropped += t == 0
    positive = [(c,t) for c,t in sorted(presentations.items()) if t>0]
    if len(positive)<2 or any(a[1]>=b[1] for a,b in zip(positive,positive[1:])):
        raise ValueError('missing or nonmonotonic independent Metal presentations')
    spans={c:(t,b[1]) for (c,t),b in zip(positive,positive[1:])}
    frames=[(i,float(t),c,*spans[c]) for i,(t,c) in enumerate(zip(pts,codes)) if c in spans]
    return frames, dict(presented_callbacks=len(presentations),positive_presentations=len(positive),
                        dropped_presentations=dropped,matched_frames=len(frames),frames=len(pts),
                        unique_matched_codes=len({f[2] for f in frames}))


def marker_fit(frames, withheld_codes=None):
    """Fit PTS at transitions. Reserve contiguous temporal blocks before scoring."""
    unique = []
    seen = set()
    for f in frames:
        if f[2] not in seen:
            seen.add(f[2])
            unique.append(f)
    if len(unique)<12:
        raise ValueError('too few uniquely identified Metal presentations')
    origin=unique[0][1]
    if withheld_codes is None:
        withheld_codes={f[2] for f in unique if int((f[1]-origin)//1)%3==1}
    fit=[f for f in unique if f[2] not in withheld_codes]
    held=[f for f in unique if f[2] in withheld_codes]
    if len(fit)<8 or len(held)<4:
        raise ValueError('insufficient nonoverlapping time blocks for clock validation')
    x=np.array([f[1]-origin for f in fit])
    base=fit[0][3]
    rate,intercept = np.polyfit(x, np.array([f[3]-base for f in fit]),1)
    base += float(intercept)
    def errors(rows):
        return np.array([(base+(f[1]-origin)*rate-f[3])*1000 for f in rows])
    h=errors(held)
    all_errors=errors(unique)
    return dict(native_origin_s=origin,phone_origin_s=base,phone_seconds_per_video_second=float(rate),
                fit_codes=len(fit),heldout_codes=len(held),heldout_blocks=sorted({int((f[1]-origin)//1) for f in held}),
                heldout_median_signed_ms=float(np.median(h)),heldout_p90_absolute_ms=float(np.percentile(abs(h),90)),
                heldout_max_absolute_ms=float(max(abs(h))),all_unique_max_absolute_ms=float(max(abs(all_errors))))


def analyze_receiver(folder):
    from bisect import bisect_right
    path,rows=phone_log(folder)
    pts,codes=read_movie(folder)
    frames,metadata=matched_presentations(pts,codes,rows)
    fit=marker_fit(frames)
    spans={f[2]:(f[3],f[4]) for f in frames}
    seen=sorted((a,b,c) for c,(a,b) in spans.items())
    starts=[s[0] for s in seen]
    captured=Counter(f[2] for f in frames)
    contacts={}
    for r in rows:
        if r['kind']=='touch':
            stamp=float(r['sample_uptime_s'])
            key=(r['contact_id'],r['phase'],stamp,r['x'],r['y'])
            contacts[key]=stamp
    counts=Counter()
    for t in contacts.values():
        i=bisect_right(starts,t)-1
        if i<0 or not seen[i][0]<=t<seen[i][1]:
            counts['displayed_marker_missing_from_recording']+=1
        elif captured[seen[i][2]]==1:
            counts['one_native_frame_with_displayed_marker']+=1
        else:
            counts['multiple_native_frames_with_same_displayed_marker']+=1
    # Use the independent USB/phone clocks, not touches or pixel onset, to locate
    # completed changes. This tests frame ambiguity even assuming zero additional
    # USB-to-phone sample latency. A missing UIKit contact remains unobserved.
    from xr2_timed_paths.analyze import completed, contacts as usb_contacts
    from xr2_timed_paths.clock_envelope import fit as fit_clock,usb_exchanges,phone_exchanges
    board=fit_clock(usb_exchanges([folder/'clock-preflight.json',folder/'clock-postflight.json']))
    phone=fit_clock(phone_exchanges(folder/'phone-clock.jsonl'))
    if any(c.metrics['heldout_centerline_max_violation_ms']>.01 for c in (board,phone)):
        raise ValueError('independent exchange holdouts failed the USB uncertainty diagnostic')
    traces=usb_contacts(completed(load(folder/'receipts.json')['execution_receipts']))
    interval_counts=Counter()
    widths=[]
    for c in traces:
        for _,us,_,_ in c['path']+[c['lift']]:
            if not board.covers(us/1e6):
                interval_counts['outside_clock_support']+=1
                continue
            a,b=board.bounds(us/1e6)
            lo,hi=phone.inverse(a)[0],phone.inverse(b)[1]
            if not (phone.covers(lo) and phone.covers(hi)):
                interval_counts['outside_clock_support']+=1
                continue
            widths.append(1000*(hi-lo))
            i=bisect_right(starts,lo)-1
            if i>=0 and seen[i][0]<=lo<=hi<seen[i][1] and captured[seen[i][2]]==1:
                interval_counts['one_native_frame']+=1
            else:
                interval_counts['ambiguous_or_unrecorded']+=1
    return dict(schema='xr2-metal-presentation-diagnostic-v1',status='receiver diagnostic',
                movie_sha256=digest(folder/'native.mp4'),phone_log_sha256=digest(path),
                **metadata,fit=fit,unique_touch_samples=len(contacts),touch_to_native_marker=dict(counts),
                completed_usb_change_projection=dict(counts=dict(interval_counts),
                    clock_width_ms_median=float(np.median(widths)) if widths else None,
                    clock_width_ms_max=float(np.max(widths)) if widths else None,
                    interpretation='USB completion projected onto helper presentation spans; assumes zero additional phone sampling latency'),
                interpretation='Marker presentation identifies the helper layer. This result does not qualify gameplay.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    doc=json.dumps(analyze_receiver(args.folder),indent=2,allow_nan=False)
    if args.out:
        args.out.write_text(doc+'\n')
    print(doc)
