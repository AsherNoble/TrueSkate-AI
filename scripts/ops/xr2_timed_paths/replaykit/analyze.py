"""Check ReplayKit source PTS against Metal presentations and independently decoded game frames."""
import argparse
import base64
import json
import math
from pathlib import Path
import uuid

import numpy as np

from xr2_timed_paths.acquisition_clock import digest
from xr2_timed_paths.game_witness import fit_bookends
from xr2_timed_paths.workshop_bookends import lifecycle_windows


def decode_cells(encoded):
    data=np.frombuffer(base64.b64decode(encoded,validate=True),np.uint8)
    if data.size!=658:
        raise ValueError('incorrect sampled pixel dimensions')
    contrast=float(data[0])-float(data[17])
    code=None
    if contrast>=100:
        bits=(data[1:17].astype(float)-float(data[17]))/contrast
        if not np.any((bits>.25)&(bits<.75)):
            code=sum(int(bit>.5)<<j for j,bit in enumerate(bits))
    return code,data[18:]


def read_samples(path):
    records=[json.loads(line) for line in path.read_text().splitlines()]
    if not records or len(records)>5000 or len({str(uuid.UUID(r['stream'])) for r in records})!=1:
        raise ValueError('missing, excessive or mixed broadcast observations')
    ordered=sorted(records,key=lambda r:r['sequence'])
    seq=[r['sequence'] for r in ordered]
    if (len(set(seq))!=len(seq) or any(type(s)!=int or s<0 for s in seq) or seq[0]!=0
            or ordered[0].get('schema')!='xr2-replaykit-pts-v1'
            or ordered[0]['kind']!='start' or ordered[-1]['kind']!='end'
            or any(r['kind']!='video' for r in ordered[1:-1])):
        raise ValueError('incomplete, paused or unsupported broadcast')
    samples=[]
    previous_epoch=None
    for row in ordered[1:-1]:
        if (type(row['pts'])!=int or type(row['scale'])!=int or row['scale']<=0
                or type(row['flags'])!=int or not row['flags']&1 or row['flags']&28):
            raise ValueError('invalid source CMTime')
        pts=row['pts']/row['scale']
        callback=float(row['callback_uptime_s'])
        if not math.isfinite(pts+callback) or callback<=0 or samples and (
                previous_epoch!=row['epoch'] or pts<=samples[-1]['pts_s'] or callback<samples[-1]['callback']):
            raise ValueError('source clock stepped or ReplayKit callback order changed')
        previous_epoch=row['epoch']
        code,grid=decode_cells(row['cells'])
        samples.append(dict(seq=row['sequence'],pts_s=pts,callback=callback,code=code,grid=grid))
    if len(samples)<24:
        raise ValueError('too few source frames')
    return samples,dict(stream=ordered[0]['stream'],observed_video=len(samples),missing_packets=seq[-1]+1-len(seq),
                        source_epoch=previous_epoch,stream_sha256=digest(path))


def fit_source(samples,phone_log):
    logs=[json.loads(line) for line in phone_log.read_text().splitlines()]
    if not logs:
        raise ValueError('empty helper Metal log')
    run=logs[0]['run']
    windows=lifecycle_windows(phone_log,run)
    events=[(int(row['frame_id']),float(row['presented_uptime_s'])) for row in logs if row['kind']=='presented'
            and float(row['presented_uptime_s'])>0]
    present=dict(events)
    if len(events)!=len(present):
        raise ValueError('reused helper frame code')
    fit,held=[],[]
    reversals = {}
    bookend_offsets = []
    for window in windows:
        reversals[window['role']] = 0
        block=[]
        for old,new in zip(samples,samples[1:]):
            # Require an observed adjacent transition without a lost datagram, code or movie frame.
            code=new['code']
            previous = old['code']
            if (code not in present or previous not in present or new['seq']!=old['seq']+1
                    or new['pts_s']-old['pts_s']>.025):
                continue
            t, previous_t = present[code], present[previous]
            start, end = window['start_uptime_s'], window['end_uptime_s']
            if (not start <= t <= end or not start <= previous_t <= end
                    or abs(new['callback']-t)>1 or abs(old['callback']-previous_t)>1):
                continue
            # The packet sequence and PTS can advance while its pixels show an older presentation.
            if code < previous:
                reversals[window['role']] += 1
            elif code == previous+1 and previous_t < t and (not block or block[-1][2] < code):
                block.append((new['pts_s'],t,code))
        if len(block)<8:
            raise ValueError('insufficient observed adjacent source marker transitions in '+window['role'])
        n=len(block)
        outside = block[:n//3]+block[2*n//3:]
        bookend_offsets.append(float(np.median([t-pts for pts,t,_ in outside])))
        fit.extend(outside)
        held.extend(block[n//3:2*n//3])
    origin=fit[0][0]
    x=np.asarray([a-origin for a,_,_ in fit])
    y=np.asarray([t for _,t,_ in fit])
    rate,intercept=np.polyfit(x,y-y[0],1)
    base=float(y[0]+intercept)
    if not math.isfinite(rate+base) or rate<=0:
        raise ValueError('unusable source clock fit')
    errors=np.asarray([abs(base+(a-origin)*rate-t) for a,t,_ in held])
    return dict(helper_run=run,fit_transitions=len(fit),heldout_transitions=len(held),
                pts_origin_s=origin,phone_origin_s=base,rate=float(rate),
                heldout_max_ms=float(errors.max()*1000),heldout_median_ms=float(np.median(errors)*1000),
                unit_rate_cross_bookend_max_ms=1000*max(abs((t-pts)-offset)
                    for pts,t,_ in held for offset in bookend_offsets),
                marker_reversals=reversals,helper_sha256=digest(phone_log)),windows


def source_clock_failure(source, max_time_us):
    if any(source['marker_reversals'].values()):
        return 'source clock failed because successive samples showed older marker pixels'
    if source['heldout_max_ms']*1000 > max_time_us:
        return 'source clock failed held-out marker tolerance'
    return None


def native_grids(movie):
    from trueskate_ai.collection.native_video import native_frames
    frames=[]
    pts=[]
    xy=None
    shape=None
    for timestamp,frame in native_frames(movie):
        gray=frame.to_ndarray(format='gray')
        if xy is None:
            h,w=shape=gray.shape
            x=(w*(.08+.84*(np.arange(80)+.5)/80)).astype(int)
            y=(h*(.18+.70*(np.arange(128)+.5)/128)).astype(int)
            xy=np.ix_(y,x)
        if shape!=gray.shape:
            raise ValueError('native dimensions changed')
        sums=gray[xy].reshape(32,4,20,4).sum(axis=(1,3))
        frames.append(((sums+8)//16).astype(np.uint8).ravel())
        pts.append(timestamp)
    return np.array(pts), np.asarray(frames,dtype=np.uint8)


def distinct_native_frames(queries, grids):
    """Return the unique pixel match for each query, or -1 for an uncertain match."""
    import cv2
    if len(grids)<2 or not len(queries):
        return np.full(len(queries),-1,dtype=int)
    # Only the two nearest original frames are needed. OpenCV computes exact L1
    # distances without materializing a source-by-native-by-pixel difference array.
    queries=np.ascontiguousarray(queries,dtype=np.uint8)
    native=np.ascontiguousarray(grids,dtype=np.uint8)
    distance,nearest=cv2.batchDistance(queries,native,cv2.CV_32S,normType=cv2.NORM_L1,K=2)
    best,second=distance.T / native.shape[1]
    unique=(best<=4)&(second-best>=np.maximum(1.,best/2))
    return np.where(unique,nearest[:,0],-1)


def match_game(samples,source,windows,pts,grids,native_model):
    source_time=lambda row: source['phone_origin_s']+(row['pts_s']-source['pts_origin_s'])*source['rate']
    indices=[i for i in range(1,len(samples)) if samples[i-1]['seq']+1==samples[i]['seq']
             and windows[0]['end_uptime_s']<source_time(samples[i-1])<source_time(samples[i])<
             windows[1]['start_uptime_s']]
    picked=sorted(set(indices).union(i-1 for i in indices))
    results=distinct_native_frames([samples[i]['grid'] for i in picked],grids)
    matched={i:int(j) for i,j in zip(picked,results) if j>=0}
    rows=[]
    for i in indices:
        j=matched.get(i)
        if (j is None or i-1 not in matched or matched[i-1]+1!=j
                or pts[j]-pts[j-1]>.025 or samples[i]['pts_s']-samples[i-1]['pts_s']>.025):
            continue
        native_time=(native_model['phone_origin_s']+(pts[j]-native_model['native_origin_s'])*
                     native_model['phone_seconds_per_video_second'])
        disagreement=abs(native_time-source_time(samples[i]))
        # Conservative sum of observed validation errors and disagreement across the two capture paths.
        bound_ms=1000*disagreement+source['heldout_max_ms']+native_model['heldout_max_absolute_ms']
        rows.append(dict(native_frame=j,packet=samples[i]['seq'],native_pts_s=float(pts[j]),
                         source_pts_s=samples[i]['pts_s'],clock_difference_ms=1000*disagreement,
                         empirical_sum_ms=bound_ms))
    return rows


def analyze(path,phone_log,native_run=None):
    samples,report=read_samples(path)
    source,windows=fit_source(samples,phone_log)
    report.update(source_clock=source,status='helper clock only',training_admission=False)
    reason = source_clock_failure(source, 5000)
    if reason:
        report['status'] = reason
        return report
    if native_run is None:
        return report
    bookends=json.loads((native_run/'marker-bookends.json').read_text())
    if (bookends.get('run')!=source['helper_run'] or
            digest(native_run/'phone.jsonl')!=source['helper_sha256']):
        raise ValueError('native movie and source sample capture require the same helper run')
    fitted,_=fit_bookends(native_run,5000)
    pts,grids=native_grids(native_run/'native.mp4')
    rows=match_game(samples,source,windows,pts,grids,fitted['marker_fit'])
    passed=[r for r in rows if r['empirical_sum_ms']<=5]
    report.update(status='moving-game transitions measured' if len(passed)>=3 else 'insufficient stock agreement',
                  recording_uuid=fitted['recording_uuid'],native_movie_sha256=digest(native_run/'native.mp4'),
                  native_marker_clock=fitted['marker_fit'],comparisons=rows,within_5_ms=len(passed))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',required=True,type=Path)
    p.add_argument('--phone-log',required=True,type=Path)
    p.add_argument('--native-run',type=Path)
    a=p.parse_args()
    try:
        print(json.dumps(analyze(a.samples,a.phone_log,a.native_run),allow_nan=False,indent=2))
    except (ValueError,OSError) as exc:
        print(json.dumps(dict(status='unqualified',reason=str(exc),training_admission=False)))
        raise SystemExit(1)
