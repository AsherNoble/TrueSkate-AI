#!/usr/bin/env python3
"""Explore-only native/display correspondence for optical pilot IMG_9649.

Matches visible content, not Pico input positions. The resulting native time is
DISPLAY-EQUIVALENT: this cannot identify iOS capture-to-display latency. Geometry,
colour crops and contact-count checks are specific to this retained pilot.
"""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def frame(video, seconds, filters):
    result = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(seconds), '-i', str(video),
        '-frames:v', '1', '-vf', filters, '-f', 'image2pipe', '-vcodec', 'png', '-'],
        capture_output=True, check=True)
    return cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)


def geometry(native, camera, out):
    # Fixed UI and board features, not gesture-position/time fitting.
    a, b = frame(native, 2, 'scale=414:896'), frame(camera, 66, 'scale=540:960')
    cv2.setRNGSeed(0)
    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=.006, edgeThreshold=15)
    contrast = cv2.createCLAHE(clipLimit=3, tileGridSize=(8, 8))
    ag, bg = [contrast.apply(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)) for v in (a, b)]
    ka, da = sift.detectAndCompute(ag, None)
    mask = np.zeros(b.shape[:2], np.uint8)
    mask[:480, :360] = 255
    kb, db = sift.detectAndCompute(bg, mask)
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < .72*n.distance]
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    H, inside = cv2.findHomography(pa, pb, cv2.RANSAC, 2)
    if H is None or inside.sum() < 12:
        raise ValueError('insufficient image correspondence')
    valid = inside.ravel() != 0
    span = np.ptp(pa[valid], axis=0)
    if span[0] < 300 or span[1] < 600:
        raise ValueError('spatial matches do not span enough of screen')
    mapped = cv2.perspectiveTransform(pa.reshape(1, -1, 2), H)[0]
    error = np.linalg.norm(mapped[valid]-pb[valid], axis=1)
    cv2.imwrite(str(out/'spatial-matches.jpg'), cv2.drawMatches(a, ka, b, kb, good, None,
        matchesMask=inside.ravel().tolist(), flags=2))
    return H, dict(inliers=int(inside.sum()), candidate_matches=len(good),
        native_span_px=span.tolist(), camera_reprojection_error_px=error.tolist(),
        native_to_camera=H.tolist())


def decode_native(video, output, count):
    process = subprocess.Popen(['ffmpeg', '-v', 'error', '-threads', '4', '-i', str(video),
        '-vf', 'scale=414:896,crop=314:160:50:360', '-fps_mode', 'passthrough',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    heat = np.lib.format.open_memmap(output, mode='w+', dtype='uint8', shape=(count, 160, 314))
    i = 0
    while data := process.stdout.read(314*160*3):
        if i >= count:
            process.kill()
            process.wait()
            raise ValueError('decoder duplicated native frames')
        a = np.frombuffer(data, np.uint8).reshape(160, 314, 3).astype(np.int16)
        red, green, blue = np.moveaxis(a, -1, 0)
        heat[i] = np.maximum(0, np.minimum(red-green, red-blue))
        i += 1
    if process.wait() or i != count:
        raise ValueError('native decode/PTS count mismatch')
    heat.flush()
    return heat


def native_contacts(heat):
    indexes = np.flatnonzero((heat > 20).sum(axis=(1, 2)) > 10)
    groups = np.split(indexes, np.where(np.diff(indexes) > 3)[0]+1)
    groups = [g for g in groups if len(g) > 1]
    if len(groups) != 30:
        raise ValueError('all 30 native contacts required, no replacement/exclusion')
    return groups


def match_profiles(native_heat, camera_heat, H, pts, events, sample_s, out):
    # Native crop -> camera crop (both crops defined by the preceding pilot).
    Hc = np.array([[1,0,-50],[0,1,-150],[0,0,1]]) @ H @ np.array([[1,0,50],[0,1,360],[0,0,1]])
    inv = np.linalg.inv(Hc)
    camera = np.array([cv2.warpPerspective(a, inv, (314,160))[55:115].max(axis=0)
                       for a in camera_heat], dtype=float)
    native = native_heat[:,55:115].max(axis=1).astype(float)
    groups = native_contacts(native_heat)
    # Bound the search from the observed first onset correspondence. No source
    # position enters this search. Millisecond grid does NOT imply ms accuracy.
    shifts = np.arange(5.40, 5.65, .001)
    scores, rows = [], []
    for event, group in zip(events, groups):
        ni = np.arange(max(0,group[0]-5), min(len(pts),group[-1]+6))
        background = np.median(native[max(0,group[0]-20):group[0]-6],axis=0)
        N = np.maximum(native[ni]-background-5, 0)
        start = int(event['first_frame'])-1890
        background = np.median(camera[start-20:start-5],axis=0)
        C = np.maximum(camera-background-3, 0)
        N, C = [cv2.GaussianBlur(v,(9,1),2) for v in (N,C)]
        N /= max(N.max(),1)
        C /= max(C[max(0,start):int(event['last_frame'])-1890+49].max(),1)
        ns = N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),.10)
        cs = C/np.maximum(np.linalg.norm(C,axis=1,keepdims=True),.10)
        costs = []
        for shift in shifts:
            indexes = np.rint((pts[ni]+shift)/sample_s-1890).astype(int)
            if indexes.min()<0 or indexes.max()>=len(C):
                costs.append(np.inf)
                continue
            shape = np.mean(np.sum((ns-cs[indexes])**2,axis=1))
            amplitude = np.mean((N.max(axis=1)-C[indexes].max(axis=1))**2)
            costs.append(shape+amplitude)
        costs = np.array(costs)
        best = int(costs.argmin())
        if best in (0,len(shifts)-1):
            raise ValueError('image match reached search boundary')
        scores.append(costs)
        rows.append(dict(gesture=event['gesture'], family=event['family'],
            native_first_frame=int(group[0]), native_onset_pts_s=float(pts[group[0]]),
            best_shift_s=float(shifts[best]), score=float(costs[best]),
            native_window_pts_s=[float(pts[ni[0]]),float(pts[ni[-1]])]))
    np.save(out/'matching-costs.npy',scores)
    np.save(out/'matching-shifts.npy',shifts)
    np.save(out/'nativecrop-to-cameracrop.npy',Hc)
    # Taps retain diagnostics but do not choose the moving correspondence.
    fixed = float(shifts[np.mean(scores[10:],axis=0).argmin()])
    return fixed, rows


def crossing_table(events, native_heat, pts, sample_s, shift):
    rows = []
    for event in events[10:22]:
        source_t = event['center_frames'][0]*sample_s-shift
        indexes = np.flatnonzero((pts>=source_t)&(pts<source_t+.3))
        track = []
        for i in indexes:
            image = cv2.GaussianBlur(native_heat[i].astype(np.float32),(5,5),1)
            y,x = np.unravel_index(image.argmax(),image.shape)
            track.append((int(i),int(x)+50,float(image[y,x])))
        variants = []
        for x in (205,207,209):
            matches = [i for i,px,v in track if v>25 and
                       (px>=x if event['start_x']<5000 else px<=x)]
            if not matches:
                raise ValueError('missing straight head-proxy crossing')
            i = matches[0]
            variants.append(dict(center_x=x,native_frame=i,native_pts_s=float(pts[i]),
                delay_interval_ms=[float((pts[i-1]-source_t)*1000),float((pts[i]-source_t)*1000)]))
        rows.append(dict(gesture=event['gesture'],duration_ms=event['duration_ms'],
            pico_center_display_equivalent_native_pts_s=float(source_t),
            surrounding_native_frames=[int(np.searchsorted(pts,source_t)-1),int(np.searchsorted(pts,source_t))],
            brightest_patch_crossings=variants))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,required=True)
    parser.add_argument('--camera',type=Path,required=True)
    parser.add_argument('--optical',type=Path,required=True,help='retained pilot2-analysis folder')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cached-native',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    pts=np.array(json.loads((args.pilot/'native_pts.json').read_text()))
    if len(pts)!=2135 or np.any(np.diff(pts)<=0):
        raise ValueError('unexpected native timestamp sequence')
    optical=json.loads((args.optical/'result/measurement.json').read_text())
    events=optical['gestures'];clock=optical['clock'];sample_s=clock['sample_us']/1e6
    camera=np.load(args.optical/'orange.npy',mmap_mode='r')
    if camera.shape!=(7350,140,250) or len(events)!=30:
        raise ValueError('unexpected optical cache')
    H, spatial=geometry(args.pilot/'native.mp4',args.camera,args.out)
    native=np.load(args.cached_native,mmap_mode='r') if args.cached_native else decode_native(
        args.pilot/'native.mp4',args.out/'native-orange.npy',len(pts))
    if native.shape!=(2135,160,314):
        raise ValueError('native cache shape mismatch')
    shift,matched=match_profiles(native,camera,H,pts,events,sample_s,args.out)
    independent=np.array([r['best_shift_s'] for r in matched[10:]])
    residual=abs(independent-shift)*1000
    early=float(np.median(independent[:10]))
    late=abs(independent[10:]-early)*1000
    board_offset=shift+clock['first_board_us']/1e6-clock['first_frame']*sample_s+clock['intercept_us']/1e6
    result=dict(version=1, reference='native image content mapped to physical display presentation',
        camera_sample_s=sample_s, native_pts_origin_s=float(pts[0]),
        camera_elapsed_s_equals_native_pts_plus_s=shift,
        display_equivalent_board_seconds_equals_native_pts_plus_s=board_offset,
        moving_match_residual_ms=dict(n=20,median=float(np.median(residual)),
                                     p90=float(np.percentile(residual,90)),maximum=float(max(residual))),
        early10_predict_late10_ms=dict(n=10,early_shift_s=early,median=float(np.median(late)),
                                     p90=float(np.percentile(late,90)),maximum=float(max(late))),
        moving_support_native_pts_s=[matched[10]['native_window_pts_s'][0],matched[-1]['native_window_pts_s'][1]],
        spatial=spatial,matched_gestures=matched,
        native_head_proxy=crossing_table(events,native,pts,sample_s,shift),
        limitations=['Matching content does not identify the absolute iOS capture clock or capture-to-display latency.',
            'Empirical match residuals are not certified accuracy/confidence bounds.',
            'Taps are diagnostic only: dim overlay and weak stationary shape make matching ambiguous.',
            'Brightness peak is not a precise geometric trace-head point.',
            'No extrapolation, label changes, admission relaxation, training or device actions.'])
    (args.out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('camera_elapsed_s_equals_native_pts_plus_s',
        'display_equivalent_board_seconds_equals_native_pts_plus_s','moving_match_residual_ms','early10_predict_late10_ms')},indent=2))


if __name__=='__main__':
    main()
