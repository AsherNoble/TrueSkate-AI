"""Label timing: how steadily does the trail's leading edge follow the Pico's reports?"""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np

seg = Path(sys.argv[1]); video = seg.with_suffix('.mp4'); meta = json.loads(seg.read_text())
W, H = 414, 896
probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames',
    '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(video)]))
pts = np.array([float(f['best_effort_timestamp_time']) for f in probe['frames']])
proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', str(video), '-vf', f'scale={W}:{H}', '-fps_mode', 'passthrough',
                         '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
masks = []
while True:
    raw = proc.stdout.read(W * H * 3)
    if len(raw) < W * H * 3: break
    hsv = cv2.cvtColor(np.frombuffer(raw, np.uint8).reshape(H, W, 3), cv2.COLOR_BGR2HSV)
    masks.append(np.packbits(cv2.inRange(hsv, np.array([5, 120, 140], np.uint8), np.array([35, 255, 255], np.uint8)) > 0))
n = min(len(masks), len(pts)); pts = pts[:n]
print('frames', len(masks), 'pts', len(pts), 'median frame ms', round(float(np.median(np.diff(pts))) * 1000, 3))
def mask(i): return np.unpackbits(masks[i])[:W * H].reshape(H, W).astype(bool)
counts = np.array([int(np.unpackbits(m).sum()) for m in masks[:n]], float)

tr = np.array(meta['transitions'], float)            # board_us, d0,x0,y0, d1,x1,y1
t0 = tr[0, 0]
board = (tr[:, 0] - t0) / 1e6
# coarse lag: any-finger-down versus orange count above its median
grid = np.arange(0, pts[-1], 1 / 60)
roll = np.array([counts[max(0, i - 45):i + 1].min() for i in range(n)])
orange = np.clip(np.interp(grid, pts, counts - roll), 0, 3000)
down = np.zeros_like(grid)
any_down = (tr[:, 1] + tr[:, 4]) > 0
for a, b, d in zip(board[:-1], board[1:], any_down[:-1]):
    if d: down[(grid >= a) & (grid < b + .1)] = 1
down -= down.mean()
score = [float((orange[k:] * down[:len(orange) - k]).sum()) for k in range(0, 480)]
best = int(np.argmax(score)); print('top lags', np.argsort(score)[-5:][::-1] / 60)
lag = best / 60
print('coarse lag s (video time of first transition)', round(lag, 3))


P = meta['player']; ys, xs = np.mgrid[0:H, 0:W]
samples = []; dropped = {'second finger': 0, 'never seen': 0, 'already orange': 0}
for g in meta['gestures']:
    if any(o is not g and o['onset_ms'] < g['onset_ms'] + g['times_ms'][-1] + 250 and g['onset_ms'] < o['onset_ms'] + o['times_ms'][-1] + 250 for o in meta['gestures']):
        dropped['second finger'] += 1; continue
    col = 1 + 3 * g['finger']
    tick0 = P['origin_board_us'] + (P['first_tick'] + g['down_tick']) * 1e6 / 60
    rows = tr[(tr[:, 0] >= tick0 - 3000) & (tr[:, col] == 1)]
    down_us, x, y = rows[0, 0], rows[0, col + 1] / 10000 * W, rows[0, col + 2] / 10000 * H
    disc = (xs - x) ** 2 + (ys - y) ** 2 < 12 ** 2
    t_video = (down_us - t0) / 1e6 + lag
    i0 = int(np.searchsorted(pts, t_video - .10))
    if i0 < 2 or i0 + 20 >= n: continue
    before = [int((mask(i) & disc).sum()) for i in range(i0 - 2, i0 + 1)]
    if max(before) > 10: dropped['already orange'] += 1; continue
    series = [int((mask(i) & disc).sum()) for i in range(i0 + 1, i0 + 16)]
    if False: print(' ms from report to frame', [round((pts[i] - t_video) * 1000) for i in range(i0 + 1, i0 + 16)][:1], 'counts', series)
    for i in range(i0 + 1, i0 + 20):
        c = int((mask(i) & disc).sum())
        if c >= max(before) + 3:
            samples.append((pts[i], (down_us - t0) / 1e6, c, g['times_ms'][-1])); break
    else: dropped['never seen'] += 1
samples = np.array(samples)
print('gestures', len(meta['gestures']), 'measured', len(samples), 'dropped', dropped)
delta = samples[:, 0] - samples[:, 1]
keep = np.ones(len(delta), bool)
for _ in range(4):
    fit = np.polyfit(samples[keep, 1], delta[keep], 1)
    res = (delta - np.polyval(fit, samples[:, 1])) * 1000
    keep = np.abs(res - np.median(res[keep])) < 30
print('kept in fit', int(keep.sum()), 'of', len(keep))
for r, smp in sorted(zip(res, samples.tolist())): print('  res ms', round(r, 1), 't', round(smp[1], 2), 'first count', int(smp[2]), 'duration ms', round(smp[3]))
print('first report to first visible frame: offset s', round(fit[1], 4), 'drift ppm', round(fit[0] * 1e6))
print('residual ms percentiles 0/5/25/50/75/95/100:', np.round(np.percentile(res, [0, 5, 25, 50, 75, 95, 100]), 1))
print('residual sd ms', round(float(res.std()), 2))
k = np.round(res / 16.667)
print('whole-frame steps from the fit:', {int(v): int((k == v).sum()) for v in np.unique(k)})
np.save(seg.with_suffix('.timing.npy'), samples)
