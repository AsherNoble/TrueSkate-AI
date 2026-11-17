# Moving optical measurement (PICO-TRACE-DELAY-20261117)

Question: when does the visible moving head reach the Pico's known position?
Result: brightest-patch centre-crossing proxy about 100 ms late; 12 straight sweeps span 85–123 ms, with spatial/persistence sensitivity 77–144 ms.
Decision: independent timing is measurable, but one exact delay or a label shift is not justified yet.
Next step: native/display matching is complete in the [paired comparison](PICO-NATIVE-OPTICAL-COMPARISON-20261117.md); resolve head geometry before label changes.
Link: distinguish input delay from trail brightness, improving Model 1 expert labels before Model 2 training.

## Evidence and reference

See [pilot and recovery](PICO-TRACE-DELAY-20261117.md). The successful `pilot2`
delivered 30 gestures, 14,750/14,750 reports, and 64 receipt-matched optical edges.
Native video fully decoded: 2,135 frames/35.597 s. Exact-UUID attachment cleanup
still fails; the recording remains on the phone. Collection stays off.

Original `IMG_9649.mov` retained under laptop evidence
`PICO-TRACE-DELAY-20261117/camera/`; 14,262 frames, 30 fps slow playback. The
operator's `/private/tmp/pico-trace-delay-20261117/` copy remains. The Pico LED
itself is cropped, but its green spill at the right edge reproduces every logged
transition. The Debug Probe activity lights are **not** used as the reference.

All 64 spill edges fit 4.166611 ms per camera frame. Empirical edge residual
p90 3.37 ms, maximum 6.13 ms; fitting the first 32 edges predicts the remaining
32 within 4.99 ms. Pixel-count thresholds 0/1/2/3/5 all recover 32 pulses;
maximum residual rises to 11.60 ms at higher thresholds. At most four missing
samples inside a pulse are bridged; endpoints are not extended. No trace pixels
are used to establish this board-to-camera time mapping.

These are fit residuals and sensitivity checks, **not** an accuracy guarantee.
LED spill threshold, exposure, rolling shutter and display scanout are not
calibrated. The reference is successful USB completion, not physical finger
contact. Camera cadence alone does not imply 4.17 ms measurement accuracy.

## What was measured

Orange excess is `max(0, min(R-G, R-B))` in a fixed middle-screen crop. Onset
requires more than eight reduced-resolution pixels above threshold for three
successive frames. Actual camera crops were inspected for all ten taps and ten
moving examples, including gestures 27 and 30; these are agent inspection,
not a returned human review. All 30 gestures retain their numeric measurements.

| Measurement | n | Median | Empirical range |
|---|---:|---:|---:|
| Stationary tap onset, threshold 5 | 10 | 114.6 ms | 110.4–152.0 ms |
| Stationary tap onset, threshold 10 | 10 | 120.8 ms | 118.7–172.9 ms |
| Moving onset, threshold 5 | 20 | 73.1 ms | 68.9–89.7 ms |
| Moving onset, threshold 10 | 20 | 77.2 ms | 72.9–89.7 ms |
| Straight brightest-patch centre crossing | 12 | 104.2 ms | 85.4–123.0 ms |
| Same crossing, three-frame persistence | 12 | 108.4 ms | 93.8–127.1 ms |

For head-position exploration, the brightest orange patch is smoothed with a
5×5, sigma-1 Gaussian. Stationary taps locate screen-centre peaks around camera
x344–348; candidate x348 is compared with x344 and x352. Moving sweeps use the
first completed x5000 report as their position-time reference. Across the three
candidate positions and one/three-frame persistence, estimates span 77.1–143.8 ms.
The broad/bright trail makes its brightness maximum only a **head proxy**.
Position ambiguity matters more for slow motion; it is not evidence of equally
large physical delay variation. No claim of a precise pointwise path correction.

The later eight pause/reversal gestures still show first-visible onset around
69–81 ms across thresholds 5/10. No monotonic centre-crossing delay is assigned
to their pauses or reverse passes: glow persistence and a stationary peak make
that estimator unsuitable. The earlier onset result is not extrapolated to them.

## Interpretation and next action

The moving head follows the supplied position on roughly a 100 ms scale. First
visible glow, brightest patch and physical input are different observables.
Stationary tap brightness can move an automated onset estimate by tens of
milliseconds, so tap-onset fitting alone can bias moving labels. This supports
checking the timing/admission discrepancy; it does not independently establish
its cause or license loosening the 2% position limit.

Use the already saved paired native recording next: match visible events to the
optical reference, distinguish capture timing from display timing, and validate
head geometry at fast and late segments. Preserve existing labels/checkpoints,
recording split assignments and empirical refusals. No corpus rebuild/training,
new paid work, or physical-finger latency claim follows from these measurements.

Reproduce with `scripts/analysis/measure_pico_optical_pilot.py --video .../camera/IMG_9649.mov
--pilot .../pilot2 --out <fresh-dir>`. Optional `--cached-scan` and `--cached-orange`
reuse `pilot2-analysis/{scan,orange}.npy`; the script refuses other frame counts.
`pilot2-analysis/result/measurement.json` retains every gesture and sensitivity;
`{taps,moving}-onsets.jpg`, `moving-centers-{0,1}.jpg` and `review_sheets.py`
retain inspected frames and extraction procedure. All bulk output is in the
laptop evidence root; `INDEX.md` maps scratch paths. Camera metadata is private.

Follow-up: the [native comparison](PICO-NATIVE-OPTICAL-COMPARISON-20261117.md)
now supplies concrete native frame correspondences across the run. It establishes
display-equivalent time; the proposed separation of absolute capture and display
timing above is not identifiable from image matching alone. No labels changed.
