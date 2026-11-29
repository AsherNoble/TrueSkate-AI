# Native/optical comparison (PICO-TRACE-DELAY-20261117)

Question: which native frames show the events timed by the external camera and Pico LED?
Result: one content-time offset matches all 20 moving gestures; empirical per-gesture differences median 4 ms, p90 8 ms, maximum 12 ms. First ten predict later ten within 12 ms.
Decision: retain a display-referenced native-frame mapping for this pilot; no universal 100 ms label shift or capture-clock claim.
Next step: use these exact paired frames to resolve the geometric head point before changing labels; keep collection/rebuild/training off.
Link: provide an independent native-video reference for Model 1 timing checks, then expert labels for Model 2.

## What was compared

Inputs are the successful `pilot2/native.mp4`, all 2,135 decoded native-frame PTS,
`camera/IMG_9649.mov`, and the preceding [optical measurement](PICO-OPTICAL-MEASUREMENT-20261117.md).
The native video omits the Automation Running overlay visible on the physical
screen. Its brightness therefore cannot be compared with the external camera
using the same colour threshold.

A perspective transform uses 22 matching image features spanning the screen,
not source gesture coordinates. Orange spatial profiles are background-subtracted
and normalised within each contact. A common time offset minimises moving-shape
and relative-intensity differences. The 30 native contacts are all recovered;
ten weak stationary taps remain diagnostics and do not set the moving mapping.
No manual per-gesture shifts are applied. Per-gesture fits below measure the
common mapping's empirical disagreement, not corrections used on the data.

Native decoding preserves actual frames (`fps_mode=passthrough`), not a synthetic
constant frame rate. Count equals the 2,135 PTS entries. The two 33 ms gaps are
frames 0→1 and 4→5, before the first contact; all comparisons use the saved PTS.
The normalised spatial transform is fixed through the sequence.

## Concrete mapping and checks

For the observed moving interval, native PTS 10.477–32.842 s:

- Camera capture-elapsed seconds ≈ native PTS + **5.519 s**.
- Board seconds when that image was displayed ≈ native PTS + **281.799803584 s**.
- Camera frame ≈ `(native PTS + 5.519) / 0.004166611333`.
- Player elapsed time is native PTS minus 0.060 s; frame numbers are zero-based.

These map **the same visible content** between files. The additive constants are
specific to this recording's start times; they are not a latency correction.
No extrapolation outside observed support. No training loader uses this mapping.

Across 20 moving contacts, differences between independently matched offsets and
the common offset: n=20, median 4 ms, p90 8 ms, maximum 12 ms. The median offset
from the first ten moving gestures predicts the later ten with median 4 ms,
p90 8.4 ms and maximum 12 ms. An initial registration from JPEG snapshots gave
the same common offset, with maximum disagreement 17 ms; the retained direct-frame
registration avoids that extra compression. These are empirical errors/sensitivity,
not confidence bounds or certified accuracy. No accumulating drift is resolved.

Six actual native/camera frame pairs were inspected: gestures 11 and 14 (fast,
both directions), 19 and 22 (slow, both directions), 27 (pause), 30 (reversal).
The matching shapes remain aligned through the later contacts. This was agent
inspection, not a human review export. Stationary tap 10's brightness match is
ambiguous (+28 ms relative to the common mapping); it is retained and unused.

## Position-time examples

The known Pico x=0.5 completion is projected into the display-referenced native
timeline, then compared with the native image's brightest orange patch at x207.
The patch is a head proxy, not a demonstrated exact geometric head centre.

| Gesture | Motion duration | Pico at centre, native PTS-equivalent | Native frames around that instant | First bright-patch centre crossing | Difference |
|---|---:|---:|---|---|---:|
| 11, right | 100 ms | 10.528694 s | 626–627 | frame 631, 10.610000 s | 81.3 ms |
| 14, left | 100 ms | 12.928670 s | 770–771 | frame 776, 13.025000 s | 96.3 ms |
| 19, right | 600 ms | 17.978554 s | 1073–1074 | frame 1080, 18.091667 s | 113.1 ms |
| 22, left | 600 ms | 21.878468 s | 1307–1308 | frame 1314, 21.991667 s | 113.2 ms |

All 12 straight crossings first register 81.3–113.2 ms after their input point.
Each is bracketed by the preceding native frame, approximately 16.7 ms earlier;
position, optical timing and matching uncertainty are additional. Moving the
candidate centre from x207 to x205/x209 changes some slow estimates by a frame.
This remains consistent with a roughly 100 ms bright-head proxy. It does not
establish one precise physical delay for every speed, pause or reversal.

Matching images does **not** independently identify when iOS captured the image
before displaying it. Capture-to-display delay and the absolute capture-clock
offset cannot be separated by this comparison. My earlier proposal to
“distinguish capture timing from display timing” overstated what it can establish.
The mapping is a display-time reference, not a new absolute capture calibration.
Physical-finger/digitizer latency also remains outside this Pico experiment.

## Overlay research requested by the operator

A read-only subagent found no supported active-XCTest hide switch. Appium calls
it an [XCTest limitation](https://github.com/appium/appium-xcuitest-driver/blob/master/docs/troubleshooting/index.md).
Apple says the overlay fades when the user interacts with the device in its
[Xcode 13 release notes](https://developer.apple.com/documentation/xcode-release-notes/xcode-13-release-notes).
Operator follow-up confirms the recording already shows the effect: after the
first gesture the screen changes from dull to full brightness and the overlay
fades, but does not disappear. No extra fade test is needed for this setup. Local
WDA 11.1.4 recording routes use `XCTRunnerDaemonSession` and work without an HTTP
session; ending only that session is not a reliable overlay-removal mechanism.
Stopping XCTest would lose the recording/foreground endpoints; do not use that
as a toggle. No device action or WDA restart was performed.

Keep this capture route intact; the operator considers the remaining overlay
unimportant. The first gesture includes a brightness transition, so its intensity
should not be treated as equivalent to later gestures. The moving correspondence
uses gestures 11–30 and is unchanged. A different recorder is not needed for
this issue.

## Retained evidence and reproduction

Laptop evidence `PICO-TRACE-DELAY-20261117/native-comparison/` contains
`result/comparison.json` (all 30 contact fits and 12 crossing tables),
`result/correspondence.md`, the native orange cache, matching costs, spatial
transform, and `paired-frames.jpg` / `.json`. `make_pairs.py` reproduces the six
inspected pairs. `INDEX.md` maps scratch paths and preserves the initial estimate.

Run `scripts/analysis/compare_pico_native_optical.py --pilot <pilot2> --camera
<IMG_9649.mov> --optical <pilot2-analysis> --out <fresh-dir>`; optional
`--cached-native <native-orange.npy>` avoids decoding again. Geometry and count
checks intentionally refuse other recordings. No labels, checkpoints, splits,
training, original videos, firmware or admission thresholds changed.
