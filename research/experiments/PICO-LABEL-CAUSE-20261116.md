# Why the admitted Pico labels fail — 2026-11-16

Question: why did visibly wrong clips pass the rebuilt corpus's checks?
Result: unstable recording timing, discarded source gesture boundaries, and a decoder that cannot represent some supplied targets.
Decision: the current bundle is not ready for training; retain it unchanged as investigation evidence.
Next step: fix source-to-decoded-gesture recovery and recording stability checks, then re-review the same clips.
Link: accurate Model 1 training labels → complete expert gesture labels → Model 2's Workshop kickflip.

## Method and evidence

Three user-requested research agents independently investigated fast motion, spatial
mismatch and admission; the parent checked frame correspondence and reproduced the
main calculations. All work was offline. No corpus regeneration, production code
changes, training, model weights, phone actions or rig changes.

Inputs are the unchanged version-2 bundle and saved random review from
`PICO-CORPUS-CORRECTED-20261116`. Bundle identity remains
`e5e8e594b1bbddac48e9e840fbef3f5fe3d22d741c2d94849bc411db74300c0e`.
[Confirmed results](../evidence/PICO-LABEL-CAUSE-20261116/confirmed-results.json)
retain the measurements. Bulk evidence and runnable scripts are under
`/Users/ashernoble/TrueSkate-evidence/PICO-LABEL-CAUSE-20261116/INDEX.md`.
That index maps each agent's scratch output to the retained evidence.

## 1. One recording offset averages incompatible timing

Bad **01** is soak-2/segment-0058, source start frame 559. Its first gesture is
source gesture 6. At review frame 40, an independently measured orange half-peak
edge lies 85.5 logical points along the fast segment; the current target lies
169.9 points along it: **84.4 points ahead**. Chroma at the ring is 0.1 versus
58.1 at the previous sent knot. This reproduces the visible fault.

Gesture 6's own accepted anchors imply offset **866.809 ms**; the recording uses
**853.916 ms**. The difference, **12.89 ms**, passes the 15 ms rule. At roughly
6,045 points/s, 13 ms permits about 78 points of position error. A timing threshold
without segment speed is not a 2% position-accuracy condition.

This is not repaired by delaying the whole recording. The same delay improves all
three early gesture-6 segments but shifts late gestures the wrong way. Independent
edge offsets are about 864–866 ms early and 842–847 ms late. Cached bright-onset
observations independently show about 18 ms of early/late change.

Inside **one straight, constant-speed gesture 17**, source frames 1134–1137 versus
1140–1144 show a **17.11 ms** effective timing change. This is near native PTS gaps
of 33.333 ms at frame 1138 and 100 ms at 1145. At 1139→1140 the video advances
16.667 ms while inferred along-path content advances about 35 ms. Multiple edge
thresholds support the change. The parent reproduced this measurement.

Admission discards all eleven revealing observations of gesture 17 as inconsistent,
then accepts nine of ten eligible gestures: the remaining early/late medians have
p90 13.09 ms, and each third has coverage. Those checks never require one stable
mapping across the recording. Rejecting clips that cross a video gap does not fix
an earlier smooth clip whose labels inherit a whole-recording average.

Constant/linear/two-regime fits have RMS 9.08/4.18/2.10 ms on retained medians.
These exploratory fits diagnose incompatible timing; they do not authorize a
piecewise correction. Capture timing versus phone input/render timing is **not
localized**. A stable physical clock with changing input/render sampling phase
remains possible. Precise board receipts do not prove a stable relation to video content.
Do not call this proven Pico hardware drift or globally revert to held sampling.

## 2. Full gesture starts disappear at frame reduction

Bad **10** is soak-5/segment-0092, source start 2845, **train split**. The converter
builds its "whole path" from sampled down frames, starting at the first such frame.
It loses the part of a real gesture executed before that frame.

| Source gesture | First executed position | First target position | Omitted prefix |
|---|---|---|---:|
| 73 | (.5351, .2274) | (.552722, .306022) | 70.82 pt / .08057 normalized |
| 74 | (.4403, .8479) | (.507421, .819699) | 37.56 pt / .07280 normalized |

These are actual first executed knots, not raw parameters that were never sent.
The native glow follows the complete paths. Cross-track ridge p90 is 0.52–0.73 pt
for gesture 73 and 0.66–1.64 pt for 74; a large transverse coordinate shift does
not explain the reported starts. Frames 34/90 are blank before mapped down; the
first strong glows appear at 35/91. All frame indices here are zero-based.

This is also a **training/decoding** defect. `pico_clips.clip_meta()` calls the first
sampled timestamp onset; `targets()` centers event Gaussians there. Stored source
contact times are used for admission but ignored as event supervision. Feeding
exact current targets through the existing decoder still starts 14.46/15.81 ms
late and loses the same 70.82/37.56 points. No model is involved; the parent
reproduced this TRAIN-only oracle diagnostic.

Changing only Gaussian centers to source contact times is insufficient: decoder
`refine()` clips to half a frame around the selected contact frame. Starts remain
6.13/7.48 ms late, with 29.96/20.26 point errors. Drawing a longer reference line
alone would hide the presentation defect while leaving the recovery contract wrong.

## 3. The decoder compresses valid frame targets beyond the position bar

The current decoder requires segments at least 40 ms long. Each bad-10 sampled
gesture spans only 66.67 ms, forcing a single segment despite a fast movement plus
hold or corner. Its fitting residuals are **.05583 and .04145 normalized**.

On only the four reviewed TRAIN clips (02/03/09/10), exact targets yield **4/11**
gestures above .02 fitting residual. Changing only the minimum to 10 ms inside the
analysis process yields 0/11 above .02. This isolates a decoder constraint, not a
learned prediction failure or proof that 10 ms is the correct production setting.
No test/validation model or decoder benchmark was run.

## Scope and why the previous tests missed it

The existing diagnostics flag **53/143** accepted recordings with retained-anchor
ranges above one frame; ten have strong exploratory linear swings above one frame.
These are investigation flags, not 53 measured bad recordings. Also, **7,102/9,189**
programmed first-finger gestures have a segment where 15 ms of motion exceeds .02
normalized distance. This is sensitivity to permitted timing error, not an error rate.

The 346 tests established asserted contracts, content identity, synthetic render
cases and viewer/target agreement. They did not establish real-pixel accuracy of
accepted data or complete-source-gesture recovery. Matching two consumers of the
same shortened metadata cannot expose that shared loss. The three older approved
clips were excluded by the stricter fitter and never validated this admitted subset.

The parent verified source versus exported frames for 01, 02 and 10: correct-index
image MSE 0.32–0.39 versus adjacent-index 8.5–30.7. Viewer point interpolation at
native timestamps matches training XY exactly. Playback speed/frame export is not
the cause. The earlier "training-ready" description overstated the checks performed.
The current completion report now marks readiness false; its original engineering
result is preserved separately. No bundle bytes or source labels changed.

## Recommended next work — proposal, not run

**90 minutes local, $0, no rig:** can source boundaries/geometry survive targets and
decoding within the 2% bar, while unstable recordings are refused?

1. Preserve complete source contacts, first/last positions and timed path separately
   from frame XY. Add source → targets → perfect-target decoder regressions across
   frame phases, fast starts, corners and holds; make the decoder represent them.
2. Use coherent contradictory tracks as recording-stability evidence, rather than
   dropping them and trusting the rest. Bound timing uncertainty in position units
   at actual segment speed. Do not force per-gesture offsets or ban every unanchored path.
3. If source round trips and independent native-pixel checks pass, re-render the same
   ten clips for comparison. Otherwise fix the representation/clock assumption first;
   do not rebuild the whole corpus or proceed to training from passing checks alone.
