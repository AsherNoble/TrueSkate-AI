# System map

Updated 2026-11-26. The goal set for November 20 was a learned trick on a real phone through WDA or the robotic hand. The first slice is one plain kickflip in The Workshop. Explore mode is current.

## Where we are

**A learned kickflip was filmed on November 3.** Model 2 plan-07 played XR1 using live USB video and ESP32 Bluetooth touch. The operator confirmed episode 02 and called it a fluke. The HUD displayed KICKFLIP, then NOSE MANUAL. A different live WDA policy previously landed a stationary Varial and two Pop shove-its. Repeated intentional plain kickflips through WDA or the hand are still open.

**WDA already has a reproducible target.** Model 1's unedited labels from human demonstration 023 produced a plain kickflip on XR1 once. Re-running epoch 46 on the original iPhone 11 clip recreated all six WDA payloads exactly. Two saved Model 2 checkpoints also reproduced all 23 quantized waypoints when we restored the path into a candidate. The October 29 WDA specialist already had seven six-contact candidates. It reproduced the routine structure on 15/15 clean XR1 attempts but caught upside down in all 15. The operator chose a rolling policy that can react mid-trick. A learned choice of when to issue 023 would be a narrower intermediate benchmark.

The live code is on the local branch `codex/scene-policy` at `cd521741` (November 26). The Model 1 comparison is on local `codex/model1-command-recovery` at `a3ccc42b`. Shared main at `db20288c` has the October models and later XR service recovery. Source locations, evidence and proposed bookings are in the [November pipeline plan](experiments/PIPELINE-READINESS-20261124.md).

## From frames to a landing

| Link | What exists | What needs work |
|---|---|---|
| Known gesture → labelled recording | WDA or Pico sends known motions. Native video carries frame timestamps. Admission checks decoded frames, visible trail, calibration and contamination. | The frame-count discrepancy was resolved. The November 26 smoke instead failed to align first glow with Pico receipts. Check moving and stationary starts against independent trail edges before packing episodes. |
| Expert play → Model 1 touch paths | The offline trick teacher reads overlapping 120-frame windows at 128×288 and returns timed contact waypoints. It can recover a WDA kickflip from human video. | On 20 native XR2 replays of one fixed recipe, median inferred flick duration matched 78 ms while the path spanned only 77% of the commanded distance. Compare the reconstructed and known paths on the same phone to measure the effect. |
| Paths → Model 2 examples | The November routine corpus holds 197 training and 36 validation recordings. It includes human iPhone 11 examples and XR1 executor controls. In three freshly relabelled human training clips all 699 frame times and contact states matched the archived arrays. | Preserve both timed waypoints and frame-sampled states. The last sampled flick position lay over 2% of the screen from the specified endpoint in 26/28 six-contact XR1 command recordings. |
| Screen and prior actions → intended action | The WDA policy sees six recent frames and chooses a complete timed plan or pause. The rolling policy sees 104×224 RGB and its action history, forecasts two contacts plus spin, and replans every three 60 Hz ticks. The corpus exercises one finger. | For WDA, train and compare the decision to wait or issue a known landed path. For rolling play, train/evaluate on the model's own committed actions and measure when the next contact can still be changed. |
| Model 2 → phone | WDA accepts one request per complete contact on the validated XR layout. Pico replays timed states and reports USB completions. The hand repo has motor bench work and an unfinished host interface. | Match desired and submitted timing on the chosen backend. The hand needs calibrated screen reach, timed contact/lift, a safe release and known-routine playback before learned play. |
| Phone → verdict | The game HUD, native video and operator review are available. Three later plan-08 Pico episodes completed technically and failed on operator review. | Count all attempts. Save the start, actual inputs and landing tail. Distinguish plain KICKFLIP, another upright trick, a bail and a clip with no visible outcome. |

## Timing and geometry

- WDA calibration taps measured 118–174 ms from command to visible trail. Recording clocks drift, so use start/end anchors and check the middle. The game registered movement on the tested 15 ms contacts. The trail persists much longer than the physical press. [Timing](experiments/M1-TIMING-GATE-20260926.md) · [Alignment](experiments/ALIGN-20260913-wda-onset.md) · [Short contacts](experiments/LINEAR-LENGTH-20261003.md)
- WDA commonly adds 0.25–0.30 s between one contact ending and the next starting. XR1's known `candidate_19` landed 19/19. Perturbing its pop/flick waypoints by 0/2/5/10% gave 10/10, 8/10, 1/9 and 0/10. Treat 2% as a working scale for that recipe. [Repeatability](experiments/KICKFLIP-REPEATABILITY-20261009.md) · [Tolerance](experiments/KICKFLIP-TOLERANCE-20261015.md)
- On Pico, twelve moving straights put the brightest optical patch about 85–123 ms after USB completion. On the live Wi-Fi feed, six presses took 174–209 ms from sending to visible feedback and about 28–30 images/s were new. Neither measurement isolates frame age or true human touchdown. Keep frame arrival, action deadline, USB completion and visible response separately.
- The streamed Pico control uses 021's first five gestures and 031's catch shifted 30 ms. All four test transmissions completed. Three viewable attempts landed. The fourth clip showed only the reset. That outcome belongs to this combined control.
- For the hand, one reference spans about 23 × 85 mm and requires 45 mm of travel between contacts in 109 ms. Measure fingertip position, speed and glass contact on this route. The physical hand has yet to demonstrate a phone kickflip.

## Other models and data

The linear Model 1 used 32 frames over 2.3 s and reached 91.04% on its isolated-gesture task. The untrained curved v1 data check scored 83/100. A separate 430-clip curved pilot reached 25% on its 80-clip test. The trained October trick model scored 99% on both ends' timing and 37% within 2% across the path on 78 test gestures. These are historical benchmark results. Keep epoch 46 for expert labels until an alternative improves unchanged trick replay. [Linear model](experiments/M1-HALFRES-20260928.md) · [Trick teacher](experiments/MODEL1-TRICK-MVP-20261016.md)

Collection is paused. The November 26 study on `codex/scene-policy` used XR2 in Workshop with the Pico Debug Probe. All 23,682 submitted reports completed, but only four isolated first-frame glows qualified for the eight-anchor timing fit. None of the 120/300/600-frame episodes reached admission. Slow-starting touches showed measurable glow roughly 53 ms later than fast-starting touches in two saved captures. Actual input and visible glow are distinct.

## Decision in front of us

Treat the XR2/Pico pipeline as the likely project route. A moving-trail starting estimate on November 26 yielded only three agreeing gestures before the independent edge check. Use the existing paired optical/native recording to identify a reliable timing reference before another phone capture. Continue to bulk data only after a bounded smoke admits all three lengths and export, cleanup and resume checks pass. A validated new Model 1 will still need a compatible expert-video exporter before it can teach the rolling Model 2. Retain the XR1 WDA routine 023 as a benchmark. [Updated plan](experiments/PIPELINE-READINESS-20261124.md#november-26-update-from-codexscene-policy)
