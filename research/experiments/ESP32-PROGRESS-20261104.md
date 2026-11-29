# ESP32 progress: which commanded samples become visible?

Question: how much of visible-onset spread is sample selection, and is the final down position drawn?
Result: run-7 final positions are visible 6/14, 2/14, 2/14 at 15/20/30 ms; the first drawn sample also varies.
Decision: test lift spacing, while separating visible sample identity from notification delivery.
Next step: bounded spacing comparison; existing raw-frame checks below can challenge the interpretation first.
Link: executor → repeatable pop trajectory → Model 2 can time a catch from the board.

Offline Explore analysis of `SCENE-ROUTINE-20261102/esp32-timing/run-1..7/`,
using the saved 118 ms pop in `determinism-xr1-board/gesture.json`. No new phone
access, training or checkpoint scoring. See [latency audit](ESP32-LATENCY-AUDIT-20261104.md).

## Method and its limits

`scripts/inspect/analyse_esp32_progress.py` matches each early leading-edge y value
to a nondecreasing sequence of commanded sample indices. Repeats and skipped samples
are allowed. It interpolates y from the source gesture at each logged down time,
and fits one shared glow-position offset per run across all its conditions. Analysis
ends at the first maximum in the first 12 glow frames, before fading moves the edge
backward. Every mapped frame's capture arrival is checked within 1 ms of frames.tsv.

This identifies an explanatory rendered sample sequence. It cannot tell whether an
unseen report was dropped, consumed without a trail, coalesced during input handling,
or simply not rendered. It does not recover touch timestamps. Host-driven logs contain
actual uneven send times; board logs are synthetic schedule times, not radio events.

Run 7's shared fitted y offset is −0.0025 of screen height. RMS fitting error per
trial is 0.0042–0.0105. Final visibility below is stable across offsets −0.010 to
+0.005 with a 0.016 matching tolerance; it is also stable across −0.010 to 0 with
a 0.012 tolerance. Stricter thresholds can exclude samples rather than move them.
Dense 8 ms samples are less identifiable: the position offset can exchange identity
with a neighboring sample. Run 1's fitted offset reaches the search boundary; do not
treat its inferred indices as precise. The output retains sensitivity denominators.

## Run 7: onset measures which move first became drawable

| Cadence | First visible sample time from the command | Raw visible-onset SD | After subtracting inferred sample time | Final commanded sample visible |
|---|---|---:|---:|---:|
| 15 ms | 15 ms: 5/14; 30 ms: 9/14 | 11.26 ms | 8.42 ms | 6/14 |
| 20 ms | 20 ms: 8/14; 40 ms: 6/14 | 10.87 ms | 6.69 ms | 2/14 |
| 30 ms | 30 ms: 12/14; 60 ms: 2/14 | 15.01 ms | 10.54 ms | 2/14 |

All onset SDs use one common clock offset, n=14. Subtracting sample time is an
explanation of the observed spread, not a calibrated transport-latency measurement.
The earlier mouse notes explicitly found that a stationary touch draws nothing until
it moves (`hardware/hid_pointer/NOTES.md` on scene-policy). A different first visible
sample therefore need not imply a different touch-down time.

The source's full endpoint at 118 ms is never commanded by these board schedules.
Their final down samples are at 105, 100 and 90 ms; the sampled y positions are
0.7830, 0.7728 and 0.7524. Most board20 trials instead peak near 0.731 (the preceding
80 ms sample), and most board30 trials peak near 0.695 (the preceding 60 ms sample).
Board15 peaks split mainly between ~0.749 (90 ms) and ~0.780 (105 ms).

Five of 14 board15 trials repeat a latent sample before skipping ahead, matching
the existing stall finding. In board30, eight trials repeat a sample before advancing,
but none skip a sample: repeats are expected when reports arrive every 30 ms and
frames every ~16.7 ms. A repeated glow frame alone is not a delivery-failure count.

## Existing host-driven comparison supports a lift-spacing test

| Run/condition | Last down time | Next up minus last down | Final commanded position visible |
|---|---|---|---:|
| run-2 step30 | 90.0–92.1 ms | 28.1–31.8 ms | 14/15 |
| run-3 step30 | 90.1–92.1 ms | 28.5–31.5 ms | 14/15 |
| run-7 board30 | 90.0 ms | immediate, from inspected firmware | 2/14 |
| run-6 board15 | 105.0 ms | immediate | 10/20 |
| run-6 warm15 | 90.3–116.1 ms | 7.6–33.0 ms | 17/20 |

The ~30 ms host schedules draw the last point 28/30 times versus 2/14 for queued
board30. Session, warmth and host-vs-board timing are confounded. This supports
testing spacing; it does not establish that immediate lift drops HID packets.
Historical mouse evidence is a counterexample to a universal same-event rule:
`hardware/hid_pointer/NOTES.md` says a separate still lift 1 ms after the final move
retained the full path, often within the same BLE event. The digitizer path differs.

Run 5 is excluded from all onset results: its caller timestamped start before queue
upload. All 20 board8 frame arrays are empty; 19/20 board15 windows contain glow.
Those empty windows are not observations of ignored touches. Run 6 fixes the start
timestamp to `touch.run_sent_s` and is the usable board8 comparison.

## Checks that can challenge the terminal-report interpretation

First use existing data: retrieve only existing raw frames for determinism trials
11 and 14, whose first four glow-mask IoUs are 0.95/0.95/0.95/0.93 but whose maximum
edges differ (~0.749 vs 0.781). Inspect the commanded final-point region through the
whole saved window against its own pre-touch pixels, with less restrictive colour
and brightness thresholds. A clear final-position trail in trial 11 would disprove
the scalar-edge classification of an unseen final position. No new gestures needed.
No final signal even with that check would still leave rendering versus input loss open.

Then isolate last-down-to-up spacing with identical earlier samples. Include a
~30 ms spacing condition if the 15 ms condition leaves some final points invisible:
15 ms is shorter than the ~16.7 ms display period. Compare board motion as well as
trail visibility; a more complete trail alone does not prove better game input.
In the 29-pop determinism run, seeing the final position does not alone predict the
trick: seven final-visible pops include three OLLIEs, three with no notice and one
landed shove-it; the other outcomes include both final-visible and shorter trails.

Reproduce: main checkout venv Python, script above, evidence root as its only
argument. The retained output is `ESP32-LATENCY-AUDIT-20261104/progress.json`.
An offline replay on November 29 reproduced the original analysis file byte for byte.
