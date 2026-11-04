# ESP32-FRAME-DELIVERY-20261104

Question: do differences in the displayed flick explain identical commands landing differently?
Result: displayed flick gaps predict failure; the 17.5 ms playback setting gave 17/20 upright, versus 9/20 at 15 ms.
Decision: the earlier claim that visible delivery cannot explain the spread is superseded.
Next step: separate Bluetooth timing from command resampling before changing live Model 2.
Link: executor → game outcome; reliable touch delivery is needed to interpret live Model 2 failures.

## Existing run recovered from the Claude session

Explore, Workshop, XR1, ESP32 queued playback, no phone logging. Evidence ID:
`SCENE-ROUTINE-20261102`, directory `kick-frames-1/`. Routine 021 supplies
the pushes/pop/flick, routine 031 supplies the catch, shifted another +30 ms.
The board sends every 15 ms after 0.3 s of no-finger reports.

The capture's 15-minute cap left 39 of the planned 40 attempts. The existing
red-deck detector classified 26 landed and 13 upside down. These are automated
upright-board verdicts, not new operator judgements or verified trick names.

Claude's analysis probes the rendered trail every 2 ms along the commanded path,
clusters first brightenings by displayed frame, and estimates which command
sample the furthest brightening represents. It drops probes more than 30 ms
from the gesture's median lag. A gap means adjacent displayed trail positions
span at least two estimated board reports.

| Rendered flick pattern | Upright afterwards | Upside down |
|---|---:|---:|
| No inferred report gap | 24 | 1 |
| At least one inferred report gap | 2 | 12 |

Of the gap attempts, 12 have a jump over a roughly 17 ms displayed-frame gap
(2 landed, 10 failed); two span a roughly 33 ms frame gap (both failed).
Changing the report-index rounding offset from 0 to 0.4 leaves the grouping
unchanged. A faster reader reproduces all 39 verdicts and all original pop/flick
probe times (numerical differences below 0.000001 ms).

This is an association selected during exploration. The glow is not a receipt
for a delivered touch report: rendering, probe errors and game state remain
possible explanations. It does not establish packet loss, engine noise or
which part of the phone pipeline causes the gap.

## Completed playback comparison

`kick-frames-2/` alternates 20 attempts each at:

| Condition | Board report step | Granted Bluetooth interval | Upright afterwards |
|---|---:|---:|---:|
| Baseline | 15 ms | 15 ms, latency 0 | 9/20 |
| Slower | 17.5 ms | 17.5 ms, latency 0 | 17/20 |

All 40 attempts completed normally. Connection acknowledgements match each
condition for all 20 attempts, with no parameter changes during playback.
Maximum board scheduling lateness was 70 µs (15 ms) / 56 µs (17.5 ms);
this measures scheduling, not receipt at the phone. No phone logging was enabled.

The earlier flick association repeats in this separate run:

| Setting | No inferred flick gap: upright | Inferred flick gap: upright |
|---|---:|---:|
| 15 ms | 7/7 | 2/13 |
| 17.5 ms | 17/18 | 0/2 |

The slower setting both reduces inferred flick gaps and improves the observed
outcome. It remains a combined timing-and-sampling intervention.

Both use the same continuous plan and catch +30 ms, with reset/settle before
each attempt. This tests the combined playback setting: sample locations,
touch-downs and lifts also change. In particular, the 78 ms flick has six down
samples at 15 ms versus four at 17.5 ms. At 17.5 ms its first down sample is
13 ms after labelled onset and its last is 12.5 ms before labelled end;
at 15 ms these offsets are 3 ms and 0 ms. A landing difference alone cannot
isolate the Bluetooth interval.

## Evidence and reproduction

Bulk files stay under `/Users/ashernoble/TrueSkate-evidence/` on the laptop
and `/Users/training-server/trueskate-evidence/` on the rig, under the evidence
ID above. Original scripts and outputs are retained there; temporary local
copies are in the worktree's `tmp/claude-latency-handoff/`.

- `kick-frames-1/`: command metadata, NPZ outcome frames, per-attempt JPGs and
  frame times, `recv.json`, `sync.json`, `sync_catch.json`.
- `kick-frames-2/`: all raw NPZ/JPG frames remain on the rig. Laptop has command
  metadata, plan, granted connection parameters, `analysis.log`,
  `recv-handoff.json`, `pattern.log` and the analysis script.
- `kick-frames-2/player-completion.txt`: normal `ALL_DONE` and per-attempt counts.
- `esp32-trace/`: earlier phone-log and Bluetooth-parameter experiments.

## Cleanup and recommendation

Player and temporary USB capture exited. The player's normal cleanup lifted
touches and restored the granted 15 ms link. Booking closed and busy lock released.
The normal services launch agent was reloaded, but its configuration selects the
absent XR2 and the launcher exits 1; XR1 WDA port 8100 is unavailable. This is
separate from ESP32/USB execution. No WDA build/restart or XR2 commands were issued.

Keep 17.5 ms as a promising combined playback candidate, not a proven latency
fix or a live Model 2 default. Next compare identical command samples at two
Bluetooth intervals, with matched endpoints/lifts. That separates sample-path
changes from delivery timing, and tells us which executor change Model 2 needs.
Do not attribute the remaining failures to irreducible game noise on this evidence.
