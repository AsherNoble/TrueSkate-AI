# ESP32-FRAME-DELIVERY-20261104

Question: do differences in the displayed flick explain identical commands landing differently?
Result: in 39 XR1 attempts, a flick without an inferred report gap landed 24/25; with a gap, 2/14.
Decision: the earlier claim that visible delivery cannot explain the spread is superseded.
Next step: finish the already-running interleaved 15/17.5 ms playback comparison.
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

## Playback comparison inherited while running

`kick-frames-2/` alternates 20 attempts each at:

| Condition | Board report step | Requested Bluetooth interval |
|---|---:|---:|
| Baseline | 15 ms | 15 ms, latency 0 |
| Slower | 17.5 ms | 17.5 ms, latency 0 |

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
- `kick-frames-2/`: command metadata and capture frames for the interval comparison.
- `esp32-trace/`: earlier phone-log and Bluetooth-parameter experiments.

Recommendation pending the active comparison: keep investigating visible flick
continuity before attributing the landing spread to irreducible game noise.
