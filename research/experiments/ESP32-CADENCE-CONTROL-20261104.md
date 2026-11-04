# ESP32-CADENCE-CONTROL-20261104

Question: did the slower playback help through Bluetooth cadence or changed touch samples?
Result so far: the first strict preflight exposed a resolution bug in camera settling; fixed and tested, controlled run under way.
Decision: preserve identical samples for the interval comparison; do not infer packet loss from a displayed gap.
Next step: finish A/B/C, then follow the factor that changes the outcome.
Link: executor → game outcome; separate delivery faults from Model 2's decisions.

Explore. The operator explicitly requested continued research and useful parallel
agents on 2026-11-04. No training, spend, firmware flash or WDA rebuild.
Preceding result: [15/17.5 ms combined comparison](ESP32-FRAME-DELIVERY-20261104.md).

## Controlled comparison

36 attempts, twelve per condition. Order: `ABC BCA CAB CBA ACB BAC`, twice.
At most 22 minutes of playback work; USB capture capped at 25 minutes.

| Condition | Board step | Requested Bluetooth interval | Command samples |
|---|---:|---:|---|
| A | 15 ms | 15 ms | Original six-sample flick |
| B | 17.5 ms | 15 ms | Four-sample flick |
| C | 17.5 ms | 17.5 ms | Exactly the same serialized commands/times as B |

B versus C isolates the requested link interval; A is a concurrent baseline.
All use routine 021 with 031's catch, shifted +30 ms. A/C serialize exactly as
in the previous comparison. Actual grants are checked against the bridge log.
All paths retain the usable-region checks. Foreground/capture failure cancels
playback; failure to settle stops the run. An interrupted run is diagnosed,
not silently skipped or automatically retried.

Before/after each playback, idle `CLOCK` brackets and `TLOG` collect board
scheduling, notification-call durations and statuses. TLOG does not establish
phone receipt. No phone-side logging is enabled during outcome measurement.

If B and C both improve on A, test changed gesture geometry next. If C improves
on B, investigate link/display cadence with the fixed samples. If A changes
substantially from earlier sessions, retain the concurrent comparison and
investigate starting state before interpreting historical differences.

## Camera-settle bug found during preflight

`kick-frames-3/` stopped before its first gameplay attempt: the strict runner
received `None` from the existing best-effort `wait_settled`. Earlier runs had
continued after this in 33/39 and 36/40 attempts, respectively.

A bounded passive diagnostic (`settle-diagnostic-1/`) sent one guarded reset,
then observed for 20 seconds. The scene was stationary but contained 18 orange
pixels at 414×896, versus 2 at the live player's intended 207×448 resolution.
The 15-pixel cutoff was being applied to the larger capture. Waiting longer
does not remove fixed orange scenery/HUD content.

The fix normalizes only the settle glow count to 207×448. The threshold of 15,
motion threshold 0.5, still duration 0.3 s and five-second window are unchanged.
On diagnostic samples, the corrected criterion first passes 4.01 s after reset;
the larger unnormalized count is still 17 there. Gameplay/closed-capture guards
are unchanged. The normal live player's existing best-effort fallback is unchanged;
the experiment runner requires a positive settle result.

Tests: 22 passed across reference-resolution settle checks, live touch, capture
and foreground guards. Synthetic still scenes pass at 207×448, 414×896 and
828×1792; visible glow and motion still block settling. Runner checks also cover
exact serialized samples, order balance, cancellation and telemetry integrity.

The corrected code is staged only in isolated `kick-frames-4/`, not deployed
over the stable release. Cleanup waits briefly between closing the original
bridge session and opening a restoration session, so the earlier CANCEL reply
does not race the new HELLO. ABORT replies are still errors.

## Parallel offline findings

- Outcome verdicts in the 39-attempt run agree across seven reasonable reading
  times. Independent orange-edge extraction finds nine large displayed jumps;
  all nine attempts failed. This supports a rendered discontinuity, not a receipt
  for delivered touches. Detailed audit stays in the evidence folder.
- Resampling changes more than cadence: the pop's sampled path grows 16%, the
  flick's shrinks 30%, and the flick down window shortens 20 ms. Coordinate
  rounding contributes less than 0.05 pt. These are plausible recipe changes.
- A simple perfect-delivery model gives displayed report gaps even with no loss:
  40% for A, 16.6% for B, zero for C, across relative board/link/display phases.
  It assumes next-slot delivery and a newest-position 60 Hz renderer. These are
  mechanism demonstrations, not forecasts or evidence of the game's implementation.

Arduino's successful notification callback follows an asynchronous stack
submission, rather than phone receipt ([pinned Arduino source](https://raw.githubusercontent.com/espressif/arduino-esp32/3.3.8/libraries/BLE/src/BLECharacteristic.cpp)).
Bluetooth permits multiple packets within a connection event, so one report
per interval is not a specification limit ([Bluetooth SIG primer](https://www.bluetooth.com/bluetooth-le-primer/)).
Apple documents coalesced touch samples, but this does not establish this game's
handling of the BLE/Zoom path ([Apple documentation](https://developer.apple.com/documentation/uikit/getting-high-fidelity-input-with-coalesced-touches)).

## Evidence

`SCENE-ROUTINE-20261102/` on the rig holds `kick-frames-3/` (stopped preflight),
`settle-diagnostic-1/` and `kick-frames-4/` (controlled comparison), with original
runners, launchers, source snapshot, metadata, raw frames and analysis outputs.
Laptop audit folders are `flick-gap-audit/`, `delivery-research/` and
`delivery-control-design/` under the same evidence ID. Temporary working copies
remain in this worktree's `tmp/` until the branch merges.
