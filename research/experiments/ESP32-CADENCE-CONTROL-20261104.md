# ESP32-CADENCE-CONTROL-20261104

Question: did the slower playback help through Bluetooth cadence or changed touch samples?
Result: the link interval decides it. Landed A 3/12, B 8/12, C 12/12; every displayed flick skip in A and B failed (0/10).
Decision: make the 17.5 ms link plus a 17.5 ms board step the ESP32 default for replays and live Model 2.
Next step: measure the live (rig-sent) path's trail delay at 17.5 ms, recalibrate the player's 160 ms lead, then a live run.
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

## Result (36/36 attempts, 2026-11-04)

Attempts 0–12 ran in `kick-frames-4/`. A one-frame false "gameplay not visible" stop after
attempt 12 (that frame and the screen afterwards pass the same guard) ended it. The same
runner resumed attempts 13–35 in `kick-frames-4b/` with the same order, payloads and guard.
Every 17.5/15 ms request was granted and logged; cleanup restored 15 ms.

| Condition | Landed (upright check) | Displayed flick skip: landed | No skip: landed |
|---|---:|---:|---:|
| A 15/15 | 3/12 | 0/7 | 3/5 |
| B 17.5 board / 15 link | 8/12 | 0/3 | 8/9 |
| C 17.5 / 17.5 | **12/12** | 1/1 (likely a misread) | 11/11 |

C beats A (Fisher p < 0.001) and B, whose command bytes are identical (p ≈ 0.09 alone;
with the earlier run, 17.5 ms totals 29/32 vs 12/32 at 15 ms). Fewer samples (B) reduce
the skips, and the 17.5 ms link removes them. This fits the beat mechanism: a link slower
than the 16.7 ms frame never delivers two reports into one frame, while 15 ms does every ~150 ms.
Skips come from trail progress (`kick_recv.py`/`kick_pattern.py`, Claude scratch copied to
`SCENE-ROUTINE-20261102/esp32-trace/`), a rendered proxy for what the game read.

## Follow-up: live path at 17.5 ms (`kick-frames-5/`, 20 attempts, interleaved)

Same routine over a 17.5 ms link held throughout (bridge log): board playback vs the rig sending
each frame itself at 17.5 ms, as the live player does.

| Path | Landed | Flick skip: landed | Command → moving trail (median, push/pop/flick) |
|---|---:|---:|---|
| Board clock | 6/10 | 0/3 | 81 / 81 / 89 ms |
| Rig-sent frames (loop up to 15–39 ms late) | 3/10 | 0/6 | 91 / 88 / 86 ms |

Board playback at 17.5 ms now totals 35/42 over three runs; its remaining skips (7/42 flicks) fit
the random one-slot slips (3–8% per report, ~20% of 4-report flicks). Rig-timed frames add
their own jitter and skip twice as often. So live Model 2 needs the board to time its frames
(the rig streams states a little ahead; the board plays them on its clock), and its command
lead should be ~85–90 ms, not 160 ms.

## Follow-up: what a slip is, and whether the board can prevent it

- **Wi-Fi off (phone, operator):** 17/20 landed; flick skips 3/20 (all failed) vs 7/42 before;
  logged doubled slots 4.3% at 17.5 ms, 3.0% at 15 ms (Wi-Fi-on sessions 3.5–10%). No clear gain.
- **Scripted flick slips (`kick-frames-7/`, 6 each):** exact 6/6; skip (repeat, then jump) at
  report 1 or 2: 0/12; hold (repeat, then everything one slot later) at report 1: 6/6, at
  report 2: 3/6 (two of the failures also had a natural skip). A skip is fatal; a hold mostly isn't.
- **Controller credit log (firmware `56c3f971` on `codex/latency-predictability-20261104`, `CLOG`;
  `esp32-trace/credit-1/`, 4 × 600 no-finger reports with bluetoothd logged):** the controller
  frees a report's buffer only on the phone's link-layer acknowledgement, at a fixed time one
  event later (spread ±0.3 ms). 1–2% return one interval late (lost acknowledgement, resent),
  yet those reports reached bluetoothd on time. The ~3% that reached bluetoothd 10+ ms late
  were all acknowledged on time. **Slips happen inside the iPhone after the radio delivered
  the report**, so the board cannot see them, and acknowledgement-gated playback cannot turn
  them into holds. Not built.
