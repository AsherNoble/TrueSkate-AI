# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).


## 2026-11-05 — Retain XR2: wired Ethernet can share a phone hub with Pico, pending parts test (XR2-WIRED-VIDEO-20261105)

- **Ran:** three parallel primary-source threads, read-only rig Ethernet/USB inventory, retained MJPEG payload calculation; no device or purchase actions.
- **Result:** Apple supports Lightning iPhone hubs/selected NICs; full Pico+NIC setup untested. Prior MJPEG used~22.5/6.9Mbps at~28fps. AirPlay can use Ethernet; existing screen apps avoid custom-build-first, but buffering/overlays remain.
- **Decision:** user retains XR2 and has powered hub, no NICs. Choose compatible phone NIC plus Mac NIC, then bounded coexistence/video check. Belkin Lightning Ethernet-only adapter loses Pico; no purchase or new phone. [Record](experiments/XR2-WIRED-VIDEO-20261105.md).

## 2026-11-05 — Pico live-video probe prepared; phone readiness/authentication pending (PICO-LIVE-VIDEO-20261105)

- **Ran:** approved read-only rig preflight and bounded MJPEG logger synthetic socket check; no phone gestures, recordings, flashes or service changes.
- **Result:** XR2 RemotePairing reachable; WDA/MJPEG unavailable, no active tunnel. Existing tunnel environment works but needs administrator authentication; phone/Pico topology unconfirmed.
- **Decision:** release booking while awaiting setup; rebook and capture moving baseline after readiness. Logger passed fragmented/repeated/changed-frame smoke; no video freshness result yet. [Record](experiments/PICO-LIVE-VIDEO-20261105.md).

## 2026-11-05 — Pico wait/receive conflict confirmed as a live-integration hazard (PICO-UART-SCHEDULER-AUDIT-20261105)

- **Ran:** retained kick-build metadata audit, pinned4.4.4 UART IRQ-handler tests and five host-native tests of actual unshifted replay send/loop code; no device actions.
- **Result:** default31 usable RX bytes (~2.69 ms at115200); full ring drops incoming bytes despite IRQ service. Injected USB busy blocks app service, produces catch-up submissions and advances contact state before acceptance. No current UART receiver or measured serial loss.
- **Decision:** preserve replay; propose separate bounded receiver/credit, timestamped queue and nonblocking USB state machine with explicit faults/lifts. Larger buffer alone is insufficient. Corrected prior32-byte/current-failure wording. [Record](experiments/PICO-UART-SCHEDULER-AUDIT-20261105.md).

## 2026-11-05 — Direct UART and Debug Probe simplify Pico-to-rig hardware (USB-HARDWARE-LINKS-20261105)

- **Ran:** three hardware research threads, manufacturer schematic/SDK checks, AU price checks and idle read-only rig inventory; no device/serial actions.
- **Result:** 3.3 V USB-UART directly into Pico removes ESP32 forwarding; Debug Probe adds SWD flashing while phone USB remains attached (A$17.30 before shipping). Rig is Intel Air/macOS14.8.5. Pico W is closest wireless option; live video remains separate/unmeasured.
- **Decision:** prefer preserving existing Pico output; use an available bridge, existing ESP32 for zero purchase, or optional Debug Probe. Inspect headers then propose bounded queue/receiver work. No wiring, flashing, purchases or training. [Record](experiments/USB-HARDWARE-LINKS-20261105.md).

## 2026-11-05 — Large trail offset is mostly a colour-mask artifact; USB live links separated (USB-CAUSE-AND-LIVE-PATH-20261105)

- **Ran:** reproduced Claude's estimator on existing USB footage; saturation-only sweep, native/bright-core checks on three attempts; expert-label comparison; double-reset/history audit; primary-source video/MCU research.
- **Result:** same first flick changes −7.62→−0.95 pt by changing only saturation cutoff120→100. Bright-core checks agree. Historical replay lies ~4 pt below expert visible glow; yaw cause unresolved. Double reset was an old workaround; second contact has no separate visible restart in three pairs.
- **Decision:** defer7 pt shift, preserve unshifted replay. Prefer existing ESP32→UART→Pico for ingress; video is separate (native offline recording works, MJPEG/AirPlay live need measurement). No rig/firmware/player changes. [Record](experiments/USB-CAUSE-AND-LIVE-PATH-20261105.md).

## 2026-11-05 — USB Pico digitizer on XR2: 20/20 tricks landed, 16 of them kickflips (ESP32-CADENCE-CONTROL-20261104)

- **Ran:** Pico (TinyUSB, the ESP32's touch descriptor) through the powered Lightning camera adapter on XR2, Zoom 1x; the board's own clock, 2 ms steps; 20 kickflip attempts with Pico reset taps; iOS screen recording.
- **Result:** resets 20/20 once lifts are sent at the last down position (lifting at 0,0 reads as sliding off the icon, so reset, which fires on release, ignored it; 0/2 when the contact is just dropped). Landed 20/20: 16 KICKFLIP, 4 HARD FLIP.
- **Decision:** USB removes the Bluetooth slips. Next: check USB trail offsets against commanded paths on XR2 and why 4/20 read as hard flips, then a like-for-like count against ESP32 board playback.

## 2026-11-04 — Slips happen inside the iPhone; the board can't prevent them (ESP32-CADENCE-CONTROL-20261104)

- **Ran:** Wi-Fi off on XR1 (20 kickflips + logged sweep); scripted flick skip vs hold (30 kickflips); ESP32 controller buffer log (`CLOG`) against bluetoothd arrivals (2,400 reports).
- **Result:** Wi-Fi off 17/20, skips unchanged. Skip 0/12, hold 9/12, exact 6/6. Buffers return on the phone's acknowledgement; reports that bluetoothd got 10+ ms late were acknowledged on time.
- **Decision:** ack-gated playback can't help; drop it. 17.5 ms board playback (~84%) is the executor's ceiling over Bluetooth; Model 2's closed loop has to absorb the rest. USB digitizer test pending.

## 2026-11-04 — Live path at 17.5 ms: lead ~85–90 ms, and the board must time the frames (ESP32-CADENCE-CONTROL-20261104)

- **Ran:** 20 interleaved kickflips on XR1 over a held 17.5 ms link: board playback vs rig-sent frames (the live player's way).
- **Result:** board 6/10, rig-sent 3/10 (flick skips 3 vs 6, all failed; rig loop up to 15–39 ms late). Command → moving trail 81–89 ms (board), 86–91 ms (rig). Board playback at 17.5 ms totals 35/42 across three runs; leftover skips fit random slips.
- **Decision:** live Model 2: 17.5 ms link, board-timed streaming, lead ~85–90 ms instead of 160 ms. Slips (~1 flick in 5) remain the next limit.

## 2026-11-04 — A 17.5 ms Bluetooth link makes the kickflip repeatable: 12/12 vs 3/12 (ESP32-CADENCE-CONTROL-20261104)

- **Ran:** A/B/C on XR1, 12 each, interleaved: A 15 ms board step/15 ms link; B 17.5 ms step/15 ms link; C the same bytes as B over a 17.5 ms link. Codex's run stopped at attempt 13 on a one-frame guard false alarm; resumed 13–35 unchanged. Plus trail-delay check per gesture (39 attempts).
- **Result:** landed A 3/12, B 8/12, C 12/12; all 10 displayed flick skips in A/B failed. Command → moving trail 71–79 ms for pushes, pop and flick alike (touch-down glow 65–180 ms).
- **Decision:** the 15 ms link vs 16.7 ms frame beat was the dice. Make 17.5 ms link + step the ESP32 default; measure the live path at 17.5 ms and recalibrate the live player's 160 ms lead (likely ~85 ms too early).

## 2026-11-04 — Camera-settle glow cutoff used the wrong resolution (ESP32-CADENCE-CONTROL-20261104)

- **Ran:** strict A/B/C preflight stopped before gameplay; one-reset, 20 s passive diagnostic; previous settle metadata audit; synthetic control checks.
- **Result:** stationary scene has 18 orange pixels at 414×896 but 2 at 207×448. The cutoff 15 belongs to the live reference size. Previous best-effort runs continued after no settle in 33/39 and 36/40 attempts.
- **Decision:** normalize the settle glow count to 207×448, retain threshold/motion/still-time limits; 22 tests pass. Restart identical-sample interval comparison in isolated staging. [Record](experiments/ESP32-CADENCE-CONTROL-20261104.md).

## 2026-11-04 — Displayed flick gaps predict failures (ESP32-FRAME-DELIVERY-20261104)

- **Ran:** recovered Claude's 39 XR1/Workshop attempts and reproduced trail progress; completed its 40-attempt interleaved 15/17.5 ms comparison, same routine and catch +30 ms, no phone logging.
- **Result:** first run: no inferred flick gap 24/25 upright, gap 2/14. Interleaved comparison completed 40/40: 15 ms 9/20 upright (clean 7/7, gap 2/13); 17.5 ms 17/20 (clean 17/18, gap 0/2). Granted intervals verified; glow remains a proxy.
- **Decision:** supersedes "visible delivery doesn't explain it". Keep 17.5 ms as a candidate; it also changes the flick from 6 samples to 4. Next isolate timing with identical command samples before changing live Model 2. Rig released; services loaded but configured for absent XR2. [Record](experiments/ESP32-FRAME-DELIVERY-20261104.md).

## 2026-11-04 — Same commands, ~55% landings: the spread isn't delivery we can see (SCENE-ROUTINE-20261102)

- **Ran:** the best plan (021 + 031's catch, catch +30 ms) by board playback on XR1: 4 sessions unlogged (6, 6, 10, 40 attempts) and 40 with bluetoothd logged; a flick sweep (−30…+30 ms). Per attempt: game frame repeats, pre-start and pop-time frames, routine start phase vs the game's frames, slipped reports.
- **Result:** landings 6/6, 0/6, 9/10, 21/40, logged 22/40. The game's frame rate is steady (2.5–4% repeats, same for landed/failed); the scene before the start is identical (0.02 diff) and at pop indistinguishable; start phase vs frames and pop/flick slips don't predict landing (pop slip 4/9 vs 18/31). Phone and rig wall clocks wander ~100 ms over 15 min, so per-attempt slot phase can't be read from logs.
- **Decision:** identical board commands land about half the time, and nothing in the visible delivery explains which; open-loop timing precision has hit diminishing returns. A closed-loop Model 2 that reacts to the board is the way to absorb it.

## 2026-11-04 — The kickflip's catch window is ~+15 to +90 ms wide; jitter is not the problem (SCENE-ROUTINE-20261102)

- **Ran:** routine 021 + 031's catch (landed 3/3 on 2026-11-02 when the rig sent 8 ms frames) played by the board at 15 ms on XR1 after reset + settle: one report slipped a slot at pop / flick / catch (34 attempts), then the whole catch shifted 0–90 ms (36 attempts). Landed = board upright afterwards (red-graphic check, matches eye reading).
- **Result:** as labelled 1/15. Catch +15 ms 5/14; +30 6/6; +30 to +90 ms 17/24. One slipped pop report 3/9, flick 0/8. The 8 ms rig stream of 2026-11-02 backlogged the board, which delayed its catch: likely why it landed.
- **Decision:** the outcome tolerates tens of ms around a constant offset; the slot wait (0–15 ms) and 3–8% one-slot slips sit inside it. Slot-locked delivery is not needed for the kickflip; calibrating the constant offset is. Next: same sweep on pop timing, then build the offset into replays/Model 2's executor.

## 2026-11-04 — Where ESP32 touch latency varies: a 15 ms slot, random slips, the game's frame (SCENE-ROUTINE-20261102)

- **Ran:** phone-side logs per process (pymobiledevice3 `syslog live --pid`: bluetoothd, BTLEServer, backboardd) during board-played ramps and no-touch slot sweeps on XR1; slow ramps with a decoded glow edge; Codex's candidate firmware (CANCEL fix, TLOG) plus `TXP`/`CONN` commands (branch codex/latency-predictability).
- **Result:** every report arrives; each waits for the next 15.000 ms slot (wait 0–15 ms, fixed for seconds: board and phone clocks agree to <60 ppm). 3–8% of reports slip one slot (+15 ms) at random (not phase-, power- (−12/+9 dBm) or latency- (0/4) dependent; rate varies by run). Phone adds ~5 ms to backboardd. The game's glow fades in (~100–200 ms), so glow onset is not touch arrival; moving reports show a steady delay consistent to ~±4 ms across ramps. backboardd debug logging slows the game ~1 s and even bluetoothd-only logging adds ~10 ms: no phone logging while timing matters. iOS refuses 11.25 ms; re-requesting latency 0 is accepted.
- **Decision:** remaining unpredictability = slot phase + random slips. Testing whether a one-slot slip changes a known-good kickflip (021 + 031's catch) before building slot-locked delivery.

## 2026-11-04 — The game looks deterministic; the trick follows small input differences (SCENE-ROUTINE-20261102)

- **Ran:** the ESP32 now plays a queued gesture on its own clock (Q/RUN, 15 ms step, 0.3 s warm-up; `LiveTouch.play`). Same pop 29× on XR1 after reset + settle, 6 no-touch controls; tricks read by eye (the trick reader invented combos at 414×896).
- **Result:** board timing exact (<0.1 ms late), but touch onset sd still 13.6 ms and 8/29 pops' glow stalls 2 frames then jumps (later phone logs: that is how the game draws a new touch, not late delivery). Outcomes: nothing 16, OLLIE 5, FAKIE OLLIE 4, FS POP SHOVE-IT 2 landed / 2 failed. The 10 closest-input pairs got the same trick 9/10 (chance 34%); 3 of the 4 FAKIE OLLIEs and both failed shove-its were stall pops, while smooth pops gave nothing or OLLIE. No sign of engine noise: the trick follows what differs in the received touch, still unidentified.
- **Decision:** treat True Skate as deterministic enough; the remaining spread is delivery. Playback steps of 20/30 ms (off the 15 ms slot) didn't help onset (sd 10.8/15.2 vs 11.0 ms; they also cut the pop's last samples, so their path timings don't count), so 15 ms stays; that's near the slot + frame floor (~6.5 ms). Next: move live Model 2 to board playback so rig load stops moving its timing.

## 2026-11-04 — The ESP32 doesn't repeat a gesture; a cold Bluetooth link is most of it (SCENE-ROUTINE-20261102)

- **Ran:** operator declined self-practice and the critic for now ("the architecture is wrong" stays open). Label replays on the iPhone 11 (ESP32 only worked after a full power cycle and Zoom engaged at 1x). One pop from 025 repeated 61× after reset + settle (iPhone 11, raw 414×896 frames, phone frame times, no-touch controls); XR1 timing runs (send rate, idle vs warm link, firmware asking 15 ms with a 7 s timeout per Apple ADG R32).
- **Result:** same pop command → OLLIE 30, nothing 18, FS 180 failed 4, pop shove-it 3; no two pops drew the same touch (best glow overlap ~0.35), so game determinism stays untested; closer inputs gave closer outcomes. Touch onset after send ranged 78–195 ms on the 11 (phone time; capture not the cause). On XR1: send rate changes nothing; a link kept busy for 0.3 s first halves onset jitter (sd 25 → 11 ms; path crossing sd 6.8 ms) and stops the start of the gesture being squashed. iOS grants 15 ms (latency 4), refuses 11.25 ms.
- **Decision:** every ESP32 player keeps the link warm (the live Model 2 sender already does; replays didn't). Rerun the determinism test warm on XR1.

## 2026-11-03 — Whole-plan flow planner fixes the stuck pop; live play still sporadic (SCENE-ROUTINE-20261102)

- **Ran:** plan-07 = flow matching writes each 32-frame plan at once (no previous-frame answer to copy; FAST, Diffusion Policy, pi0); plan-08 + held finger planned relative to its position; live-13 (plan-07), live-14/15 (plan-08, fresh vs shared starting noise).
- **Result:** offline plan-08 passes: pop/flick/catch 29/22/28 of 29 (plan-06 6/3/0), jump p95 7.3% (operator 7.7%), push counting holds. Live: lifts and keeps playing, 3 pushes and a rough pop + flick (operator), one fluke kickflip and nightmare flip (live-13), pop shove-its; still sporadic. Consecutive plans disagree on 14–20% of shared frames (4–8% with shared noise, which misses pushes offline). Decisions 28–33 ms live. The existing trick reader reads landed/failed tricks from the live clips.
- **Decision:** proposed self-practice on the rig with automatic trick labels.

## 2026-11-03 — plan-06: smooth gestures, but the pop is never lifted (SCENE-ROUTINE-20261102)

- **Ran:** plan-06 = plan-05 + `motion` (97 epochs, 45 min L4); offline check and push-deletion probe on best (epoch 10) and last; XR1 live-12 with last.
- **Result:** jump p95 5.2% offline, ~5% live (operator 7.7%, plan-05 12.9%); last still counts pushes (best does not). Press/lift F1 collapsed after epoch 10 (0.21 → 0.01). Live 5/5: 2–3 pushes, a clean pop (operator), then the pop finger is never lifted: held 4.5–5 s, pinned at the screen edge, plus one-frame second-finger blips ("teleporting"). Offline pop 6/29, flick 3/29.
- **Decision:** proposed plan-07 with presses and lifts weighted up in the loss.

## 2026-11-03 — Smooth live frames; plan-05 counts pushes but jagged gestures, no kickflip (SCENE-ROUTINE-20261102)

- **Ran:** plan-05 (frames of random chunks blanked in training) and live XR1 runs live-06..11; no-model ESP32 probes (holds, second-contact blips, resets); capture timing with and without the model.
- **Result:** deleting pushes from its history now makes it push (pop before). Live: 3 pushes then not a kickflip (one pop shove-it, operator). "Dead input" did not reproduce off-model; the planner's 42 ms decisions stalled capture delivery (worst 1% 166 ms, 13–48% repeated frames vs 0% in training). Incremental context + 12-frame plans: 12–16 ms, 0 dropped, 0–5% repeated, 0/5 dead. Plans themselves are stair-stepped (0.30, 0.30, 0.53, 0.53…), labels are smooth.
- **Decision:** plan-06 predicts a held finger's per-frame move (`motion`); pass = offline jump p95 near the operator's 7.7%, push count still used.

## 2026-11-03 — Failed attempts don't stop the flailing; the planner ignores its own touches (SCENE-ROUTINE-20261102)

- **Ran:** plan-04 = planner + attempt-outcome input (160 landed, 37 failed: 23 operator, 14 ESP32 replays labelled from sent touches); offline check, then XR1 live-05. Probe: at the decision that plans the pop, delete pushes from the touch-history input, frames unchanged.
- **Result:** offline as plan-03 (still push 36/36). Live: a few pushes, >3 pushes in one clip, barely a kickflip attempt; one of 3 episodes dead input again (bridge OK every frame). Probe: deleting 1-2 pushes leaves the planned pop where it was (0.04 from it); only an empty history moves it toward a push. It reads the routine's phase from the screen.
- **Decision:** train with random chunks' frames blanked so the touch history must carry the phase (plan-05); pass = deleted pushes make it plan a push. Then the dead input.

## 2026-11-03 — Planning Model 2 pushes live; presses must be sampled (SCENE-ROUTINE-20261102)

- **Ran:** planner (causal transformer context, GRU writes the touch plan frame by frame after the 10 committed frames, own plan length); targets cover only the touch under way or due before the next decision; red-team fixes (exact timeline lookups, select on presses/lifts); 145 train clips (+50 plain). Offline closed-loop check, then XR1 via ESP32 (live-03, live-04).
- **Result:** thresholded at 0.5 it never presses (a press is a rare per-frame event; p ≤ 0.13). Drawing presses (holds/lifts thresholded): still-board push 36/36, median 6 touches/routine (operator 6), most pushes/pops/flicks/catches matched, mid-touch jumps 10% vs operator 7.7% (old model 17.5%). Live: whole pushes then presses on the tail, no pop yet; 2 of 8 episodes registered no touches at all (digitizer), one session ended on the safety guard.
- **Decision:** keep sampled presses; operator verdicts on live-03/04; chase the intermittent digitizer drop before more live runs.

## 2026-11-02 — Model 2 v2 plays live on XR1: pushes, but the board turns (SCENE-ROUTINE-20261102)

- **Ran:** v2 (3-frame decisions, 128-cell positions) on 99 old + 33 plain-deck routines (rainbow grip dropped: Model 1 split 30/56 catches); Modal L4, epoch 140 kept (runs cut by laptop sleep; checkpoint choice fixed to score decoded touches). Live XR1 via ESP32, 5 runs plain, 5 with a press/release hold (down >0.5, up <0.3).
- **Result:** offline, it pushes from a still board 26/26 and times pop/flick/catch on footage (median 0–16 ms). Live, it pushes ~1.5 s after reset, but touches flickered (down probability ~0.5); with the hold, pushes are whole, yet the board turns sideways after them in most runs; one run popped and the board came down upside down. No kickflip.
- **Decision:** more plain routines from the operator (recording now), retrain within the $6, keep the hold; find out why live pushes turn the board.
## 2026-11-02 — On the XR the board comes round later; a copied catch is too early (SCENE-ROUTINE-20261029)

- **Ran:** ESP32 on XR1: 021 with 025's or 031's catch (each ~115 ms later than 021's own), 8 tries. Offline: catch and pop/flick speed features on the footage; catch onsets re-checked with sequential decoding and ffprobe frame times.
- **Result:** operator: later borrowed catches land 5/6; 021's own 1/3. Catch labels match the operator: board grip-up ~25–40 ms before the labelled catch, glow at 0–+25 ms (055, 056, 060, 031). A first offline pass reporting catches 60–200 ms early was a frame-seek error (OpenCV seek by time). Pop/flick speed, length and gaps don't separate landed from failed. The game's trick text called two landed kickflips "HARD FLIP".
- **Decision:** labels are right; replayed on the XR the board comes round later than in the operator's run, so a catch copied at the operator's time arrives early. No label re-timing. Model 2 must time the catch from the board on screen (its design); build v2 on the existing labels plus fresh-deck clips.
## 2026-11-02 — Landed labels land again; label accuracy doesn't separate them (SCENE-ROUTINE-20261029)

- **Ran:** ESP32 on XR1, labels 025 and 031 ×5 each, alternating; offline label-vs-trail distance on the operator footage (13 routines) and floor glow brightness, iPhone 11 vs XR1.
- **Result:** operator: 7/10 landed (025 3/5, 031 4/5; with the first run 4/6, 5/6) vs 0/8 for the other labels. Pop labels sit 1.1–1.4% and flicks 0.6–1.2% from the trail, landed and failed alike (~1% resolution). Floor glow is identical on both phones (V95 216–228); the dimmer glow seen earlier was the dark worn deck.
- **Decision:** the outcome is mostly fixed by the label, not chance, but by something finer than ~1% or outside pop/flick position. Next: the catch (long, steered, 4-segment fit flagged) and the speed profile within pop and flick.

## 2026-11-02 — Labelled timing via ESP32 lands 2/10; WDA timing was not the main loss (SCENE-ROUTINE-20261029)

- **Ran:** ESP32 BLE digitizer on XR1 (after engaging Zoom once: three-finger double-tap in and out) replaying the same 10 routine labels plus the control at their labelled timing (8 ms frames, max send 11 ms). Glow-vs-path offsets measured from the recordings.
- **Result:** operator: labels 2/10 (025, 031; WDA landed 023 only); control fails (lands 19/19 via WDA, so it was tuned to WDA's spacing). ESP32 touches sit 0.6–1.4% of the screen from the sent paths, bias ≤0.2% (WDA 1.9%, +1.1% x); positions are not the problem.
- **Decision:** neither the executor nor WDA gaps explain the failures; open-loop replay of the operator's steered kickflips fails either way. Next: repeat 025/031 to see whether a landed replay lands again (deterministic) or by chance.

## 2026-11-02 — Accurate routine kickflip labels land 1/10 when replayed on the XR (SCENE-ROUTINE-20261029)

- **Ran:** XR1 WDA replay of Model 1 (epoch 46) labels from 10 more landed operator routines (3 pushes + kickflip), plus the proven control; deck repaired. ESP32 replay on XR1 attempted.
- **Result:** operator: control landed, labels 1/10 (023; others fail, upside down). With 2026-10-29: 2/13. Label timing matches the control (pop→flick ~0.11 s vs 0.13 s); flicks run much further (end x 0.76–0.91 vs 0.72). ESP32 paired to XR1 (connected, pressing) but XR1 shows no touch at all on a 60 fps recording, Zoom on at 1x.
- **Decision:** overlays (`label-overlay/`) put pop, flick and catch labels on the operator's trails, landed and failed alike: labels are right. WDA is the loss: each request takes ~420 ms, so pop→flick starts 417–427 ms apart (labels 217–254) and the catch comes earlier than labelled in 7/10. Next: ESP32 replay (XR1 still shows no touches after a restart).

## 2026-10-31 — Without still-start: first model that would push on XR frames (SCENE-ROUTINE-20261029)

- **Ran:** `chunk-03`, A's settings without the still-start hold (L4, 40 min cap; last October credit). Same offline still and live-replay tests, plus a still frame from XR1 after its deck repair.
- **Result:** best epoch 110 (overfits after): validation loss 0.668, down F1 0.69, position error 0.087 — worse than A (0.569), so the hold also regularised. But it pushes from a settled still frame 19/19 (0.6–2.9 s), reaches 0.59–0.69 on all 10 recorded XR2 episodes (chunk-01 ≤0.50, A ≤0.28) and pushes at 1.7 s on the XR1 still frame. October Modal spend ~US$30 of the free 30.
- **Decision:** chunk-03 is the live candidate; run it on XR2 when it is reconnected (digitizer is paired to XR2). Fresh-deck clips remain the real fix; train them from scratch without the hold, or with a fixed hold.

## 2026-10-31 — Still-start augmentation: better validation, never pushes from stillness (SCENE-ROUTINE-20261029)

- **Ran:** three capped L4 runs from chunk-01's data, all holding the board still 0.5–3 s before the first touch: A longer (232 epochs), B bigger (5.7M parameters), C plus strong colour/position changes (82 epochs, too slow). Offline closed-loop test: hold the frame before the operator's first touch still for 6 s.
- **Result:** A best on validation (loss 0.569 vs 0.678, down F1 0.73 vs 0.62, position error 0.072 vs 0.087). But chunk-01 pushes from a settled still frame (19/19, after 1.7–2.9 s) while A pushes 1/19, B 0/19: with a random wait, the push probability spreads to 0.1–0.3 per decision and never crosses the 0.5 threshold. Live XR2 replay: A ≤0.28, chunk-01 ≤0.50 — the worn-deck mismatch stays the main live blocker.
- **Decision:** keep A as the starting checkpoint. A human's wait before pushing is arbitrary, so start touches by sampling that probability instead of a fixed 0.5 threshold (proposal to operator). Fresh-deck clips are still needed.

## 2026-10-29 — First trained chunked Model 2 live: never touches (MODEL2-LIVE-TOUCH-20261029)

- **Ran:** `chunk-01` on Modal L4 (120 epochs, 15 min); 2×5 live 6 s episodes on XR2 (settle 3 s, then 0.1 s).
- **Result:** validation down F1 0.62 (precision 0.77, recall 0.52), position error 0.087 of the screen. Live: finger-down probability peaked 0.47, then 0.49–0.50 when play started during the post-reset camera settle; zero touches. Offline the same loop on validation clips touches at 0.96–0.99; a still training frame reaches only 0.42. Training clips: iPhone 11 with a maximally worn deck graphic, every clip starting mid-settle; XR2 shows the same graphic fresh.
- **Decision:** operator repairs all three decks and records 100–200 fresh routines starting after the camera settles; retrain and rerun. Later, rotate the operator's few deck graphics like parks.

## 2026-10-29 — Chunked Model 2 and a WDA-free live stack on XR2 (MODEL2-LIVE-TOUCH-20261029)

- **Ran:** 60 fps USB capture (`scripts/ops/ioscap`), frame-only guard and stuck check, digitizer reset tap, per-frame touch-state dataset from 98 routines (79/19), chunked transformer Model 2, live player smoke runs with a 1-epoch checkpoint.
- **Result:** command→visible 110–199 ms in the capture vs 209–338 ms in WDA's stream; 12 ms decisions on the rig; 3×6 s episodes ran 360/360 frames with no stops. Capture wedges XR2's WDA (agent restart kills True Skate); SSH-launched rig processes overshoot sleeps by ~150 ms. Guard is Workshop-only (11/13 other-park frames wrongly rejected).
- **Decision:** live sessions stop the services agent and launch the player via `gui_run` after the capture; train `chunk-01` on Modal, then judge live episodes.
