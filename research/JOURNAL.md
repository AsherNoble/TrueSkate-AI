# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).


## 2026-11-16 — Checked Pico trajectory and stricter training admission (PICO-CORPUS-CORRECTED-20261116)
- **Ran:** reconstruct scheduled 60 Hz knots through receiver 2 ms conversion; production compression/hold/contact/bundle regressions; stricter fits on the three reviewed recordings.
- **Result:** all real state changes match within 8 µs; source contacts survive frame sampling. Three reviewed recordings fail automatic admission (4–6 consistent anchors, requires 8). Versioned bundles bind label/frame contents and reject legacy admission.
- **Decision:** retain original labels/checkpoints and three visual approvals; rebuild a separate corpus locally with explicit refusals. No collection, phone actions or paid training. Corpus completion pending.

## 2026-11-16 — Red team breaks Pico label generalization (PICO-ALIGN-REDTEAM-20261116)
- **Ran:** four independent offline code/synthetic attacks, scoped to alignment and adjacent code; parent reproduced all main failures.
- **Result:** valid hold smears by 101.4 points; contradictory observations can report zero scatter; static background passes; normal builder still selects old labels and its identity ignores changed contents; a short second-finger event can evade clip admission.
- **Decision:** no corpus promotion/training yet. Fix shared path reconstruction, fitter admission and versioned training integration; retain three real clip approvals. All prior training being affected is unproven. [Audit](experiments/PICO-ALIGN-REDTEAM-20261116.md).

## 2026-11-16 — Operator approves continuous-path labels (PICO-MOVING-ALIGN-20261116)
- **Ran:** read v3 export for the same three clips; confirmed temporary reviewer stopped. No fresh fitting, collection or training.
- **Result:** all three marked OK, each with “Zero perceptible lag”. Offsets were fitted automatically; continuous sampling interpolates reported positions within contacts, with no manual timestamp or position edits.
- **Decision:** retain v3; recommend applying the same fitter/sampler to a separate corpus candidate, keeping refusals and original labels. Three reviewed clips do not establish whole-corpus quality. [Record](experiments/PICO-MOVING-ALIGN-20261116.md).

## 2026-11-16 — Operator rejects endpoint v2; fix sampling mismatch (PICO-MOVING-ALIGN-20261116)
- **Ran:** read three exported faults, confirmed viewer stopped; inspected consecutive native frames; compared continuous fitter against stepwise output.
- **Result:** clip 1 had seven repeated-position moving pairs; interpolation changes some positions by up to 67 screen points across the three clips. Offset unchanged; residual visual mismatch remains in places.
- **Decision:** v2 rejected, corpus/training unchanged. v3 interpolates only within a contact, retaining holds/lifts; same clips prepared for human review. [Record](experiments/PICO-MOVING-ALIGN-20261116.md).

## 2026-11-16 — Moving-trail labels prepared for review (PICO-MOVING-ALIGN-20261116)
- **Ran:** operator's partial 15/30 review; offline endpoint fit on three existing recordings, one offset each, pooled drift retained; 29 targeted alignment/clip/review checks pass.
- **Result:** old codes 05/07/10 advance 13.3/11.8/9.6 ms; equal-gesture fit residual p90 6.0/1.8/5.4 ms, not independent accuracy. Brightest-point prototype refused; fading-trail endpoint model passes.
- **Decision:** inspect the same three native clips with corrected labels before applying to the corpus. Training and collection remain held. [Record](experiments/PICO-MOVING-ALIGN-20261116.md).

## 2026-11-13 — Pico report times label 297 of 300 recordings (PICO-WIFI-RECORDING-20261112)

- **Ran:** `label_pico_recordings.py` over the 300 passing recordings of soaks 1–5 on the rig (bright single-finger onsets fit one offset per recording; one pooled clock drift).
- **Result:** 297 labelled, 22,949 gestures; drift −23 ppm; onset scatter about the fit 7.7 ms median, 10.8 ms p90 (under one 16.7 ms frame). Labels sit next to each video as `.labels.npz`.
- **Decision:** cut single-finger Model 1 training clips from them next; retrain once the new gesture mix adds data.

## 2026-11-13 — Operator decisions for the Model 1 retrain (PICO-WIFI-RECORDING-20261112)

- **Ran:** decision round, no experiment. `label_pico_recordings.py` labels every passing recording from the Pico's report times (running on the rig).
- **Result:** operator chose: leave two-finger gestures out of Model 1 for now; make the gesture mix as diverse as possible, as several random families (straight, many waypoints with uneven segment times, curves, taps, holds, mid-gesture pauses, 20–1500 ms); Modal cap US$15 for the retrain.
- **Decision:** the collector plays the new mix from the next run (second finger one in ten). Retrain once the probe is replugged and new data is labelled.

## 2026-11-13 — WDA re-signed over Wi-Fi; the Debug Probe has hung and needs a replug (PICO-WIFI-RECORDING-20261112)

- **Ran:** operator ran Build For Testing in the Xcode window (command-line `xcodebuild` cannot renew the profile on the rig: "No Accounts", as on 5 Nov). Then the version-stamped command-line build, `pymobiledevice3 apps install` through the Wi-Fi tunnel, and the collector.
- **Result:** install over Wi-Fi worked; new profile expires 2026-11-19 13:10 UTC; WDA launches. Three "Runner Is No Longer Available" alerts covered the game; `phone_session` now dismisses alerts. The Pico then never answered: XR2 still lists it on USB, but the Debug Probe took no bytes and failed a string-descriptor read. A USB reset from the Mac made the probe vanish from the bus. The rig's hubs cannot switch port power.
- **Decision:** collection waits for someone to unplug and replug the probe's USB cable. Cause of the hang unknown (it began ~132 minutes into soak 5, ~9 hours into use). Offline work continues on the ~290 passing recordings.

## 2026-11-12 — Soak 5 stopped at 143 minutes: XR2's WDA signing profile expired (PICO-WIFI-RECORDING-20261112)

- **Ran:** soak 5 (10 h planned) straight after the dashboard began reading XR2's live video over Wi-Fi all the time.
- **Result:** 48/125 passed. Frames per recording fell steadily from ~3,310 to ~2,500 over the first 80 minutes (49 short videos, 12 `LATE` disarms), then snapped back to 3,306–3,322 for 50 minutes with nothing changed by us. At 10:34 UTC the runner's 7-day profile expired; the phone's log says `Profile Expired` and every WDA launch is refused. This route relaunches WDA with each 13-minute session, so it stops the moment the profile lapses.
- **Decision:** collection on XR2 waits for a re-signed WDA. The always-on video relay is the suspect for the slowdown (unconfirmed); the dashboard now reads a Wi-Fi phone's video only between Connect and Disconnect. Judge by the next soak's frame counts.

## 2026-11-12 — Pico collector passes 84–94% of recordings; the rest are phone hiccups (PICO-WIFI-RECORDING-20261112)

- **Ran:** soak 3 (125 min, session replaced before the tunnel limit) and soak 4 (97 min, disarm errors now name the Pico's fault). Then the control dashboard was pointed at XR2's WDA over Wi-Fi with a pause file shared with the collector.
- **Result:** soak 3 94/112, soak 4 75/80; no tunnel-limit failures. Soak 3 lost 10 recordings to dropped frames (3,035–3,144 of ~3,300, clustered 40–53 min in) and 5 to Pico disarms; the one disarm named so far is `LATE`: the phone did not take a touch report in time, so the host link is not at fault. Others: 2 corrupt serial frames, 2 interrupted pulls, 2 brief foreground losses (probably the WDA runner starting). Dashboard: Connect pauses the collector within one recording, a drawn gesture, Open True Skate and Disconnect all worked on XR2 with no USB link.
- **Decision:** keep discarding those recordings (their timing is suspect) and accept the ~10% loss; no fix needed before collection. Heat is the unconfirmed suspect for the phone hiccups. Next: gesture mix from the operator, then the recording-to-training-clip step.

## 2026-11-12 — Pico collector soak: the Pico holds, a 15-minute tunnel limit caused most failures (PICO-WIFI-RECORDING-20261112)

- **Ran:** `scripts/ops/collect_pico_gestures.py` on XR2 (no USB link): per segment one reset tap, 3 s settle, ~50 s of random gestures (50–600 ms, 1–3 straight segments, one in five with a second finger; a placeholder mix), native 60 fps recording pulled and deleted over Wi-Fi. Soak 2 ran 97 minutes. `measure_pico_label_timing.py` on four segments: each gesture's first Pico report against the first frame its glow shows at the start point.
- **Result:** 71/91 segments passed, 5,470 gestures, 3,298–3,325 frames each, every report completed. 17 failures were the root tunnel helper's own 900 s lifetime limit and the segments around it; 3 were the Pico link (one corrupt frame, two disarms, both disarms at a tunnel shutdown). Timing: fast, bright gestures scatter 7–10 ms sd around one offset and drift per segment (almost all within ±16 ms); slow gestures fade in and read up to ~110 ms late; fitted drift is poorly pinned (−535 to +507 ppm from 13–20 points). Gestures overlapping another in time were not measured.
- **Decision:** operator agreed labels use the frame the trail appears. Label every gesture from the Pico's timestamps through a per-recording offset and drift fitted on fast gestures. The collector now replaces its session before the tunnel limit; soak 3 checks that.

## 2026-11-12 — Native 60 fps recording works with the Pico attached and no USB link (PICO-WIFI-RECORDING-20261112)

- **Ran:** `scripts/ops/check_wifi_recording.py` on XR2 with the Pico 2 in its Lightning port and no USB link to the rig: WDA's `/wda/video/start` and `/stop` over the Wi-Fi tunnel, then `pull_phone_file.py` pulls `Attachments/<UUID>` from testmanagerd's container through the same tunnel. One 60 s recording while the Pico played four reset-and-kickflip routines.
- **Result:** 828×1792 H.264, 3,595 frames in 60.1 s (59.8 fps), 70.5 MB pulled in 12 s; all four routines sent in full. Appium's own pull (`devicectl`) cannot see a phone on another subnet, and pymobiledevice3's `read-file` crashed the phone's file daemon (a second request on the session's connection; "non-reply msg on the reply channel" in the phone log). Sending the transfer request on a fresh connection works.
- **Delete after pull:** `delete_phone_recordings.py` (testmanagerd's delete call, as Appium uses) removed the three test recordings through the same tunnel; the phone lists none. Open: label timing against the trails and a multi-hour soak.
- **Decision:** one phone can collect Pico-played clips with no new hardware. Next: clock anchors and label timing, then the soak. Operator's plan: new Model 1 data played by the Pico, one unscuffed deck, Workshop only.

## 2026-11-11 — Model 2 plays live through the Pico from Wi-Fi frames (MODEL2-PICO-LIVE-20261111)

- **Ran:** `scripts/model2/play_plan_pico.py`: the BLE player's closed loop with WDA's MJPEG stream over Wi-Fi as its frames and the Pico 2 (1 Mbaud, plans queued 60 ms ahead) as its touches; plan-08, 3 episodes of 6 s, one reset tap each. The model is fed its own planned states, not the Pico's receipts.
- **Result:** 3/3 episodes ran to the end with clean cancels, every report completed, no rejected plans; 79–90 planned touch frames each, touch glow seen. Frames arrive at ~30 fps (59–61% of 60 Hz ticks repeat a frame) and a touch shows up in them ~200 ms after it is sent (six test pushes, 174–209 ms), so every plan lands roughly 100 ms after its first state was due. Inference 36–38 ms a decision.
- **Fixes on the way:** a 35 ms queue lead got plans rejected (replies wait behind receipts at 1 Mbaud); a Python full collection stalled the Pico thread 62 ms and tripped its 100 ms watchdog (collection now off during an episode).
- **Operator review** ([export](evidence/MODEL2-PICO-LIVE-20261111/review.json)): all three episodes failed, "the same jittery, sporadic" play as before on the Bluetooth board.
- **Decision:** the whole loop now runs on the phone, so the executor is no longer the blocker; plan-08's play is. The frame delay (~200 ms, probably WDA's screen capture: ping is ~20 ms) makes it worse but did not cause it. Next: retrain Model 2 on frames at the live rate and delay, planning further ahead. Clips: laptop `MODEL2-PICO-LIVE-20261111/plan08-run-4/`.

## 2026-11-11 — Streamed kickflip routine completes on XR2 at 1 Mbaud (PICO-PROBE-LINK-20261111)

- **Ran:** Pico 2 on XR2, Debug Probe UART, Wi-Fi WDA video running. At 2M a second gameplay attempt again lost bytes at a receipt boundary (five bytes across two frames); three 10 s no-touch loads at 2M had passed. Rebuilt at 1 Mbaud (full receipts need ~85 of 100 KB/s): three 10 s no-touch loads, then four attempts (one reset tap, routine at 0/4/8/12 ms against the 60 Hz grid).
- **Result:** 1 Mbaud: 3/3 loads and 4/4 attempts complete, submissions = completions (3,969–3,972), all seven gestures sent. The flick as sent is 62 ms (x 0.60–0.62 → 0.78–0.79) at 0/4 ms and 80 ms (x 0.58–0.59 → 0.81–0.82) at 8/12 ms; reference 78 ms, 0.56 → 0.83. Clips ~26 fps; attempt 1's clip is 5 s with a 1.4 s gap.
- **Operator review** ([export](evidence/PICO-PROBE-LINK-20261111/review-1m.json)): attempts 2–4 each show three pushes and a landed kickflip with the catch; 2 (4 ms) clean, 3 and 4 (8/12 ms) labelled HARD FLIP by the game, which the operator disputes; 3 "a bit wonky". Attempt 1's short clip shows only the reset.
- **Decision:** 60 Hz states through the Pico land the kickflip, so no firmware in-filling for now; keep 1 Mbaud (the 2M loss under gameplay plus video is unexplained). Next: Model 2's live output through this path.

## 2026-11-11 — Pico phone replay reaches recording; receipt corruption stops first attempt (PICO-PROBE-LINK-20261111)

- **Ran:** refreshed XR2 RemotePairing over trusted USB; Wi-Fi tunnel then worked with Pico 2 attached. WDA initially refused its signature/trust, then launched after the operator's phone-side check.
- **Result:** Workshop foreground verified. Four-phase batch stopped in attempt 1 (phase 0): 6,921 retained receipt events, then corrupt/oversized receive frame. One MP4 saved; operator later judged three pushes then a kickflip landing upright, with the catch absent. Console logging also crashed on a duplicate `name` argument.
- **Decision:** fix logging, retain player stdout/stderr, and review the saved clip before more touches. Added the existing kickflip viewer for standalone streamed clips. Evidence on rig and laptop: `PICO-PROBE-LINK-20261111/streamed-four-phases/`; [export](evidence/PICO-PROBE-LINK-20261111/initial-review.json).

## 2026-11-11 — Debug Probe fixes the Mac↔Pico command link (PICO-PROBE-LINK-20261111)

- **Ran:** Debug Probe UART in place of the WROVER/CH340, old RP2040 Pico on the rig hub (not on a phone), 2M baud, no contacts down. Disarmed ping bursts, then normal-receipt neutral loads from the desktop session with the current `pico_stream` build (byte-identical to the 6 Nov deadline-aware build).
- **Result:** 4-ping bursts 149/150 exact (the one miss was a missing challenge straight after a deliberate 32-ping overflow), 8-ping 20/20, read-pause 20/20, 5×320 paced pings exact; CH340 gave 21 valid/6 damaged. Ten 3 s loads all pass: 1272–1274 submissions = completions each, clock width 3.3–4.3 ms. 16/32-ping bursts still drop at the Pico's 256 B buffer (by design; credits prevent them). The older flashed image disarmed under the same load.
- **Decision:** the probe is the command link; WROVER retired from this path. Next: streamed kickflip on XR2 against the 20/20 fixed replay. Pico 2 (RP2350) build compiles, not yet flashed. Evidence: rig `PICO-PROBE-LINK-20261111/INDEX.md`.

## 2026-11-06 — Correct two-phone scope: collection, not dual inference (XERXES-UTILITY-20261106)

- **Ran:** operator clarification applied to hardware/system notes; previous dual-Model2 interpretation was agent error. No rig actions.
- **Result:** two collection phones need separate high-fidelity Pico executors and shared command transport/recording support. Only one phone needs the Model2 live loop; dual low-latency video/inference is not required.
- **Decision:** retain one-Pi/two-Pico target; test dual collection receipts + native recording/alignment, keep single-phone live-video qualification separate. No collection restart or purchase. [Record](experiments/XERXES-UTILITY-20261106.md).

## 2026-11-06 — Two phones must share one full Pi (XERXES-UTILITY-20261106)

- **Ran:** official Pi3B+ UART/USB specifications and existing wiring/video inventory review; operator makes simultaneous two-phone use a requirement. No rig changes.
- **Result:** target one shared Pi, separate Pico per phone; header PL011 serves one, second needs USB-UART/bridge path. Existing WROVER on Linux remains testable. Two-stream forwarding/Mac inference not qualified.
- **Decision:** no second Pi purchase. Test owned Pi then WROVER/Linux; wired video still needs per-phone NIC/host arrangement and shared LAN/Mac NIC. [Record](experiments/XERXES-UTILITY-20261106.md).

## 2026-11-06 — Actual learned outputs through receipt-backed Pico coordinator (PICO-COORDINATOR-20261106)

- **Ran:** transport-free coordinator/planner, actual plan-08 checkpoint + historical live review video through native Runtime/XR profile; synthetic80/160ms clocks and charged rig inference time. 347 related tests pass; no device actions.
- **Result:**6 neutral replans pass; extended run stops on first nonneutral suffix at protected y0.020;160ms profile stops late inference. ACK mirror/past receipts stay separate; pending CANCEL drain and4ms admission budget fixed.
- **Decision:** retain candidate, explicit stops and unchanged checkpoint; Pi UART and measured coexisting video remain required before phone deployment. [Record](experiments/PICO-COORDINATOR-20261106.md).

## 2026-11-06 — Receipt indexing checked on actual Intel rig (MODEL2-RECEIPT-COST-20261106)

- **Ran:** retained baseline/indexed code on rig, synthetic500Hz6s/30s ledger and six current queries; histories match exactly. No device/deployment changes.
- **Result:**30s baseline six queries104.684ms versus indexed0.090ms; append10.890→0.203s total. One CPU-only sample, not concurrent capture/inference timing.
- **Decision:** keep indexing for future coordinator; default finite capacity unchanged. Actual live contention still needs integration measurement. [Record](experiments/MODEL2-RECEIPT-COST-20261106.md).

## 2026-11-06 — Moving-plan admission cost measured without moving device touches (PICO-ADMISSION-COST-20261106)

- **Ran:** Mac-attached Pico isolated Runtime, five12-knot plan shapes×16 repetitions×two queries, production XR validator, backend incapable of report output; normal/diagnostic builds pass.
- **Result:** maximum indivisible admission516us; moving shapes≤403us. Full packet824us is divisible between bytes. No global ARM/phone downs; saved baseline restored/verified, reservation released.
- **Decision:** retain750us exploratory guard, not a worst-case bound. Independent UART transport and phone/video qualification remain next. [Record](experiments/PICO-ADMISSION-COST-20261106.md).

## 2026-11-06 — Offline replanning loop exposes replies and source-clock bounds (PICO-MODEL2-LOOP-20261106)

- **Ran:** actual Runtime/XR-profile synthetic warmup, six overlapping replans, two-finger/spin, rejected-path/watchdog/lift and uncertainty cases; full replies + monotonic revision/source bounds added.287 related checks pass.
- **Result:** admitted future remains separate from actual history; rejection neither rewrites it nor renews lease. Lower-bound source accepted where old point stamp is future/rejected; source-age includes full clock width. No inferred physical clock/latency profile.
- **Decision:** keep isolated glue prerequisites; coordinator/live calibration and independent physical transport still required. No model/checkpoint/device changes. [Record](experiments/PICO-MODEL2-LOOP-20261106.md).

## 2026-11-06 — Receipt indexes remove growing own-history cost (MODEL2-RECEIPT-COST-20261106)

- **Ran:** local arm64/Python3.11 synthetic500Hz6s/30s receipt workload before/after ordered indexes; differential historical/current/uncertainty/ordering tests pass.
- **Result:**30s append3.463→0.079s total; six current-history queries34.974→0.038ms. Historical cutoffs retain original causal scan; no receipt/history semantics relaxed. Not Intel rig/live timing evidence.
- **Decision:** retain indexed current path, finite capacity and sticky invalidation; measure on execution host during integration. No rig/model/holdout changes. [Record](experiments/MODEL2-RECEIPT-COST-20261106.md).

## 2026-11-06 — Pi preflight prepared; SDK upgrade not an established UART fix (PICO-UART-OVERFLOW-20261106)

- **Ran:** stdlib read-only Pi inventory/runbook and synthetic privacy/ownership check; pinned upstream UART/CoreMutex source review. No Pi/rig mutation or SDK upgrade.
- **Result:** preflight opens no ports; actual Pi still unavailable. Newer non-FreeRTOS source retains relevant FIFO IRQ exclusion gap; no newer binary reproduction/fix-release claim. Existing scene CPU optimization already measured, left intact.
- **Decision:** use inventory before Pi wiring; retain tested local UART wrapper/SDK pin. Native UART→network→phone qualification remains staged. [Pi preparation](experiments/XERXES-UTILITY-20261106.md), [UART follow-up](experiments/PICO-UART-OVERFLOW-20261106.md).

## 2026-11-06 — Host adapter now matches immutable receiver time grid (MODEL2-PICO-TIMING-20261106)

- **Ran:** synthetic grid/epoch/source-age audit, shared receiver-exact host mapping and explicit immutable SessionTiming;30,000 plans/360,000 slots checked against compiled C++,255 related tests pass.
- **Result:** fixes spurious2ms slot mismatch and accepted same-session origin drift; source lease now checked separately from first-slot feasibility. Firmware/model/live player unchanged.
- **Decision:** future coordinator must ARM with bound origin and measured ingress/clock calibration; no silent retiming or prefix trimming. Offline integration fixes, not physical latency evidence. [Record](experiments/MODEL2-PICO-TIMING-20261106.md).

## 2026-11-06 — Keep release receipts after device stop; harden bench verdict (PICO-STOPPED-RECEIPTS-20261106)

- **Ran:** compiled Runtime Late→pending STATUS→release reproduction, terminal host receipt-drain fix, strict bench outcomes and retained-pass revalidation;83 combined checks pass.
- **Result:** exact device Fault4 survives while matching reply/lift evidence drains; no new authority/context. Fault/cancel races and mismatched report IDs cannot pass. Saved84/1274/1272-pair successes still pass stronger checks.
- **Decision:** keep stopped drain and strict outcome check; no rig changes/new hardware tests. Unknown model history stays unknown until fresh session. [Record](experiments/PICO-STOPPED-RECEIPTS-20261106.md).

## 2026-11-06 — Receive guard handles synthetic arrival-phase sweep (PICO-DEADLINE-SERVICE-20261106)

- **Ran:** actual sketch with fake UART/USB clock;40 arrival phases per2ms interval,10us/byte and300/600us delimiter work;23 USB binding tests pass.
- **Result:**80 guarded cases keep the original action on time and consume all189B. Earlier byte-only driver fails some600us cases. This validates scheduling logic under stated synthetic costs, not hardware worst-case time.
- **Decision:** retain guard; no extra physical runs or phone inference claimed. Broader arbitrary-load/IRQ/phone qualification remains open. [Record](experiments/PICO-DEADLINE-SERVICE-20261106.md).

## 2026-11-06 — Deadline-aware receive passes matched Mac loads (PICO-DEADLINE-SERVICE-20261106)

- **Ran:**750us receive-work guard around queued actions; matched RAM observer,0.3s and two3s all-UP loads;224 related tests and both builds pass.
- **Result:**3s runs1,274/1,274 and1,272/1,272 submissions/completions,60+60 ACKs each; no Late/reset. Feed still581/593us: scheduling, not faster decode.500us lateness/10ms clock caps unchanged.
- **Decision:** keep candidate; independent bridge/Pi then phone/video qualification next. Saved baseline restored/verified, normal ESP retained, lock released. Two short Mac passes are not phone/worst-case qualification. [Record](experiments/PICO-DEADLINE-SERVICE-20261106.md).

## 2026-11-06 — Packet handling crosses queued action deadlines (PICO-DEADLINE-SERVICE-20261106)

- **Ran:** RAM-only packet-stage + pre-fault deadline observer,0.3s/3s Mac-only all-UP loads;223 related tests and both builds pass.
- **Result:** two Late faults567/515us past known queued deadlines;639/815us between executor services. Reserve280us/Replace523us stages overlap due time; no watchdog reset.
- **Decision:** test deadline-aware RX admission, preserving timestamps, CRC/receipt contracts and500us/10ms caps. Saved original restored/verified, ESP retained, lock released. [Record](experiments/PICO-DEADLINE-SERVICE-20261106.md).

## 2026-11-06 — SSH timing-log review narrows Late before same-loop flush (PICO-UART-OVERFLOW-20261106)

- **Ran:** read-only rig USB/reservation inventory and guarded failure timing-log/source review; no ports opened, flashing, service changes or phone actions.
- **Result:** Pico/WROVER present, no active lock. Fault-cycle feed ends15us before device Late; CDC flush starts247us afterward. Host reply error follows device fault; exact queued deadline/substages absent.
- **Decision:** investigate receive/admission→executor service gap next on Mac/offline, keeping IRQ effects distinct; same-loop flush is not the initiating operation. No operator reconnection needed. [Timing-log analysis](experiments/PICO-UART-OVERFLOW-20261106.md).

## 2026-11-06 — Owned Pi offers UART/SWD; Xerxes needs Compute Module (XERXES-UTILITY-20261106)

- **Ran:** manufacturer shop/docs/pinned KiCad wiring and official Pi UART,OTG,OpenOCD review; user reports likely bare Xerxes and full Pi(possibly3B+).
- **Result:** carrier accepts CM4/CM5, not full Pi; exposed UART/USB verified in Rev2 schematic, shop USB description conflicts. Full3B+ can bridge GPIO UART/debug SWD but cannot USB gadget. No physical model/runtime verified.
- **Decision:** confirm/try existing full Pi before buying a module; preserve Pico phone output, qualify UART/clock first. Wired phone video and Mac NIC/LAN still separate. No rig/spend changes. [Record](experiments/XERXES-UTILITY-20261106.md).
