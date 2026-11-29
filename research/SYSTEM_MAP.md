# System map

Updated 2026-11-26. The loop, blocker and next decision; links support numbers, `[unsure]` marks unchecked findings, and unmerged work is named.

**North star: by 2026-11-20, a working whole project, even a crap one** (set 2026-10-16): Model 2 plays live and the intended trick lands through WDA or the hand.
## The loop

1. **Expert video** of you playing.
2. **Model 1**, offline, labels the touch gestures in that video.
3. **Model 2** learns from those labels (behaviour cloning), then plays live. Current
   design (your Feb-2026 plan): every 6 frames (100 ms) it reads those frames plus the
   touches it made, with up to ~30 s of earlier chunks, and outputs the next 6 frames'
   touch states (two fingers plus spin), timed to land ~170 ms ahead.
4. An **executor** plays the touches. Current live Model 2 uses ESP32 Bluetooth
   with Mac USB video. **Pico USB leads for fixed replay**, but rig command ingress
   has UART/HID candidates (347 related checks; deadline-aware RX passes two3s Mac loads); Debug Probe replaces the lossy CH340 link. Wi-Fi WDA video now works beside Pico 2, and the streamed kickflip routine completes at 1 Mbaud (4/4 sent in full; 2M lost receipt bytes under gameplay); the operator judged all four visible streamed attempts landed kickflips, and Model 2 (plan-08) now plays live through it from Wi-Fi frames that are ~200 ms old at ~30 fps (11 Nov journal). The hand is built in the hardware repo.
5. **Outcome:** did the intended trick land?

Model 1 learns from self-labelled data: the executor plays random gestures, the phone records video, and the known gesture becomes the label.
## Clock and latency chain

| Link | Size | Solved? |
|---|---|---|
| WDA command → touch visible on video | 118–174 ms delay ([gate](experiments/M1-TIMING-GATE-20260926.md)) | Yes: calibration taps in every one-minute recording measure it |
| Phone clock vs video clock | drifts about −1,900 ppm, one frame off after ~23 s ([ALIGN](experiments/ALIGN-20260913-wda-onset.md)) | Yes: start and end anchors; held-out middle checks land within ~6–25 ms ([length](experiments/LINEAR-LENGTH-20261003.md)) |
| Gesture label time vs the visible trail | direct trick gestures timed by the rig clock sat −23 to +25 ms off their trail (10–90%), mostly a per-recording offset; the pilot's phone-timestamped touches sat −16 to +4 ms (middle half). No clear speed error once the trail's glow is allowed for ([journal](JOURNAL.md)) | Yes for trick gestures: admission re-times each gesture to its own trail. Speed-ups seen after bends, and pops whose trail stops ~10–20 pt short (about a quarter of pops), remain |
| Back-to-back WDA gestures | the next starts at least ~0.25–0.3 s after the last ends, with ~100 ms jitter ([kickflip](experiments/KICKFLIP-REPEATABILITY-20261009.md)) | No, it's an XCTest limit. The Pico avoids it, and the kickflip lands anyway |
| Pico USB touchscreen (2026-11-05) | XR2, powered Lightning adapter, Zoom 1x, 2 ms local reports: fixed replay 20/20 upright (16 KICKFLIP, 4 HARD FLIP; operator says essentially kickflips), resets 20/20 | Promising standalone executor; live loop pending. Preserve last-position lifts. The reported 7 pt offset mostly came from a colour threshold, not demonstrated input displacement ([audit](experiments/USB-CAUSE-AND-LIVE-PATH-20261105.md)) |
| Video capture | 30 fps for collection (33 ms per frame); 60 fps for diagnostics and curved v1. With the Pico in the Lightning port (no USB link): the same native recording at 60 fps, started over Wi-Fi and pulled through the Wi-Fi tunnel, 70 MB a minute in 12 s (12 Nov journal) | Choice made; Pico route soaked for hours, 84–94% of recordings pass |
| Live frames for Model 2 | **60 fps USB capture** (`scripts/ops/ioscap`, 2026-10-29): 828×1792, a touch shows 110–199 ms (median 162) after the command, against 209–338 ms in WDA's 25–29 fps MJPEG stream. Starting it drops the phone's WDA connections, so live play takes frames from the capture and touches from the ESP32 | Current BLE live path only; Pico USB requires separate live video, with MJPEG/AirPlay candidates |
| What linear Model 1 sees | 32 frames over 2.3 s: one frame every ~73 ms | Too sparse for trick gestures ([check](JOURNAL.md)); tricks use every 60 Hz frame, as curved v1 does |
| Shortest gesture the game counts | the board moves at ≥15 ms, not at 10 ms ([length](experiments/LINEAR-LENGTH-20261003.md)) | Known |
| Pico report → moving trail | Automatic median/L1 scan detects the ~17 ms change with the frame-1138 transient retained; pooled drift unchanged | At most two anchor-supported regions, with crossing contacts/clips excluded. Native frame-40 lead falls 84.4→9.3 pt, still 2.20%; later errors remain up to 8.1 ms. Three moving windows survive; same-ten human review 10/10 OK, including corrected 01. Empirical exclusions remain; rebuild/training held ([recovery](experiments/PICO-TIMING-RECOVERY-20261117.md)) |
| Independent input → trail delay | 240 fps optical pilot: 30 gestures, 64 USB-completion-matched LED-spill edges. Moving brightest-patch proxy about 100 ms late (12 straights: 85–123 ms; spatial/persistence sensitivity 77–144 ms); first moving glow ~69–90 ms, taps ~110–173 ms depending brightness threshold | Native/display content mapping verified (20 moving gestures, empirical 4/8/12 ms median/p90/max disagreement). Operator target is actual-input→trail delay, separate from executor time and clock offset. USB completion is not game input receipt; physical-contact/game-only delays remain unmeasured. Existing trail-fitted labels are not proof of actual-input synchronisation; no shift/training ([boundaries](experiments/INPUT-TRACE-BOUNDARIES-20261117.md)) |
| Finger trail on screen | fades to half in ~92 ms, gone by ~194 ms (branch record EXEC-TRANSFER-20261013); on your filmed kickflip, visible by eye for ~130–150 ms | Known, rough |
| **Kickflip outcome tolerance** | timing: landed 19/19 with pop→flick starts 322–429 ms apart (you: ~205 ms) and ~100 ms jitter ([kickflip](experiments/KICKFLIP-REPEATABILITY-20261009.md)). Position, with the pop and flick moved a fixed distance: landed 10/10 at 0, 8/10 at 2% of the screen, 1/9 at 5%, 0/10 at 10% ([tolerance](experiments/KICKFLIP-TOLERANCE-20261015.md)) | Timing tolerance is wide. **Position must be within ~2% of the screen**: the bar for labels, Model 1 and the hand |
## Models: what goes in, what comes out

- **Linear Model 1** (trained, current).
  - In: 32 colour frames at 64×144 spanning 2.3 s, with one linear gesture
    starting at a fixed frame.
  - Out: start point, end point and duration.
  - Training data: linear gestures of 0.30–1.20 s.
  - Results: 91.04% of unseen test gestures within 0.03 of the screen and 0.10 s
    ([HALFRES](experiments/M1-HALFRES-20260928.md)); 87.32% in unseen parks
    ([EXPAND](experiments/M1-EXPAND-20260929.md)). Misses are mostly short end
    points on fast gestures ([DIAG](experiments/M1-DIAG-20260928.md)).
- **Curved Model 1 v1** (built, never trained): 120 frames at 60 Hz in, up to
  10 segments over 0.3–1.2 s out. Its data check scored 83/100 against a
  95/100 gate, so no training data was collected.
- **Trick Model 1 MVP v0** (trained 2026-10-16, rough): curved v1's network,
  120 frames at 128×288 in, up to 4 gestures of 50–600 ms out, each 1–4 segments
  of at least 40 ms. On 78 test gestures: 99% on time at both ends; 90%
  also within 5% of the screen everywhere, but only 37% within the kickflip's
  2% ([record](experiments/MODEL1-TRICK-MVP-20261016.md)).
- **Pico-labelled data** (16 Nov): 143/300 recordings → 4,212 clips at 64×144; format verified, **not ready for training**. Originals/checkpoints unchanged.
  Bundle v4 binds timing regions, full board-time knots and frame-validity masks. Held-out gesture prediction error plus independent spatial evidence replace the recording-range veto; missing evidence excludes clips. Same-ten review 10/10 OK (six corrected, four unchanged diagnostics). All ten remain excluded by empirical checks; resolve measurement/admission discrepancy before training ([recovery](experiments/PICO-TIMING-RECOVERY-20261117.md)).
- **Model 2 timed policy v4** (superseded): one whole plan per routine; kickflips 0/15.
- **Model 2 chunked v1** (`chunk_policy.py`, built 2026-10-29): CNN per 6-frame chunk at
  104×224 plus its touch states, causal transformer over ≤300 chunks, 1.39M parameters;
  12 ms per decision on the rig CPU. `chunk-01` (98 routines): validation down F1 0.62,
  position error 0.087; live it never touches (peak 0.50): input mismatch, see blocker 4.
  `chunk-03` (2026-10-31) is the live candidate: offline it pushes on recorded XR frames.
  v2 options (2026-11-02): a decision every 3 frames (`chunk`) and positions picked from
  128 cells per axis (`bins`) instead of one averaged value; older checkpoints unchanged.
- **Planning Model 2** (`plan_policy.py`, 2026-11-03, current): the chunked transformer's
  context, then a flow-matching head writes the next 32 frames at once after the 10
  committed frames (`flow`; plan-07/08). The older GRU wrote plans frame by frame and,
  handed its previous frame, learned to copy it (plan-06 never lifted its pop). A held
  finger plans offsets from where it is (`flow_relative`). Every 3 frames it re-plans;
  live uses12 NEW frames after the10-prefix frames. Options: attempt outcome as input, frames of random
  chunks blanked in training (`blank`, so it counts its own pushes). plan-08: offline
  pop/flick/catch 29/22/28 of 29, smooth; live 3 pushes and a rough pop + flick, still
  sporadic (consecutive plans disagree on 14–20% of frames), 28–33 ms a decision. Through the Pico (11 Nov) you judged 3/3 episodes the same jittery play.
- **XR2 episode campaign** (26 Nov): after the replug all 23,682 Pico reports completed in a 55.48 s Workshop recording. Only four of 38 detected touch-downs met the brightness rule for the initial timing fit (eight required), so zero episodes reached admission. Using later brightness still leaves 20.9 ms timing spread (15 ms limit). Compare early and late trails against receipts before recording again ([journal](JOURNAL.md)).

## Executors

- **WDA**: one request per gesture ([GESTURES](../GESTURES.md)); it delivered your
  75 ms pop and 60 + 40 ms flick well enough to land 19/19.
- **ESP32 Bluetooth touchscreen** (2026-10-29, for live Model 2): the board poses as a
  multi-touch digitizer, so the rig sends two fingers plus a held spin press as absolute
  positions every frame (`control/live_touch.py`, `hardware/hid_digitizer`). Needs XR2
  Zoom **on** at 1x and AssistiveTouch off; no cursor. Command to touch in the live
  stream ~250–340 ms, ~50 ms sooner than WDA on the same measure. Now second to the USB Pico (table above).
  The rig CPU must keep up: a planner costing 42 ms a decision stalled the capture (up to
  48% repeated frames) and caused the "dead input" attempts; at 12–16 ms both are gone.
  Settling counts glow at its 207×448 reference size; a 414×896 capture otherwise counts fixed orange scenery as a lingering touch ([fix](experiments/ESP32-CADENCE-CONTROL-20261104.md)).
  Timing: controlled A board15/link15 landed 3/12; B board17.5/link15 8/12;
  C same bytes as B/link17.5 12/12. Across three sessions, board17.5/link17.5
  landed 35/42 upright; rig-timed frames 3/10. Keep the link warm and use the board's
  clock. Cadence/coalescing is a plausible mechanism; game input handling and an
  absolute Bluetooth reliability ceiling are unproven ([record](experiments/ESP32-CADENCE-CONTROL-20261104.md)).
  Sync: command → moving-trail **capture arrival** is 71–79 ms at15 ms, 81–91 ms
  at17.5 ms. Not USB calibration/full reactive latency. Current160ms leaves23ms first-state budget versus35ms inference p95;
  source times are overwritten and history is mutable predictions. UART/clock/receipt candidate built; live integration held ([audit](experiments/MODEL2-EXECUTION-CONTRACT-20261105.md)). [Host fixes](experiments/PICO-STOPPED-RECEIPTS-20261106.md) retain stop/release evidence; [offline loop](experiments/PICO-MODEL2-LOOP-20261106.md) binds timing/source-clock bounds, checks full ACK/revision, preserves admitted prefix versus receipt history;287 checks. [Receipt indexing](experiments/MODEL2-RECEIPT-COST-20261106.md) cuts synthetic six-query cost35→0.04ms locally and105→0.09ms on rig. [Coordinator](experiments/PICO-COORDINATOR-20261106.md) now runs actual checkpoint offline:6 neutral replans pass, unsafe/late plans cancel; physical deployment held.
- **USB live hardware, open decision:** a direct3.3 V USB-UART bridge can command the
  existing Pico; Debug Probe adds SWD access. Bounded ingress matches1,342 replay reports; UART/HID + clock/receipt candidates flashed; Pico→ESP is CRC-clean; physical TX readback1973B but Mac1129B at2M;115200 exact ([bench](experiments/PICO-STREAM-ADAPTER-20261105.md)); fix/bypass the USB host path next ([boundary result](experiments/PICO-BOUNDARY-COUNTS-20261105.md)).
  **2026-11-11: the Debug Probe replaces the WROVER/CH340 link.** At 2M it returns every byte and ten 3 s receipt loads pass on the Mac ([journal](JOURNAL.md), PICO-PROBE-LINK-20261111); streamed kickflip on XR2 is next. Pico 2 on hand for the second phone, build compiles, untested. [Owned full Pi](experiments/XERXES-UTILITY-20261106.md) may supply UART/SWD (model unconfirmed); Xerxes needs a Compute Module, not the full Pi. Two phones required for DATA COLLECTION, one for Model2 testing: target one shared Pi + two Picos; second UART and dual collection/recording unqualified. [Audit](experiments/PICO-SLOW-LINK-20261106.md): raw84.7KB/s; exact offline compression fits declared60Hz loads, but115200 fails10ms clock gate. Software BOOTSEL/readback/reboot verified on Mac; no button press needed while USB responds.
  [Route isolation](experiments/PICO-CDC-ISOLATION-20261106.md): GUI-context native CDC smoke15/15 USB completions; UART return corrupts. Longer Mac-only CDC load hits Late; [profiling](experiments/PICO-FOREGROUND-TIMING-20261106.md) finds1.32ms packet handling inside2.3–2.5ms fault loops. [UART diagnosis](experiments/PICO-UART-OVERFLOW-20261106.md) locates watchdog stall at overflow-check IRQ/mutex gap; focused guard passes3s/1275 completions once, next run Late. [Deadline timing log/fix](experiments/PICO-DEADLINE-SERVICE-20261106.md): byte-only RX budget crosses actions; time-aware RX passes1274/1272 completions in two3s loads, caps unchanged. [Moving-plan CPU probe](experiments/PICO-ADMISSION-COST-20261106.md) peaks516us indivisible;750us guard retained, not WCET. Original restored. [Board alternatives](experiments/HARDWARE-OPTIONS-20261106.md) remain untested.
  Phone-side compatible USB-A NIC plus Mac USB-A NIC through CHU810 can carry MJPEG/AirPlay or a screen broadcaster;
  XR2 wired video coexistence/freshness untested ([wired plan](experiments/XR2-WIRED-VIDEO-20261105.md)); keep CHU810 Mac-owned. No new phone; preserve unshifted replay, defer7pt shift.
- **Robotic hand** (in parallel, in the hardware repo): it takes the same
  gestures through a WDA-shaped API, so Model 2 never knows which executor
  played. Its accuracy spec is ~2% of the screen (the outcome tolerance above).
## Data and rig

- Linear corpus:18,394training clips, screened and audited ([audit](experiments/M1-CORPUS-AUDIT-20260927.md)).
- Collection OFF. Operator BOOTSEL recovered Pico; saved original image restored/verified after bounded Mac tests. ESP normal UART bridge retained. Deadline-aware RX candidate passes two3s Mac loads; phone/transport still unqualified. No phone downs.
- Trick-speed trials:125clips per XR (TRICK-SPEED-20261015); labels re-timed to trails.
- Prior Modal tranche reserves US$2.12, not billing. US$22scale-up allocation is
  under review:better Model1labels versus more Model2expert data; no spend ([comparison](experiments/SCENE-SCALE-20261027.md)).

## What's blocking the end-to-end loop

1. **Expert labels are rough:**68Workshop sources,95demonstrations. Raw-label approval
   retains unchecked provenance and bad verdicts.44demonstrations supply usable
   complete gesture targets; no paths/sequences are shortened to pass.
2. **Trick Model1and short delivery need separating.** MVP v0 128×288 epoch46
   remains current. Native-helper research found repeatable400–800ms delivery warps;
   short direct75ms/60+40ms transfer remains open ([research/development map](experiments/SHORT-GESTURES-20261027.md)).
   Join raw signals before decoding; never shorten out-of-support gestures to fit.
3. **Rough end-to-end milestone reached; reliable play remains blocked.** Operator
   confirms stationary Varial(head4) and two upright Pop shove-its(head1) from fresh
   live frames, without forcing heads. Varial uses normal sampling; shove-its use
   flatter temperature4 sampling. All recordings pass calibration. Head4is restored
   from a working training path; validation selects epoch0, no gradient update.
   Parent remains better by validation; scene conditioning is weak. Preserve both.
   Open decision:improve Model1labels first or expand Model2expert data. Scaling
   either leaves mid-plan execution unchanged; keep working paths intact.
4. **Live Model 2 stack works without WDA on XR2** (2026-10-29): capture → model →
   ESP32 touches, 360/360 frames per 6 s episode, no false stops. Needs XR2 Zoom on (1x),
   AssistiveTouch off, the services agent stopped while capturing (capture wedges WDA and
   its restart kills True Skate), and the player started via `gui_run` after the capture
   (SSH-launched processes get ~150 ms timer slop). The on-screen check is Workshop-only.
   Training and live frames must match: the deck graphic wears with play (operator's
   iPhone 11 maximally worn, XRs fresh) and the clips all started mid camera-settle. Next:
   repair all three decks, record 100–200 routines starting after the camera settles,
   retrain (~US$0.25 L4), rerun. Later, rotate the operator's few deck graphics like parks.
5. **Operator kickflips don't transfer to the XR** (2026-11-02): Model 1's labels of landed
   iPhone 11 routines sit on the operator's trails (pop, flick, catch), yet replayed on XR1
   through WDA they land 2/13 (control lands), caught upside down like every Model 2 kickflip.
   WDA gaps (~420 ms per request) were suspected, but the ESP32 at labelled timing lands
   2/10 (positions within ~1% of the screen, no bias) and fails the WDA-tuned control.
   ESP32 on XR1 needs Zoom engaged once after pairing. A later catch took 021 from 1/3 to
   5/6, but "the board comes round later on the XR" is unproven; the operator doubts it and
   puts the gap down to executor differences, now being removed (USB Pico, 2026-11-05).

## Parked
- Linear scaling, simulation fitting, other parks, instrumented touch/Android.
- The pop end-pause experiment remains dropped by the operator (2026-10-16).
