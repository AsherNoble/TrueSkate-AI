# System map

Updated 2026-11-02. The loop, blocker and next decision; numbers link to records.
`[unsure]` marks unchecked findings; unmerged work is named explicitly.

**North star: by 2026-11-20, a working version of the whole project, even a
crap one** (set by you on 2026-10-16). Model 2 plays True Skate live, and the
intended trick lands through WDA or the robotic hand.

## The loop

1. **Expert video** of you playing.
2. **Model 1**, offline, labels the touch gestures in that video.
3. **Model 2** learns from those labels (behaviour cloning), then plays live. Current
   design (your Feb-2026 plan): every 6 frames (100 ms) it reads those frames plus the
   touches it made, with up to ~30 s of earlier chunks, and outputs the next 6 frames'
   touch states (two fingers plus spin), timed to land ~170 ms ahead.
4. An **executor** plays the touches: for live Model 2, the ESP32 as a Bluetooth
   touchscreen fed every frame, with frames from the 60 fps USB capture; WDA for the
   older whole-plan policy and recordings. The robotic hand is built in the hardware repo.
5. **Outcome:** did the intended trick land?

Model 1 learns from self-labelled data: the executor plays random gestures, the
phone records the video, and the known gesture becomes the label.

## Clock and latency chain

| Link | Size | Solved? |
|---|---|---|
| WDA command → touch visible on video | 118–174 ms delay ([gate](experiments/M1-TIMING-GATE-20260926.md)) | Yes: calibration taps in every one-minute recording measure it |
| Phone clock vs video clock | drifts about −1,900 ppm, one frame off after ~23 s ([ALIGN](experiments/ALIGN-20260913-wda-onset.md)) | Yes: start and end anchors; held-out middle checks land within ~6–25 ms ([length](experiments/LINEAR-LENGTH-20261003.md)) |
| Gesture label time vs the visible trail | direct trick gestures timed by the rig clock sat −23 to +25 ms off their trail (10–90%), mostly a per-recording offset; the pilot's phone-timestamped touches sat −16 to +4 ms (middle half). No clear speed error once the trail's glow is allowed for ([journal](JOURNAL.md)) | Yes for trick gestures: admission re-times each gesture to its own trail. Speed-ups seen after bends, and pops whose trail stops ~10–20 pt short (about a quarter of pops), remain |
| Back-to-back WDA gestures | the next starts at least ~0.25–0.3 s after the last ends, with ~100 ms jitter ([kickflip](experiments/KICKFLIP-REPEATABILITY-20261009.md)) | No, it's an XCTest limit. The Pico avoids it, and the kickflip lands anyway |
| Pico USB mouse → touch | ≤32 µs board lateness at 3 ms reports; 1 ms unvalidated ([HID-USB](experiments/HID-USB-20261006.md)) | Timing yes; visible contact accuracy unproven |
| Video capture | 30 fps for collection (33 ms per frame); 60 fps for diagnostics and curved v1 | Choice made |
| Live frames for Model 2 | **60 fps USB capture** (`scripts/ops/ioscap`, 2026-10-29): 828×1792, a touch shows 110–199 ms (median 162) after the command, against 209–338 ms in WDA's 25–29 fps MJPEG stream. Starting it drops the phone's WDA connections, so live play takes frames from the capture and touches from the ESP32 | Use the capture for the per-frame Model 2; WDA's stream stays for the timed-plan policy |
| What linear Model 1 sees | 32 frames over 2.3 s: one frame every ~73 ms | Too sparse for trick gestures ([check](JOURNAL.md)); tricks use every 60 Hz frame, as curved v1 does |
| Shortest gesture the game counts | the board moves at ≥15 ms, not at 10 ms ([length](experiments/LINEAR-LENGTH-20261003.md)) | Known |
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
- **Model 2 timed policy v4** (superseded): one whole plan per routine; kickflips 0/15.
- **Model 2 chunked v1** (`chunk_policy.py`, built 2026-10-29): CNN per 6-frame chunk at
  104×224 plus its touch states, causal transformer over ≤300 chunks, 1.39M parameters;
  12 ms per decision on the rig CPU. `chunk-01` (98 routines): validation down F1 0.62,
  position error 0.087; live it never touches (peak 0.50): input mismatch, see blocker 4.
  `chunk-03` (2026-10-31) is the live candidate: offline it pushes on recorded XR frames.
  v2 options (2026-11-02): a decision every 3 frames (`chunk`) and positions picked from
  128 cells per axis (`bins`) instead of one averaged value; older checkpoints unchanged.
- **Planning Model 2** (`plan_policy.py`, 2026-11-03, current): the chunked transformer's
  context, then a GRU writes the touch plan frame by frame after the 10 committed frames
  and decides its own length (≤60). Every 3 frames it re-plans; live plans stop at 12
  frames. Options: attempt outcome as an input (failed attempts; live asks for landed),
  frames of random chunks blanked in training (`blank`: otherwise it ignores its own
  touches and pushed a 4th time), a held finger moved by a predicted per-frame step
  (`motion`: absolute cells gave stair-step pushes). plan-05 (outcome + blank) does 3
  pushes live, then no kickflip; plan-06 adds motion.

## Executors

- **WDA** (current): one request per gesture, a hard rule in
  [GESTURES.md](../GESTURES.md). It delivered your 75 ms pop and 60 + 40 ms
  flick well enough to land 19/19.
- **ESP32 Bluetooth touchscreen** (2026-10-29, for live Model 2): the board poses as a
  multi-touch digitizer, so the rig sends two fingers plus a held spin press as absolute
  positions every frame (`control/live_touch.py`, `hardware/hid_digitizer`). Needs XR2
  Zoom **on** at 1x and AssistiveTouch off; no cursor. Command to touch in the live
  stream ~250–340 ms, ~50 ms sooner than WDA on the same measure. Pico/mouse parked.
  The rig CPU must keep up: a planner costing 42 ms a decision stalled the capture (up to
  48% repeated frames) and caused the "dead input" attempts; at 12–16 ms both are gone.
  Each attempt starts once the view is still after the reset, as in the demonstrations.
- **Robotic hand** (in parallel, in the hardware repo): it takes the same
  gestures through a WDA-shaped API, so Model 2 never knows which executor
  played. Its accuracy spec is ~2% of the screen (the outcome tolerance above).

## Data and rig

- Linear corpus:18,394training clips, screened and audited ([audit](experiments/M1-CORPUS-AUDIT-20260927.md)).
- Collection is OFF; stable release unchanged. Isolated source9a20dd59 served the latest pass; temporary Appium stopped.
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
   ESP32 on XR1 needs Zoom engaged once after pairing. **Cause found:** labels match the
   operator, but on the XR the board comes round later, so a copied catch is early; a later
   catch takes 021 from 1/3 to 5/6. The catch must react to the board: Model 2 v2 is next.

## Approved repeating WDA player (2026-10-18)

- Two-day refinement; 15 minutes of mixed human clips total, including the original30.
  Up to US$10 additional cloud spend, at most two training runs;38new clips arrived2026-10-26.
- Approved 2026-10-26: v4 learns initial pauses and complete gestures together.
  Use a 500 ms start horizon, six input frames and eight complete candidates.
  Pause-only targets train counts, with no delay/trajectory regression; no ACT/WAIT head.
- Incremental import preserves old splits/reviews; cached Model1 loads once per job.
  Native PTS checks, whole-gesture partitions and compatible playback retain originals.
- Bounded session controller retains stream/model; resets initially, after three sequences,
  or ten seconds of uninterrupted pause-only plans. Errors stop a recording; diagnose and retry within the approved allowance.
  Each recording stays under one minute; the tranche allows30minutes active rig time.
- Unified v4 and follow-up implementation:1062repository checks pass/two skipped.
  Export retains raw approval/bad verdicts. Artifact check:50,464frames/189samples.
  V3data:254train(109gesture/145pause),61validation(31/30);44of95demonstrations
  supply complete gesture targets; capacity25gestures/4segments. No truncation.
  Run1 selected; both jobs finished. Workshop/signing/tunnels restored; tagged helper verified.
  final rollout:15plans/76requests,18pauses,one stale rejection before touch.
  Original input ages78–186ms;29min33s charged/30min cap, zero landings.
  Scoped gap monitoring passes82checks; paired target/output both half-flip/upside down.
  In the added20rig minutes, original control lands Kickflip; Model2candidate1lands
  Pop shove-it in saved replay. Local repair selects restored epoch0(NLL594.9>555.6);
  all other heads exact,2520/2520valid. Baseline lands stationary Varial live, parent retained.
  Six more recordings pass calibration:34plans,19pauses. Head1review:two upright
  Pop shove-its/two failures. Temperature4samples rare heads; paths unchanged. [Record](experiments/SCENE-PLAYER-20261018.md).
- Explore milestone:two distinct unforced live tricks on restored baseline. Raw replays
  and forced-head diagnostics stay separate. New scale-up request has US$22ceiling; no job launched.
- Model1 retraining, spin buttons, park navigation, mid-trick replanning and the hand are outside this pass.

## Parked
- Linear scaling, simulation fitting, other parks, instrumented touch/Android and Pico accuracy.
- Timing refinements unless failures point to them. The pop end-pause experiment
  remains dropped by the operator (2026-10-16).
