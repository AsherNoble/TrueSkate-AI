# System map

Updated 2026-10-26. Read this page first: what we're building, how the parts
connect, what's blocking and the decision in front of you. Numbers link to their
records; `[unsure]` marks the unchecked; unmerged work is named in plain text.

**North star: by 2026-11-20, a working version of the whole project, even a
crap one** (set by you on 2026-10-16). Model 2 plays True Skate live, and the
intended trick lands through WDA or the robotic hand.

## The loop

1. **Expert video** of you playing.
2. **Model 1**, offline, labels the touch gestures in that video.
3. **Model 2** learns from those labels (behaviour cloning), then plays live:
   six recent screen frames in, an initial pause plus a complete gesture sequence out,
   or a 500 ms pause without touches; no requested trick.
4. An **executor** plays the gestures on the phone: WebDriverAgent (WDA)
   today. The robotic hand takes the same gestures through a WDA-shaped API; it
   is being built in parallel in the hardware repo.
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
| Live frames for Model 2 (WDA's MJPEG stream) | tops out at 27–29 new frames a second whether asked for 30 or 60 fps, at half (414×896) or quarter (207×448) size; none stale (0 of 374 spans where the screen moved), and the 60 fps recording runs unaffected. A tap shows in the stream about as soon as in the recording, 0.11–0.16 s after WDA sends it ([journal](JOURNAL.md)) | Ask for 30 fps at 25%, drop backlog. Sprint diagnostic: ~25 fps with 43/51 ms median/p95 gaps; wait ≤1 s for valid history including a newly received frame before predicting ([record](experiments/SCENE-POLICY-20261017.md)) |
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
- **Model 2 scene policy** (unmerged `codex/scene-policy`: unified v4 run1 trained; approved lower-rate run2 running).
  - In: six RGB frames at 207×448 and 30 Hz, spanning 167 ms, ending before
    its timed decision. No requested-trick or past-gesture input.
  - Out: eight complete timed plans and scene-dependent probabilities in v4. Each
    includes a gesture count (zero allowed) and an initial delay within 500 ms.
    Sample one candidate for the whole attempt; never combine heads. Gesture and
    segment counts come from the reviewed corpus; paths retain curves and pauses.
  - Loss scores each complete sequence jointly, including its counts and motion/
    hold choices, then mixes candidates. Initial scales: 2% position and 50 ms.
  - V4 masks pause-only delay/trajectory losses; counts and complete plans share one
    likelihood. V1–v3 loaders remain available;1037tests pass/two skipped.
  - Timed v4 provisional epoch16 on rig CPU:99.5/101.1ms median/p95, model only.
    Previous CPU model-only median/p95: width128/two layers177/196ms;
    width64/one155/186ms. Fused encoder and contiguous live input110/133ms.
    Warm-up now immediately precedes fresh acquisition; guards/preprocessing add latency. Learned05 executes at202ms;
    five of first10 arms abort stale. After warm-up relocation all final9 arms execute at196–202ms; the250ms receive-age limit stays.
  - Thirty human clips reviewed;21 raw examples train one model. Of first10
    learned arms, two execute, five stale, three invalid. Across20 arms,
    11 execute and no successful source-behavior reproduction is observed ([record](experiments/SCENE-POLICY-20261017.md)).

## Executors

- **WDA** (current): one request per gesture, a hard rule in
  [GESTURES.md](../GESTURES.md). It delivered your 75 ms pop and 60 + 40 ms
  flick well enough to land 19/19.
- **Pico USB mouse** (pilot): the phone treats it as a pointer. Its timing is
  precise and it has no gap limit, but contact accuracy isn't yet shown
  ([HID-USB](experiments/HID-USB-20261006.md)).
- **Robotic hand** (in parallel, in the hardware repo): it takes the same
  gestures through a WDA-shaped API, so Model 2 never knows which executor
  played. Its accuracy spec is ~2% of the screen (the outcome tolerance above).

## Data and rig

- Linear corpus:18,394training clips, screened and audited ([audit](experiments/M1-CORPUS-AUDIT-20260927.md)).
- Collection is OFF. Rig release `189dfde`; this sprint used isolated staging; its temporary Appium4725 is stopped. WDA remains healthy.
- Trick-speed trials:125clips per XR (TRICK-SPEED-20261015); labels re-timed to trails.
- Training runs on Modal; current tranche reserves US$2.12, not billing.

## What's blocking the end-to-end loop

1. **Thirty human Workshop clips imported** (2026-10-17): ~100 s on iPhone 11.
   Model 1 proposes 112 touches. Operator: 27 usable, two flawed sources skipped,
   one incorrect. Path/context checks retain 21 raw examples: 15 train, 6 validate.
   Short clips 16/21 pad only Model 1 context; real frames/timestamps stay intact.
2. **Trick Model 1 is rough.** Use MVP v0 128×288 epoch 46 for this sprint,
   without retraining. Join raw signals from 120-frame windows at stride 60 before
   decoding episodes. Flag out-of-support gestures; never shorten them to fit.
3. **Learned reproduction remains blocked.** All20 arms used:11execute,6stale,3invalid; no successful reproduction observed.
   V2 epoch17/27:48/48 valid candidates; weak conditioning and up to8.5% drift on a raw sequence confirmed landed. Other near-exact raw/learned pairs both fail. V1 had23/48 invalid; a head averaged opposite flicks. Operator confirms raw Hard Flip/Varial Kickflip landings.
   At least two distinct landed behaviors is the initial multi-trick milestone.
4. **WDA still delays separate gestures.** The one-shot scheduler starts its
   clock at first submission after inference; later requests wait for both their
   requested onset and the previous return. It records requested/actual times.
   Reject unsafe/pixel-collapsed sequences before touching. Abort if newest model
   input is over 250 ms old at acceptance. V4 schedules first touch at input receive
   time plus delay (inference consumes the pause); allow at most 250 ms unplanned
   lateness. Keep live stream fresh; record input age and intended pause separately.

## Approved repeating WDA player (2026-10-18)

- Two-day refinement; 15 minutes of mixed human clips total, including the original30.
  Up to US$10 additional cloud spend, at most two training runs;38new clips arrived2026-10-26.
- Approved 2026-10-26: v4 learns initial pauses and complete gestures together.
  Use a 500 ms start horizon, six input frames and eight complete candidates.
  Pause-only targets train counts, with no delay/trajectory regression; no ACT/WAIT head.
- Incremental import preserves old splits/reviews; cached Model1 loads once per job.
  Native PTS reuse checks file identity. Review shows execution failures.
  Whole-gesture split/merge sidecars and reviewed gameplay ranges support longer clips.
  Review uses timestamp-checked compatible playback copies; paused steps and training retain originals.
  Operator approves unchecked raw labels in this corpus after62/95broad checks; provenance stays explicit.
- Bounded session controller retains stream/model; resets initially, after three sequences,
  or ten seconds of uninterrupted pause-only plans. Three calibration periods remain reserved; no retry after errors.
  Each recording stays under one minute; the tranche allows30minutes active rig time.
- Unified v4 implementation:1037repository tests/two skipped;159final scene checks.
  Export retains raw approval/bad verdicts. Artifact check:50,464frames/189samples.
  V3data:254train(109gesture/145pause),61validation(31/30);44of95demonstrations
  supply complete gesture targets; capacity25gestures/4segments. No truncation.
  Run1:36epochs, validation selects26;488/488validation candidates compile,
  but scene sensitivity is negligible and one seeded path drifts16.5%. Run2 lowers
  coordinates/timing/delay LR to3e-5; same data/architecture/seed. Both phones
  are unlocked in Workshop after charging from0%; WDA startup is still pending.
  [Build record](experiments/SCENE-PLAYER-20261018.md).
- Raw HardFlip/VarialKickflip replay landings remain useful diagnostics. No learned milestone
  is established. Model2 previously moved one working path8.5%; compare intact outputs and
  try the approved lower coordinate/timing learning rate only if the first scaled run warrants it.
- Model1 retraining, spin buttons, park navigation, mid-trick replanning and the hand are outside this pass.

## Parked

- More linear scaling, simulation fitting and additional parks.
- Instrumented human touch ground truth/Android; WDA-side timestamps; Pico accuracy.
- Timing refinements unless failures point to them. The pop end-pause experiment
  remains dropped by the operator (2026-10-16).
