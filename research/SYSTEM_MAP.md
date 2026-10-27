# System map

Updated 2026-10-27. Read this page first: what we're building, how the parts
connect, what's blocking and the decision in front of you. Numbers link to their
records; `[unsure]` marks the unchecked; unmerged work is named in plain text.

**North star: by 2026-11-20, a working version of the whole project, even a
crap one** (set by you on 2026-10-16). Model 2 plays True Skate live, and the
intended trick lands through WDA or the robotic hand.

## The loop

1. **Expert video** of you playing.
2. **Model 1**, offline, labels the touch gestures in that video.
3. **Model 2** learns from those labels (behaviour cloning), then plays live:
   recent screen frames plus its last gestures in, next gestures out.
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
| Live frames for Model 2 (WDA's MJPEG stream) | tops out at 27–29 new frames a second whether asked for 30 or 60 fps, at half (414×896) or quarter (207×448) size; none stale (0 of 374 spans where the screen moved), and the 60 fps recording runs unaffected. A tap shows in the stream about as soon as in the recording, 0.11–0.16 s after WDA sends it ([journal](JOURNAL.md)) | Yes: ask for 30 fps at 25%; the live reader always takes the newest frame and drops any backlog |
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
- **Model 2**: working timed policy/checkpoints on retained, unmerged
  `codex/scene-policy`; main's September policy remains legacy.
  - Six recent RGB frames at 207×448 in; eight candidate complete gesture sequences
    and initial waits out. The working baseline has live Varial/Pop shove-it landings.
  - That branch owns its full implementation and evidence. This campaign imports only
    its teacher interface and timed-sequence contract, preserving policy/checkpoints.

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

- Linear corpus: `model1_linear_good13100_20260927`, plus a doubling to 18,394
  training clips. Timing checks screened it, and blind 100-clip audits passed it
  ([audit](experiments/M1-CORPUS-AUDIT-20260927.md)).
- Collection is OFF unless you authorise a bounded run. Rig release `189dfde`.
- The XR1 learn-replay pilot finished on 2026-10-15 (branch
  `codex/learn-replay-pilot-20261013`): 430 curved clips at 0.3–1.2 s; its curved
  Model 1 passed 25% of 80 test clips; replay skipped. Its session owns the record.
- Trick-speed trials: 125 clips each on XR1 and XR2 (TRICK-SPEED-20261015),
  with labels re-timed to the visible trail ([journal](JOURNAL.md)).
- Training runs on Modal. Three seeds of linear Model 1 cost about $12.5 at
  list prices ([COLAB](experiments/M1-COLAB-20261006.md)).

## What's blocking the end-to-end loop

1. **Speed gap: trick-speed data is only in trial size.** Your kickflip's pop
   takes 75 ms and its flick 100 ms
   ([kickflip](experiments/KICKFLIP-REPEATABILITY-20261009.md)). Both
   Model 1 training sets start at 0.30 s. Trick models read every 60 Hz
   frame. The two 125-clip trials are in; the 1,000-clip batch is next.
2. **Trick Model 1 is rough.** MVP v0 finds the gestures and times them, but
   places them within the kickflip's 2% only 37% of the time (90% at 5%).
3. **Model 2 labels and learned paths need improvement.** Preserve the working
   unmerged policy; this campaign improves its teacher before spending the $7 reserve.
4. **Ground truth from your own play (parked).** A stock iPhone can't log
   touches; an Android phone is a last resort (2026-10-15).

## Approved command-recovery campaign (unmerged)

- Branch `codex/model1-command-recovery`: direct-route helper/video diagnostics,
  endpoint heads (`down_xy`, `up_xy`) and opt-in teacher interface. Legacy stays default.
- Model 1 ceiling $18; Model 2 reserve $7. Eight active hours per phone, finite batches.
- L4/4 CPU/64 GiB benchmark: batch 4 fits (18.1 GB peak GPU); training 0.211 s/clip,
  validation decoding 0.089 s/clip. Collection throughput is still unmeasured.
- Both Inbound videos pass native decoding/calibration (middle errors −5.0/−3.6 ms).
  Operator: 6/8 OK; two XR2 trails end short. Command endpoints remain labels.
- Both helpers complete 220 requests and clear core delivery: worst repeat deviation
  ≤0.362%. XR2's ~359 ms wall-clock jump is excluded using monotonic references.
  Temporary Appium transports avoid changing healthy WDA. Clapperboard's four data
  files were archived before its approved XR2 removal to free a helper install slot.
- New corpus must be equal across the five approved parks and both phones, whole
  sessions split 70/15/15 before capture. No bulk collection or teacher promotion yet.
- This unblocks command delivery → Model 1 labels → working Model 2 on retained
  `codex/scene-policy`; its policy/checkpoint are preserved. Next: finish delivery
  throughput admission, then size the corpus from remaining funds.
## Open decisions

- **Curved v1's 95/100 data gate:** keep it, change it or drop it. You're
  deciding this in a separate session; no recommendation here.

## Next experiments (approved; current order)

1. Command recovery campaign: complete delivery/throughput checks, then the cost-sized
   equal-park corpus and endpoint-head training. Retain old teacher unless validation
   gains ≥5 points at 2%, reduces endpoint bias and loses ≤2 points on timing/count.
2. Known-working executor control and paired old/new teacher replay on successful
   expert references. Keep replays outside training; operator judges the outcome.
3. Small opt-in relabeling comparison for the working Model 2. Preserve existing
   labels/reviews and both policy checkpoints; reserve $7 for later scaling.
4. Workshop kickflip end to end, through the current WDA/hand-compatible gestures.
5. Segment-speed/timing refinements only if replay outcomes identify them as the cause.
   The pop end-pause experiment remains dropped by the operator (2026-10-16).
## Parked

- The Bluetooth mouse: a 15 ms radio interval and 3–5% late reports
  ([HID-POINTER](experiments/HID-POINTER-20261004.md)).
- Multi-finger and spin gestures.
- More linear scaling: data still helps, but the kickflip slice doesn't need it.
- Replay fine-tuning, after the MVP ([note](protocols/model1_replay_finetuning.md)).
- WDA-side timestamps for direct gestures (needs a WDA rebuild); Pico touch
  accuracy; other parks, until the Workshop kickflip works.
