# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).


## 2026-10-26 — Unified timed plans replace separate ACT/WAIT decisions (SCENE-PLAYER-20261018)

- **Ran:** implemented scene_plan_v1/dataset_v3/policy_v4, causal500ms targets, masked pause losses and input-anchored execution;1037repository tests/two skipped,159final scene checks pass.
- **Result:** fake clocks consume inference from pauses; zero-count plans send no touches; legacy loaders/execution pass. Latest review exported with raw approval; separate artifact inspection covers50,464frames/189samples.
- **Decision:** inspect originals only for menus/artifacts, build honest planning examples, then run the approved bounded training and Workshop rollout; no new paid or rig result yet.

## 2026-10-26 — Operator approves remaining raw labels without more review (SCENE-PLAYER-20261018)

- **Ran:** added corpus-scoped admission and partial export for explicitly approved raw labels;140scene tests pass.
- **Result:** operator reports62/95broad checks and trusts remaining labels. Unchecked status, boundary values and entered verdicts remain; approval is recorded in datasets/checkpoints.
- **Decision:** export progress and include unchecked raw targets, then train; automatic validity/causality checks and prior bad verdicts remain. No fine human-verification claim ([decision](evidence/SCENE-PLAYER-20261018/raw-admission-20261026.json)).

## 2026-10-26 — Chrome black playback reproduced; compatible copies verified (SCENE-PLAYER-20261018)

- **Ran:** reproduced HEVC clock-without-frames in GPU-disabled Chrome; built68full-size H.264 playback copies;136scene tests pass.
- **Result:** all frame counts/PTS match exactly;72s cold playback and two5s replays have no gaps over250ms. Space/button advance from frame3; originals, labels and draft key unchanged.
- **Decision:** use compatible copies for playback, original native frames for paused review/training; operator confirmation pending. No cloud spend or rig changes ([check](evidence/SCENE-PLAYER-20261018/chrome-compatible-playback-20261026.json)).

## 2026-10-26 — Review playback uses source video; exact paused frames retained (SCENE-PLAYER-20261018)

- **Ran:** replaced120-frame JPEG batches during playback with byte-range source video and video-clock overlays;128scene tests pass.
- **Result:** cold72s playback on an85s source and two5s replays have no presented-frame gaps over250ms; starts1.57/0.32/0.16s. Late paused frame0.70s; seek pixels match canonical.
- **Decision:** use native video for playback and exact original-PTS JPEGs for paused steps; preserve review drafts. No labels, models, cloud spend or rig state changed ([check](evidence/SCENE-PLAYER-20261018/review-playback-20261026.json)).

## 2026-10-26 — Expanded footage labelled; review before training (SCENE-PLAYER-20261018)

- **Ran:** imported38new60Hz clips (12min21s), fixed epoch46 local MPS labels;117scene tests and11later review checks pass.
- **Result:**1290predicted touches/65new groups;23fail nominal execution checks. All30original reviews/splits preserved;114sampled frames show Workshop/board. About14min total.
- **Decision:** review raw groups and gameplay intervals before training; normal boundary checks remain. No new Modal spend or rig touches ([audit](evidence/SCENE-PLAYER-20261018/label-audit-20261026.json)).

## 2026-10-18 — Repeating WDA player built; awaiting expanded clips (SCENE-PLAYER-20261018)

- **Ran:** implemented persistent splits, cached labelling, whole-gesture review partitions, ACT/WAIT training and bounded session feedback;986passed/2skipped plus focused checks.
- **Result:** v3 gate stays separate from eight complete sequence heads; WAIT has no touches/sequence loss. Calibration/error-stop/session tests pass; no new training or rig claim.
- **Decision:** finish regression checks, then import the additional footage for the approved15min-total dataset and two-day/US$10 pass ([record](experiments/SCENE-PLAYER-20261018.md)).

## 2026-10-17 — Full pipeline exercised; learned reproduction still fails (SCENE-POLICY-20261017)

- **Ran:**16replays and all20learned arms;2approved Modal runs; full963passed/2skipped, later focused23passed.
- **Result:** operator confirms raw HardFlip/VarialKickflip. Learned11execute/6stale/3invalid; no successful reproduction. Final9 warm arms196–202ms; known-working raw003 moves8.5% under Model2 and fails.
- **Decision:** preserve proven paths while first learning scene selection. Archive evidence; rig idle/owned Appium4725 stopped, WDA untouched. ReservationUS$1.371904, no further tranche authorized ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-17 — Repaired policy has valid complete candidates (SCENE-POLICY-20261017)

- **Ran:** one approved v2 Modal run, same architecture/seed/data;27epochs, validation selects17; aggregate reservationUS$1.371904, not billing.
- **Result:**48/48 candidate outputs valid, eight distinct complete sequences per scene; all8 heads best-fit some training episodes. Validation fit poorer and conditioning weak; no learned landing inferred.
- **Decision:** use remaining ten learned slots on this separate checkpoint; preserve v1 and all previous failures. No further training run authorized ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-17 — Ordered onsets and intact training-example initialization (SCENE-POLICY-20261017)

- **Ran:** approved v2 repair; eight initialized real-corpus heads compile; all21 unchanged observations load in both timing modes; full suite963passed/2skipped.
- **Result:** v2 predicts ordered onset intervals, retaining overlaps/ties; deterministic initialization seeds eight complete training sequences. V1 checkpoint reload preserves exact old forward/decode behavior.
- **Decision:** commit the repair and run the single approved600s Modal follow-up, same architecture/seed/data; retain ten learned slots and all original evidence ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-17 — Two operator-confirmed raw replay behaviors; learned model still blocked (SCENE-POLICY-20261017)

- **Ran:** replay11–14 and learned07–10; preserved the checkpoint and all failed arms.
- **Result:** operator confirms Hard Flip and poor-quality Varial Kickflip landings. Two of first10 learned arms execute without an identifiable trick; five abort stale and three reject invalid onset ordering.
- **Decision:** raw Model1-to-WDA transfer works for multiple behaviors; Model2 full-chain milestone remains unmet. Operator approves bounded ordered-onset/complete-example initialization repair and one600s run; not launched ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-17 — Raw Hard Flip matches; learned candidate averages incompatible examples (SCENE-POLICY-20261017)

- **Ran:** raw heelflip/Dolphin Flip/Hard Flip and a visual kickflip reference; learned03–06; full suite959passed/2skipped, latest scene suite79passed.
- **Result:** raw Hard Flip HUD129 with stable upright return, calibration−7.7ms; operator confirms landed. Other references fail intended trick. Learned05 executes at202ms input age;03/04/06 abort stale. Candidate5 best-fits9/15 training examples including opposite flick directions.
- **Decision:** keep replay separate from learned success. Matching live/cache memory layout saves~15ms; continue bounded repertoire checks. Do not blame Model1 for both raw/reference failures or claim multi-trick success ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-17 — Resume with newly received observations (SCENE-POLICY-20261017)

- **Ran:** stream/attempt tests: 19 passed; resumed owned loopback Appium without restarting WDA; new raw heelflip source queued.
- **Result:** acquisition now wakes on a newly decoded frame/error before the single prediction, instead of accepting an already aged buffered observation.
- **Decision:** measure receive age live; keep the same sampler, one-second acquisition cap, 250 ms guard and no waits between gestures ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-17 — First learned sequence executes; usage-window handoff (SCENE-POLICY-20261017)

- **Ran:** raw016 replay through faster transport; two separately reset/armed learned attempts, both sampled candidate5 naturally.
- **Result:** raw replay shows OLLIE, not source KICKFLIP; calibration accepted. Learned01 aborts at301ms input age; learned02 sends3 gestures at247ms, no identifiable trick. Full suite949passed/2skipped before two added boundary cases; labelling tests8passed.
- **Decision:** preserve all evidence; no learned landing or multi-trick claim. Seven replay/two learned slots used. Stop owned Appium4725; recorder/session idle, healthy main services untouched. Continue transfer/scene-conditioning diagnosis next usage window ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-17 — First raw scene model and runtime bottlenecks (SCENE-POLICY-20261017)

- **Ran:** approved Modal run on21 raw examples, width64/layer1, seed0; six total replay slots; CPU/runtime/transport checks.
- **Result:** best epoch38 of48;23/48 candidate outputs and2/6 sampled validation outputs invalid. Probabilities almost constant; blank inputs slightly better. Assisted017 returns upright but no double-heelflip HUD. Full suite936passed/2skipped before latest runtime changes.
- **Decision:** raw checkpoint is a diagnostic prototype; no corrected training justified yet. Fuse existing CPU encoder (outputs within4e−7;9/12 live probes under250ms), defer decision writes and replace curl (142ms status vs36ms in-process). Keep every guard/deadline; reservationUS$0.69 ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-17 — Raw sequences execute; outcomes still fail (SCENE-POLICY-20261017)

- **Ran:** raw source017 and source002, separately reset/armed; deferred observation NPZ writing until recorder/timing stop.
- **Result:** both execute but end upside-down (agent view). Source017 calibration accepted, 3,564 frames, +8.7 ms held-out error; second gesture 406 ms late from WDA return. Scene tests: 55 passed.
- **Decision:** compare a separate visual reconstruction of017 before blaming labels; retain raw training provenance. Evidence writes cannot stale input; original sampler, foreground and250 ms checks stay ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-17 — XR1 control works; first raw replay stops on frame history (SCENE-POLICY-20261017)

- **Ran:** verified Workshop screenshot, authorized position reset, exact approved kickflip control; raw heelflip/laser-flip attempts.
- **Result:** control: 3,536 frames, −2.4 ms calibration residual, HUD KICKFLIP and stable deck (agent observation). Raw 02/03 sent no trick gestures: frame gap / first-marker deadline. Read-only stream: ~25 fps, 43/51 ms median/p95 gaps.
- **Decision:** keep the failed attempt; wait ≤1 s for valid frame history before one prediction, preserving sampler/250 ms limits. Reuse existing deadline_sleep and prepare marker guards 500 ms early, preserving 100 ms lateness gate. Three of 20 replay slots consumed; operator landing review pending ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-17 — Thirty expert attempts imported and reviewed (SCENE-POLICY-20261017)

- **Ran:** imported/labelled 30 human clips (~100 s, epoch46); operator reviewed all 30; full suite 925 passed, 2 skipped.
- **Result:** 112 touches. Operator: 27 usable, two flawed source clips excluded, one incorrect. Path/context checks retain 21 raw examples: 15 train/6 validation.
- **Decision:** prepare 21 raw replays; source outcomes not requested. One-export checkbox waiver is recorded, normal guard restored; XR1 needs manual reset/arm before replay ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-17 — Scene-policy integration foundation (SCENE-POLICY-20261017)

- **Ran:** repository suite: 922 passed, 2 skipped. Branch bug review plus rig CPU model-only benchmark at four threads.
- **Result:** fixed review draft/sidecar mixups, invalid-correction export and coincident refined touch endpoints. Model-only latency: 177/196 ms or 155/186 ms median/p95.
- **Decision:** split by complete attempt clip; six pre-touch frames expose board momentum. Trick-name tags are optional; keep the 250 ms guard ([record](experiments/SCENE-POLICY-20261017.md)).

## 2026-10-16 — The kickflip lands with 2% position error, not 5%

- **Ran:** your approved kickflip (19/19) on XR1 in Workshop with its pop and flick moved a fixed distance in a random
  direction: 0, 2, 5 and 10% of the screen, 10 attempts each (KICKFLIP-TOLERANCE-20261015); your blinded review.
- **Result:** landed 10/10 at 0, 8/10 at 2%, 1/9 at 5% (one technical failure), 0/10 at 10%. Both misses at 2% were
  caught a quarter turn late; at 5% half the misses were near misses; at 10% the pop or flick failed (3 pop shove-its).
- **Decision:** labels, Model 1 and the hand need positions within ~2% of the screen; MVP v0 (37% of test gestures at
  2%) misses it, so the pops' end (item 10) comes before the 1,000 clips ([record](experiments/KICKFLIP-TOLERANCE-20261015.md)).

## 2026-10-16 — Live frames: WDA's MJPEG stream tops out at ~28 frames a second; Model 2 takes 30 fps at 207×448

- **Ran:** XR1 Workshop, no gameplay touches: the stream read through 60 fps recorded minutes with die-five markers
  (LIVE-FRAMES-20261016): 10 fps full size, then 30 and 60 fps at 50% and 25% size (six minutes; one never started).
- **Result:** 9.6 fps at the 10 fps setting; 27.4–28.8 at every 30 or 60 fps setting and both sizes, so ~28 is WDA's
  capture ceiling. None stale (0 of 374 spans where the screen moved); the recording held 59.9 fps. A tap shows in the
  stream about as soon as in the recording (0.11–0.16 s); run2's delay creep didn't repeat (−52 to +24 ms/min).
- **Decision:** Model 2 trains on 30 fps frames at 207×448; live play asks for 30 fps at 25%, taking the newest frame.

## 2026-10-16 — Trick Model 1 MVP v0 finds and times fast gestures; placing them is the weak part

- **Ran:** curved v1's network with per-frame touching, touch-down and lift signals and a gesture decoder; trained
  on the 182 trial clips of minutes 1–5 at 64×144 and 128×288 (Modal, US$1.28 in all); minute 6 chose 128×288.
- **Result:** test (minute 7, 78 gestures, scored once): 99% on time at both ends (touch-down −8 to +7 ms, 10–90%);
  worst path point within 5% of the screen for 90%, within 2% for 37%. Predicted ends fall short, pops most.
- **Decision:** clears the "half the gestures" bar at 5%, not at 2%; item 1's tolerance picks the next step
  ([record](experiments/MODEL1-TRICK-MVP-20261016.md)).

## 2026-10-15 — Trick-gesture labels re-timed to the visible trail

- **Ran:** XR2 and XR1 trick-speed trials (TRICK-SPEED-20261015: 125 clips each, 277 direct gestures each, all
  admitted); operator spot check of 20; trail-vs-label timing every 8 ms along each path; 205 pilot gestures.
- **Result:** rig-clock labels sat −23 to +25 ms off the trail (10–90%), mostly per recording; no clear speed
  error once the trail's glow is allowed for. Pilot (phone-timestamped) labels: −16 to +4 ms. Spot check: 9/20 OK.
- **Decision:** admission re-times each gesture to its own trail (misreads take the recording's median). Re-check:
  12/20 OK; the rest are speed-ups seen after bends and pops whose trail stops 10–20 pt short (24% of pops).

## 2026-10-14 — Model 1's 32-frame sampling is too sparse for trick gestures

- **Ran:** filmed kickflip (60 fps) through linear Model 1's frame picks
  (~73 ms apart) at five phases; about an hour, laptop only.
- **Result:** each gesture's motion lands in ~1 picked frame and its trail in
  1–2 (rule: ≥2); at 60 Hz, 3 (pop) and 5 (flick). The flick pauses ~70 ms first.
- **Decision:** trick models read every 60 Hz frame, as curved v1 does.
  [Contact sheet](evidence/SAMPLING-CHECK-20261014/contact-sheet.jpg).

## 2026-10-13 — Free Colab reproduces Model 1 training but not Modal's turnaround

- **What ran:** one Model 1 seed on a free Colab T4, with the reference recipe
  and pins. The frame cache was off, because free Colab's 12.7 GB of RAM cannot
  hold it.
- **Matches Modal:** the Modal checkpoint scored 91.25% on Colab, 0.0 pp from
  its Modal score. Validation over epochs 1–19 averaged −0.08 pp against Modal
  seed 0. Resuming at epoch 6 on a new VM restored the state exactly.
- **Slower:** uncached epochs took 943 s, against Modal's 270 s. Colab ended the
  second session after 4.15 h. With two attempts per UTC day, a 3-seed batch
  would take about 35 GPU-h over five or more days. The operator stopped the run
  at 19/40 epochs (5.94 GPU-h).
- **Effort:** about zero active operator minutes after one-time setup; the agent
  drove the browser.
- **Cost comparison:** Modal's L4 list price for three seeds is $12.46, and 39%
  of that is the 64 GiB memory request. Starter's $30/month credit may cover
  about two runs a month. Colab's paid L4 could fit the cache for $2–5 of units,
  but seeds run serially and need a live session. For occasional training,
  Modal has more pros. The Modal plan and credit balance are still unknown.
  [M1-COLAB-20261006](experiments/M1-COLAB-20261006.md).

## 2026-10-03 — Repeated finding: bundled gestures are conjoined

- **Do not bundle sequential gestures into one request.** A replay of an expert
  demo sent all eight gestures (pushes, two trick flicks, catch) as one W3C
  request with one pointer each. In 9/9 replays, at native, 33 ms and 50 ms point
  spacing, True Skate drew one continuous chain, with each gesture joined to the
  next.
- This was already solved in May 2026, when the `perform_trick_gestures` WDA
  endpoint work found that multi-path records and hover moves both leak touch
  events. It resurfaced as "joined gestures" in September's run04b. The knowledge
  had survived only in archived files; it is now a hard rule in GESTURES.md.
- The one-request-per-gesture replay works, but each request returns about 0.3 s
  after its gesture ends. Flick B started 315–343 ms after flick A instead of
  168 ms. Tighter sequences need on-device scheduling.
  [CURVE-AUDIT-20261003](experiments/CURVE-AUDIT-20261003.md).

## 2026-10-03 — Blinded linear gesture duration × length audit

- Reviewed all 135 XR1/Inbound clips: nine durations from 10 to 50 ms in
  **5 ms increments**, five lengths and three repetitions per combination.
- **Board response:** movement in 120/120 clips at ≥15 ms, versus 0/15 at
  10 ms. The observed transition lies between 10 and 15 ms in this session.
- **Visible trace:** 75/75 at 30–50 ms; 12/15 at 25 ms; 7/15 at both 20 and
  15 ms; 0/15 at 10 ms. Remaining labels were Flicker.
- **Trace visibility is not a reliable proxy for board response:** 19
  Flicker-labelled gestures still moved the board. These observations do not
  establish input-path collapse.
- Length effects were inconsistent across durations. Three repeats per
  combination do not establish a universal threshold. Both comments about
  unusually short traces corresponded to the shortest length at 45 ms.
- Results are explicitly saved human assessments; the viewer preselected Trace
  and Board moved. Full labels, mappings and results are preserved in
  [LINEAR-LENGTH-20261003](experiments/LINEAR-LENGTH-20261003.md).

## 2026-10-02 — Cubic gesture execution gate implemented

- **CURVE-EXEC:** additive nine-number Bernstein cubic, exact-ms compiler and
  matching command labels; legacy defaults and checkpoint formats unchanged.
- Offline twelve-curve bounds admit 10/20 ms spacing; 40 ms fails two curves.
  N=2/4 remain offline. Pilot/main/confirmation ceiling is 204 diagnostics,
  with automatic orange-trail measurement and blinded audits.
- Inbound pilot stopped after eight XR1 diagnostics: native FFmpeg reanalysis
  passes calibration (middle error 5.8 ms), but orange extraction is 0/8
  evaluable. Fidelity/floor inconclusive; main and confirmation withheld.
  [Protocol and evidence](https://github.com/AsherNoble/TrueSkate-AI/blob/3f6709ebeeee42d3acbae0a732b87eec1580382e/research/experiments/CURVE-EXEC-20261002.md).
- Operator viewed clips and requested a wide fast arc: three XR1 commands at
  300/200/120 ms recorded for human viewing. Gameplay admission failed; retained
  without replacement. [Visual speed probe](experiments/CURVE-SPEED-20261002.md).
- Requested jagged organic path: five joined cubics in one touch, recorded at
  600/300 ms. Gameplay check flagged the preserved recording; human viewer ready.
  [Jagged probe](experiments/CURVE-JAGGED-20261002.md).
- Operator review: 600 ms looked good; 300 ms appeared as a tap yet had a strong
  gameplay effect. Rendering/delivery cause unresolved; spacing also changed.
- Frozen duration-only linear sweep (600–10 ms, two reversed repeats) aborted
  on the first sleep overrun before any control/drag. Short video and empty WDA
  report retained; no replacement. [Record](experiments/LINEAR-SPEED-20261002.md).
- Operator overrode replacements: complete reversed pair now records 16 drags;
  native-frame Safari viewer works. Timing middle residuals 14/9 ms; original
  gameplay admissions remain failed (first flags show scenery). Assistant review:
  trail at ≥50 ms, 20 ms indeterminate, 10 ms tap-like; rendering, not input fidelity.

- Operator assessment: ≥50 ms trace/board movement; 20 ms no trace/board movement;
  10 ms tiny flicker/no board movement. Requested finer reversed 50–20 ms sweep.
  All 14 completed; timing 11.8/6.4 ms. Operator requested human gameplay review.
  [Fine sweep](experiments/LINEAR-SPEED-FINE-20261002.md).

- Follow-up (2026-10-03): fine trace visible in 13/14; board moves in all 14.
  The separate 135-clip length experiment and its complete human findings are
  recorded once in the 2026-10-03 entry above.
- MVP 2.0 direction: arbitrary timed single-drag paths, any initial board state,
  five-touch-aligned moving-circle review and frame-position accuracy.
  Provisional 15-point cap, hollow 10 pt ring, linear-equivalent tolerances;
  practical check is expert single-drag trick inference/replay in Workshop.
  [Requirements](protocols/model1_curved_mvp2.md).

## 2026-10-01 — Modal storage audit; deleted the June–July corpus

- The account held ≈ 1,293 GiB of Volumes. Modal charges $0.09/GiB-month
  above a free 1 TiB, so this cost ≈ $24/month. `trueskate-corpus` alone
  was 929 GiB (52 June–July sessions, ≈ 95k gestures, collected before tap
  calibration, so timing is unusable).
- **Deleted `trueskate-corpus`** (operator-approved). ≈ 364 GiB remain, so
  storage is now free. The loss is permanent: no other copy existed.
  Recollect with the calibrated pipeline instead.
  [MODAL_STORAGE_20261001](history/MODAL_STORAGE_20261001.md).

## 2026-10-01 — Doubling the data still helps, but less

- **M1-EXPAND:** 10,131 new screened clips (Kansas City and Los Angeles
  weighted; three new parks), audit 3 passed (99/100 by the frozen scorer,
  100/100 with an operator-attested entry correction). Training doubled to
  18,394; validation and test unchanged.
- **Result** (64×144, cosine, three seeds): last-10 validation **91.37%**
  against 89.17%, a 20.3% error reduction. That clears the fixed 20%
  data-limited line by 0.04 pp; the previous doubling gave 39.7%.
  Los Angeles failures fell 21.4% → 15.4% and Kansas City 16.3% → 12.8%.
  ≈ $12.8. [M1-EXPAND](experiments/M1-EXPAND-20260929.md).
- **New-park holdout** (907 clips selected in whole recording sessions in Portland, Super
  Crown 2016 and Inbound; best checkpoint, scored once): **87.32%**, against
  92.16% validation in the original parks. Mostly end-point misses. The park
  and stricter-split effects are confounded.
- **Free analysis of those results:**
  - Each original park's gain matches its own added data. The new-park
    clips gave no visible lift; Skateboard GB is a weak exception.
  - No detected dose-response with the number of training clips sharing a recording; a step between any sharing and none remains untested.
  - Holdout failures are spread evenly across recordings.
  - The gap is compatible with insufficient per-park data; a shared-recording
    step effect remains unresolved.

## 2026-09-30 — End misses: temporal averaging is part of it

- **Frozen-checkpoint probe** (three cosine seeds, validation only): narrowing
  the end time window from σ 0.15 to 0.05 recovers **+1.09 pp** (89.40 →
  90.48%), with 68 clips gained against 4 lost across seeds. Using the true
  liftoff changes nothing, since the duration estimate is already accurate.
  End-short failures fall only 15%, so most of the shortfall remains
  unexplained. The single-frame variant was an invalid test.
  [M1-ENDPROBE](experiments/M1-ENDPROBE-20260930.md).

## 2026-09-29 — Quarter resolution is the floor

- **32×72** (seed 0, cosine): last-10 validation mean **82.00%**, against
  89.66% at 64×144 (−7.66 pp). By the fixed rule, 64×144 stays the
  development default. ≈ $0.8.
  [M1-QUARTERRES](experiments/M1-QUARTERRES-20260929.md).
