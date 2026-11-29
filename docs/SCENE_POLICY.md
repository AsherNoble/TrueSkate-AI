# Workshop scene-policy integration

The current repeating player uses `scene_policy_v4`: six recent frames in,
one complete timed plan out (initial delay plus gestures, or a500ms pause).
It samples one of eight candidates without combining heads or adding coordinate
noise. There is no requested trick. V1–v3 checkpoint loaders remain available.
Learned multi-trick success remains unestablished; see the current timed workflow below.

## Recording and import

Aim for roughly ten minutes of 60 Hz Workshop footage across at least six complete
attempt clips, each at most one minute. Repeat the same several non-spin flatground
behaviors across clips. Include failures. Keep the touch trail visible. One clip per
attempt is the intended unit: retain about a second before the first gesture of any
kind, all preparation pushes, the whole attempt and landing/failure context.
You do not need to supply IDs. Intake assigns each clip an ID and uses it as the
split group. Model 2 sees six frames over the 167 ms before the first gesture, so
the board's starting position and visible momentum are part of the scene it learns
to respond to. This clip-level split tests behavior across new attempts. A second of lead-in is a useful buffer, not a hard requirement; Model 2 needs
about 200 ms of real frames before the first touch. Prefer at least two seconds
total; shorter clips repeat their last frame only for Model 1 inference context,
with explicit review flags. Padding never becomes a real timestamp or Model 2 input.
`single_attempt: true` keeps all predicted gestures in a clip together, without
automatic idle-gap grouping.

Create an evidence-folder `recordings.json`:

```json
{
  "schema": "scene_recordings_v1",
  "recordings": [{
    "video": "/absolute/evidence/session-01-attempt-01.mp4",
    "origin": "human",
    "park": "The Workshop",
    "device": "iPhone_XR",
    "trail_visible": true,
    "single_attempt": true
  }]
}
```

No clip IDs or source-session IDs are required in the supplied manifest; when
omitted, import assigns `clip-0001`, etc., and groups each attempt by its own ID.
At least two clips are needed for a train/validation split; six or more is the
target. The deterministic split is about 2/3 train and 1/3 validation, assigned
before inference. Exact duplicate files are rejected; do not include duplicate
copies of the same attempt. The six pre-gesture frames carry the scene state,
including any momentum left by what happened before the clip.
`trail_visible` and park/device provenance are operator statements, not inferred facts.

Use the main checkout's `.venv/bin/python`, with `PYTHONPATH` set to this worktree's
absolute `src` path. Commands below abbreviate that interpreter as `python`; all
input/output paths should be absolute and bulk output belongs in the evidence folder.

```sh
python scripts/model2/scene_policy.py label --recordings /absolute/evidence/recordings.json \
  --checkpoint /absolute/evidence/epoch-046.pt --out /absolute/evidence/labels --device cpu
python scripts/model2/scene_policy.py review --raw /absolute/evidence/labels/raw.json --open-browser
```

Run `review` as a background job. It prepares full-size H.264 playback copies in `review-videos/` beside the labels, with a versioned `review-video-cache.json`. Every frame count and timestamp is checked against the original. Unchanged copies are reused; paused frame stepping and training still read the originals. It serves native frames in Chrome, timed overlays,
keyboard stepping, raw gesture-label verdicts, optional behavior tags and correction sidecars.
Behavior names may be left blank: they are reporting metadata, never training inputs.
Export validates the report, saves its path beside `raw.json` and stops the server. Preserve
both the raw signals and exported review. Browser drafts belong to the specific label
run; correction JSON must be valid before navigating or exporting. Correction `onset_s`/`end_s` use the input
clip's PTS; the sequence's integer-ms onsets start at its first touch.

The labeller joins all raw signals from 120-frame windows, stride 60, before decoding.
The furthest-from-edge window wins each frame; ties favour the earlier window. A
final partial window is padded only for network context; padded frames are never
emitted. Contact-run boundaries and >1 s idle-gap episode boundaries are review
proposals. There is no four-gesture episode ceiling. Durations outside Model 1's
50–600 ms support and inadequate four-segment fits remain flagged, never shortened.
No detected touches produces an explicit unsupported review item, not a vanished clip.
Flags remain in coverage. A checked usable verdict admits an unchanged raw prediction
only if the sequence, path safety and causal observation checks also pass.

## Datasets, training and diagnostics

```sh
python scripts/model2/scene_policy.py build --raw /absolute/evidence/labels/raw.json \
  --review /absolute/evidence/labels/review-TIMESTAMP.json --view raw --out /absolute/evidence/raw-data
python scripts/model2/scene_policy.py build --raw /absolute/evidence/labels/raw.json \
  --review /absolute/evidence/labels/review-TIMESTAMP.json --view assisted --out /absolute/evidence/assisted-data
python scripts/model2/scene_policy.py train --dataset /absolute/evidence/raw-data/dataset.json \
  --out /absolute/evidence/raw-training --small --epochs 100 --max-seconds 1800
```

`scene_dataset_v1` stores clip/split, provenance, six causal RGB frames at 207×448,
selected PTS, complete sequence, optional behavior tag. These labels are
reporting fields, never model inputs. Demonstration outcomes are not requested or
stored by this action-label review. Frames must precede both raw and corrected first-touch times.
`.menu`, `.trace_mismatch` and `.contaminated` markers exclude sources and caches.
Capacity comes from the reviewed corpus; more than 15 points per touch is rejected.

The default architecture is width 128/two layers; `--small` is the approved width
64/one-layer latency fallback. The rig CPU benchmark favours four threads and the
fallback for margin. The 250 ms check still includes the actual foreground guard,
preprocessing; model-only timing does not establish live freshness. Evidence writes occur after recording.

Training uses one seed, batch 8, AdamW 3e-4, at most 100 epochs, patience 10. Validation
joint likelihood selects `best.pt`. Checkpoints include architecture, capacity,
observation contract, timing parameterization, training-only initialization episode IDs and label provenance.
V2 predicts nonnegative onset-to-onset intervals: overlaps remain possible when the interval is shorter than the preceding gesture.
Training initializes eight whole heads from deterministic farthest-first complete training examples; no behavior names or validation examples enter initialization.
V1 checkpoints retain their original unconstrained end-gap interpretation on reload. Older September checkpoints use the legacy entrypoints.
`diagnostics.json` reports sampled/best-fitting head usage, invalid outputs, full
sampled sequences and normal/blank/shuffled-scene likelihood. A one-example validation
set cannot diagnose scene dependence; inspect repertoire coverage before training.

For Modal, first verify the repository's rate pins still apply. Use the SAME sprint
root for raw and justified corrected-label runs; the wrapper reserves their combined
worst-case compute allowance plus $0.50/run against US$10, before launching anything:

```sh
python scripts/model2/train_scene_modal.py --dataset /absolute/evidence/raw-data/dataset.json \
  --sprint-root /absolute/evidence/SCENE-POLICY-20261017 --run raw-v2 --small --max-seconds 600
```

One L4, four CPUs, 16 GiB, no retries, a hard function timeout, and checkpoint commits
each epoch. Reservations remain consumed on failure. Cloud storage/image overhead is
an estimate, not a provider billing cap; check billing before the next run. The first approved raw-label run and reservation are recorded in
`research/evidence/SCENE-POLICY-20261017/training-summary.json`. Existing Model 1 test splits are never read.

## One manually armed attempt on XR1

Run on `training-server` from an isolated committed staging checkout, using its
existing environment. Confirm Workshop, reset position, then invoke once per arm.
The default Appium port is 4723 and must expose session discovery. Use
`--appium-port 4725` for an isolated loopback diagnostic server with discovery;
this changes neither XR1 identity nor WDA/MJPEG ports:

```sh
python scripts/model2/scene_policy.py run --checkpoint /absolute/evidence/best.pt \
  --root /absolute/evidence/SCENE-POLICY-20261017/attempts --env-file /absolute/runtime/.env \
  --arm-note 'Manually reset and ready in Workshop' --settings-note 'Current trail/camera settings'
python scripts/model2/scene_policy.py verify-attempt --attempt /absolute/evidence/SCENE-POLICY-20261017/attempts/learned-01
```

For label replay, replace `--checkpoint` with `--replay FILE`; the JSON contains
exactly one of `sequence` or `plan` (`scene_plan_v1`), plus `provenance`
(`raw`, `assisted`, or `downstream_control`). Timed replays retain the complete
initial delay and sequence, automatically perform the guarded position reset and
three-second settle, and retain reset screenshots and actual plan timing.
`source` optionally identifies the unchanged target or saved model output.
For the separately approved two-recording/four-minute comparison, use a fresh
root and `--rig-budget-seconds 240`; its ledger links to the exhausted prior
allowance, which stays untouched. Timed replay is always stage `replay`, including
a saved generated output; it cannot establish a new generation success. A paired
comparison envelope uses `arms: [{plan, source}, {plan, source}]` plus top-level
provenance. It executes one arm after an independent guarded reset and three-second
settle in each calibration window, retaining separate observations/decisions/clips.
Stream gaps are checked from the actual input timestamp, including inference;
recovered setup/reset gaps do not poison later plans. Gap and failure timestamps
are retained. Diagnose recoverable failures and retry within the authorized budget;
retain failed recordings. Keep one root
for the sprint's ≤20 replay and ≤20 learned attempts. Count existing known-good
kickflip controls within the replay allowance; run those with their original runner
and scheduling, never translate them to the new scheduler.

Each invocation owns one recording, sends calibration markers at 0.5/28/57.5 s,
predicts once around 2 s, executes for at most 20 s, and stops recording before one
minute. The start marker may affect the starting scene; observation comes afterward.
Position resets may be delegated to the agent by operator instruction, with screenshot
verification and one explicit arm per attempt. No automatic retry, continuous collection
or healthy-WDA restart. Session/tunnel/
recorder/foreground checks stay. All paths are checked before touching; each touch
gets one direct WDA request. Nominal overlaps are retained but serialized by WDA's
separate-request constraint, with the resulting delays logged. Spin is outside scope.

Before the one prediction, acquisition may wait up to one second for a history
that passes the unchanged temporal sampler. Transport errors stop immediately;
no prediction or gesture is repeated. Failed acquisition is a technical failure.
The 250 ms receive-age limit still applies at first submission. CPU inference uses
four threads and a fused copy of the existing visual encoder. Its five zero-frame
warm-ups run immediately before fresh frame acquisition, after session setup. Portable checkpoints and training architecture stay unchanged. Observation
and successful decision files are written after recording/timing stop; rejected
decodes retain candidate output. Evidence-write errors are technical failures.
Direct WDA requests run in process with a total connect/write/read deadline.

The attempt saves its observation, candidate probabilities/output, requested sequence,
actual payloads/submission times and outcome video. `verify-attempt` checks every
native frame and the existing three-marker calibration rule (including held-out middle).
A verified execution is not a landed trick. Review `original.mov` using the temporary
native-frame viewer; save `outcome.json` with `behavior`, `outcome` (landed/failed/unclear)
and `reason`. Then `report --dataset FILE --attempts DIR --out FILE` reports every
behavior and separates raw, assisted and executor-derived results. Two distinct
reviewed learned-stage landed behaviors within a provenance category establish that category's
initial multi-trick milestone; heads, losses and trajectories do not.

Reports separate `replay`, `learned`, and legacy `unknown` stages within each label
provenance. Replay landings test label/executor transfer; only reviewed learned-stage
landings count toward the Model 2 full-chain milestone. Missing stage is never
assumed to mean learned.

## Repeating player refinement (v3, 2026-10-18)

The approved next pass uses15minutes of human clips total, including the original30,
up to two training runs and US$10 additional spend. Mixed clips may contain multiple
tricks, pushes and pauses. The new policy is built but not yet trained.

Use a new evidence root for this pass; leave the original sprint ledger/artifacts intact:

```sh
python scripts/model2/scene_policy.py import-clips --folder /absolute/new-clips --out /absolute/evidence/SCENE-PLAYER-20261018/intake --previous-recordings /absolute/old-labels/recordings.json
python scripts/model2/scene_policy.py label --recordings /absolute/evidence/SCENE-PLAYER-20261018/intake/recordings.json --previous-labels /absolute/old-labels/raw.json --checkpoint /absolute/epoch-046.pt --out /absolute/evidence/SCENE-PLAYER-20261018/labels
python scripts/model2/scene_policy.py review --raw /absolute/evidence/SCENE-PLAYER-20261018/labels/raw.json --sidecar /absolute/old-labels/review.json
python scripts/model2/scene_policy.py build --raw /absolute/evidence/SCENE-PLAYER-20261018/labels/raw.json --review /absolute/new-review.json --out /absolute/session-data --session-data
python scripts/model2/train_scene_modal.py --dataset /absolute/session-data/dataset.json --sprint-root /absolute/evidence/SCENE-PLAYER-20261018/cloud --run scaled-01 --small --max-seconds 1800
```

Import skips exact duplicate attempts and persists splits. `label --resume` reopens
an interrupted output with the same manifest/checkpoint; `--cache` can share a Model1
inference cache between jobs. Prior labels/reviews remain available; Model1 loads once
for newly inferred clips. Review servers remain temporary; open review pages in Google Chrome.

Review now supports whole-gesture split/merge at native timestamps. Changed groups
need new reviews; original predictions and prior sidecars remain. Flagged source clips
and a deterministic10% of clean clips require human review. Clean unchecked labels
retain that provenance. Mark inspected gameplay intervals for complete timed-plan training; never
include menus or uncertain action regions. Source outcomes are still absent.

The current CLI builds `scene_dataset_v3` for `scene_policy_v4`, with unified
complete-plan likelihood and shuffled planning examples. The legacy Python
`session_data=True` builder and v3 loader retain the former ACT/WAIT format.
See the timed contract below for the500ms horizon and approved lower-rate second run.

On the rig, use `benchmark --checkpoint /absolute/best.pt` to measure the actual
selected checkpoint before live deployment. Then invoke one bounded session:

```sh
python scripts/model2/scene_policy.py session --checkpoint /absolute/v4-best.pt --root /absolute/evidence/SCENE-PLAYER-20261018/sessions --env-file /absolute/runtime/.env --arm-note 'Workshop ready; bounded session authorized' --settings-note 'Current camera and trail settings'
python scripts/model2/scene_policy.py verify-attempt --attempt /absolute/session-dir
python scripts/model2/scene_policy.py trim-session --session-dir /absolute/session-dir
```

The session retains the model and stream, observes again between complete sequences,
and samples one complete plan, including its initial delay or a500ms pause-only plan. Reset is
a deterministic controller action, initially/after3sequences/10sWAIT, with screenshot,
ownership, foreground and3s settling checks. Calibration uses the original markers.
A sequence needs the full20s request allowance plus0.5s guard margin before the next
reserved period; otherwise it is retained as deferred and the controller waits for
calibration. This conservative admission leaves some idle time. Each invocation stops
before one minute; all sessions share one root with90second setup/recording/retrieval reservations against30minutes active rig time.
Execution errors end that recording. Diagnose and retry recoverable failures within
the authorized rig allowance; retain failures and keep collection services off.

After verification, trims go in `sequence-000/`, etc. Save each reviewed outcome beside
its clip as `outcome.json`, with `behavior`, `outcome` and `reason`. Existing `report`
counts those sequences separately and adds session WAIT/reset statistics. Open clips
in QuickTime when asking the operator for outcomes. Gate/candidate diversity is not a
landed trick; retain all failures and raw/assisted/control distinctions.


## Unified timed policy (approved 2026-10-26)

Use `build --timed-plans` (also the CLI `--session-data` default) for
`scene_dataset_v3` and `scene_policy_v4`. Existing v1/v2 datasets and v1–v3
checkpoint loaders remain available. Python callers can still explicitly build
legacy gated datasets with `session_data=True`.

A `scene_plan_v1` object has `delay_ms` and an optional `scene_sequence_v1`
under `sequence`. Gesture plans start within 500 ms of the last actual input
frame. Their full sequence may last longer; delay plus sequence must fit 20 s.
A null sequence means a full observed 500 ms without a proposed gesture start.
Its delay and trajectory regression losses are masked. Counts, initial delay,
structure and paths share one complete-candidate mixture likelihood.

Generate observations every 200 ms outside ongoing proposed sequences, plus one
just before each eligible sequence. Inputs remain six original RGB frames over
167 ms at 207×448. Deduplicate matching input frames/targets. Rejected proposals
block pause labels; never skip them. Source cuts, padding, menus and uncertain
spans cannot establish pauses. Keep every demonstration in coverage, including
unrepresentable paths; derive capacity from the final usable corpus.

The latest review may have no gameplay ranges. An agent may inspect originals
for menus/artifacts and supply a separate `--gameplay-review FILE` with
`gameplay_ranges` and `excluded_ranges` using the review's existing fields and
explicit `reviewer_provenance='agent'`. This does not assert gesture correctness.

```sh
python scripts/model2/scene_policy.py build --raw /absolute/labels/raw.json \
  --review /absolute/latest-export.json --gameplay-review /absolute/gameplay.json \
  --out /absolute/timed-data --timed-plans
python scripts/model2/train_scene_modal.py --dataset /absolute/timed-data/dataset.json \
  --sprint-root /absolute/SCENE-PLAYER-20261018/cloud --run timed-01 --max-seconds 1800
python scripts/model2/scene_policy.py benchmark --checkpoint /absolute/best.pt --out /absolute/benchmark.json
```

The timed trainer fixes width64/layer1, eight heads, seed0, shuffled batch8,
AdamW3e-4, at most100 epochs and patience10. Initialize one head from a training
pause and seven from deterministic farthest-first complete gesture plans.
Select on validation joint plan likelihood and report both kinds separately.
A justified second Modal run uses the same dataset/architecture/seed and
`--continuous-lr 3e-5 --second-run-reason 'diagnostic finding'`; this includes
initial delay. The same tranche ledger permits at most two 1800 s jobs and
US$10 total. Both approved jobs have run; additional paid training needs explicit authorization.

Use `session` with the actual v4 checkpoint after benchmarking on the execution
computer. Validate the entire plan before pausing or touching. Input receive
age must be at most250 ms at acceptance. Schedule first touch for the later of
input receive time plus delay or current time; unplanned lateness must stay at
most250 ms. Keep the input timestamp unchanged while checking newer stream
frames for health. Observe again after each whole plan, including pause-only
plans. Separate requests and subsequent scheduling retain existing behavior.
The 30-minute rig allowance, sub-minute recordings, calibration, reset,
foreground/ownership, protected-control and error-stop checks remain.

Retain observations, complete plans/probabilities, payloads, input age, delay and
videos. Pause-only decisions are counted separately from trick attempts. Open
trimmed clips in QuickTime for operator outcomes. Two distinct learned landed
tricks remain the milestone; raw replays, assisted models and downstream controls
are separate diagnostics.

The actual request budget remains20seconds from first submission, with the
absolute calibration deadline enforced. Validate nominal delay+sequence≤20s
first; inference must not shorten an otherwise valid sequence.

For live coverage of a rare head, `session --diagnostic-candidate 1
--rig-budget-seconds 1200` retains fresh causal inference and all guards but
forces only the head choice. Recordings use stage `learned_diagnostic`, retaining
the model probabilities and override. They remain separate from ordinary learned
sampling and cannot silently establish its milestone. The default sampler is unchanged.

The approved local repair is `scripts/model2/repair_scene_local.py --dataset FILE
--checkpoint FILE --out DIR`. It caches frozen scene features, restores only head4
from training episode `workshop-attempt-003-plan-00004`, and trains that output
block plus mixture selection. Other output blocks and encoder remain exact; body
rows have no AdamW decay. The original complete targets/splits/scales stay unchanged.
An anchor penalty preserves the known path; checkpoints must retain its structure,
holds,2%coordinates/50ms timing and are selected by validation joint likelihood.
All315scene outputs are compiled after reload before any phone test. This is a
local CPU run capped at100epochs/1800seconds, not a third Modal job.

Short timed plans use `execution_reservation_s` for admission, so a one-second
plan does not reserve twenty seconds of idle video. This is an estimate with
500ms return overhead per serialized request and another500ms guard allowance.
Actual execution still enforces20seconds from first submission and the absolute
calibration deadline; unexpected slow returns abort that recording. Plans are
never shortened or resampled to fit.

For unforced exploration, `session --sampling-temperature 4` flattens the learned
candidate probabilities as `p**(1/4)` and renormalizes them before sampling one
whole plan. It never mixes heads or changes gestures. The default is1; raw
`probabilities`, effective `sampling_probabilities` and temperature are retained
for every prediction. This sampling variant stays distinct from forced-head
diagnostics. Use it within a bounded operator-authorized rig allowance.

The2026-10-26local repair selected restored initialization(epoch0), not an updated
training step; its validation likelihood is worse than the parent. Retain both
checkpoints and identify restored-baseline results explicitly.
