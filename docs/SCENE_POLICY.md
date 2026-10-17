# Workshop scene-policy integration

`scene_policy_v2` is a manually armed, scene-only policy. It samples one of eight
complete timed sequences; no requested trick, fixed gesture slots or independent
coordinate noise. This is an integration prototype, not a demonstrated multi-trick
player. Thirty expert clips are integrated; learned multi-trick success remains unestablished.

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

Run `review` as a background job. It serves native frames in Chrome, timed overlays,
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
  --out /absolute/evidence/raw-training --small --epochs 100 --max-seconds 3600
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
`sequence` and `provenance` (`raw`, `assisted`, or `downstream_control`). Keep one root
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
