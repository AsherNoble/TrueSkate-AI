# Workshop scene-policy integration

`scene_policy_v1` is a manually armed, scene-only policy. It samples one of eight
complete timed sequences; no requested trick, fixed gesture slots or independent
coordinate noise. This is an integration prototype, not a demonstrated multi-trick
player. Expert recordings and reviewed phone outcomes are still required.

## Recording and import

Aim for roughly ten minutes of 60 Hz Workshop footage across at least six original
recordings, each at most one minute. Repeat the same several non-spin flatground
behaviors across recordings. Include failures. Keep the touch trail visible.
Complete attempt clips are welcome: retain about a second before the first touch,
all preparation pushes, the whole attempt and the landing/failure context. Preserve
the original recording ID for every derived clip. `single_attempt: true` keeps all
predicted gestures in that clip together, without the automatic idle-gap grouping.

Create an evidence-folder `recordings.json`:

```json
{
  "schema": "scene_recordings_v1",
  "recordings": [{
    "id": "session-01-attempt-01",
    "source_recording": "session-01",
    "video": "/absolute/evidence/session-01-attempt-01.mp4",
    "origin": "human",
    "park": "The Workshop",
    "device": "iPhone_XR",
    "trail_visible": true,
    "single_attempt": true
  }]
}
```

Supply at least two original recordings; six or more is the target. Splits are
assigned to original recording IDs before inference (~2/3 train, ~1/3 validation).
Exact duplicate files are rejected. Give duplicate/re-encoded/derived clips their
original recording ID; the importer cannot infer that identity from video content.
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
keyboard stepping, outcome/behavior labels and optional correction sidecars. Export
validates the report, saves its path beside `raw.json` and stops the server. Preserve
both the raw signals and exported review. Correction `onset_s`/`end_s` use the input
file's original PTS; the sequence's integer-ms onsets start at its first touch.

The labeller joins all raw signals from 120-frame windows, stride 60, before decoding.
The furthest-from-edge window wins each frame; ties favour the earlier window. A
final partial window is padded only for network context; padded frames are never
emitted. Contact-run boundaries and >1 s idle-gap episode boundaries are review
proposals. There is no four-gesture episode ceiling. Durations outside Model 1's
50–600 ms support and inadequate four-segment fits remain flagged, never shortened.
No detected touches produces an explicit unsupported review item, not a vanished clip.

## Datasets, training and diagnostics

```sh
python scripts/model2/scene_policy.py build --raw /absolute/evidence/labels/raw.json \
  --review /absolute/evidence/labels/review-TIMESTAMP.json --view raw --out /absolute/evidence/raw-data
python scripts/model2/scene_policy.py build --raw /absolute/evidence/labels/raw.json \
  --review /absolute/evidence/labels/review-TIMESTAMP.json --view assisted --out /absolute/evidence/assisted-data
python scripts/model2/scene_policy.py train --dataset /absolute/evidence/raw-data/dataset.json \
  --out /absolute/evidence/raw-training --small --epochs 100 --max-seconds 3600
```

`scene_dataset_v1` stores original recording/split, provenance, six causal RGB frames
at 207×448, selected PTS, complete sequence, behavior and outcome. Behavior/outcome
are reporting fields, never model inputs. Both successful and failed demonstrations
remain identifiable. Frames must precede both raw and corrected first-touch times.
`.menu`, `.trace_mismatch` and `.contaminated` markers exclude sources and caches.
Capacity comes from the reviewed corpus; more than 15 points per touch is rejected.

The default architecture is width 128/two layers; `--small` is the approved width
64/one-layer latency fallback. The rig CPU benchmark favours four threads and the
fallback for margin. The 250 ms check still includes the actual foreground guard,
preprocessing and writes; model-only timing does not establish live freshness.

Training uses one seed, batch 8, AdamW 3e-4, at most 100 epochs, patience 10. Validation
joint likelihood selects `best.pt`. Checkpoints include architecture, capacity,
observation contract and label provenance. Legacy checkpoints fail explicitly.
`diagnostics.json` reports sampled/best-fitting head usage, invalid outputs, full
sampled sequences and normal/blank/shuffled-scene likelihood. A one-example validation
set cannot diagnose scene dependence; inspect repertoire coverage before training.

For Modal, first verify the repository's rate pins still apply. Use the SAME sprint
root for raw and justified corrected-label runs; the wrapper reserves their combined
worst-case compute allowance plus $0.50/run against US$10, before launching anything:

```sh
python scripts/model2/train_scene_modal.py --dataset /absolute/evidence/raw-data/dataset.json \
  --sprint-root /absolute/evidence/SCENE-POLICY-20261017 --run raw-v1 --small --max-seconds 1800
```

One L4, four CPUs, 16 GiB, no retries, a hard function timeout, and checkpoint commits
each epoch. Reservations remain consumed on failure. Cloud storage/image overhead is
an estimate, not a provider billing cap; check billing before the next run. No cloud
job has run for this integration. Existing Model 1 test splits are never read.

## One manually armed attempt on XR1

Run on `training-server` from an isolated committed staging checkout, using its
existing environment. Confirm Workshop, reset manually, then invoke once per arm:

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
No automatic reset, retry, continuous collection or service restart. Session/tunnel/
recorder/foreground checks stay. All paths are checked before touching; each touch
gets one direct WDA request. Nominal overlaps are retained but serialized by WDA's
separate-request constraint, with the resulting delays logged. Spin is outside scope.

The attempt saves its observation, candidate probabilities/output, requested sequence,
actual payloads/submission times and outcome video. `verify-attempt` checks every
native frame and the existing three-marker calibration rule (including held-out middle).
A verified execution is not a landed trick. Review `original.mov` using the temporary
native-frame viewer; save `outcome.json` with `behavior`, `outcome` (landed/failed/unclear)
and `reason`. Then `report --dataset FILE --attempts DIR --out FILE` reports every
behavior and separates raw, assisted and executor-derived results. Two distinct
reviewed landed behaviors within a provenance category establish that category's
initial multi-trick milestone; heads, losses and trajectories do not.
