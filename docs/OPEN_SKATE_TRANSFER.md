# XR2 Workshop transfer pilot

This branch provides an existing-corpus exporter, a bounded XR2 capture runner,
an offline attempt converter and an explicit synthetic-pretraining path.
It changes neither default Model 1 corpus admission nor game-outcome labels.
`known_submitted` means the WDA command that was submitted to iOS;
physical contact and board state remain unmeasured.

The default export scope is `model1_strict_linear`. Pass
`--source-scope h1_known_command` for H1 two-point, constant-speed single
contacts such as a short tail pop that falls outside Model 1's finite-slope
target range. H1 still requires the same aligned XR2 Workshop source video,
accepted calibration and timing screen, matching WDA source event/report,
native MOV and uniquely matched PTS, and no menu/editor/trace mismatch marker.
It does not admit H1 clips to Model 1. The current aligner has no no-touch
payload event. The separate frozen-attempt converter below handles bounded
recorded no-touch slots.

## Export

Run from the TrueSkate-AI worktree with its `.venv` and `ffprobe` available:

```sh
PYTHONPATH=src .venv/bin/python -m trueskate_ai.data.workshop_trial_export \
  --source-root /path/to/existing/corpus \
  --sample sess-1/The_Workshop/sample_000001 \
  --output /path/to/new/transfer-bundle \
  --run-id xr2-workshop-pilot-1 \
  --open-skate-sha OPEN_SKATE_COMMIT_SHA
```

Repeat `--sample` for up to eight samples. The output directory must not
exist. The exporter requires the original segment MOV, its `.aligned` marker,
segment manifest, complete WDA timing report, and a compact `frames.mp4` whose
frame timestamps uniquely match native MOV PTS. It requires strict Model 1
linear admission, accepted WDA calibration, and the frozen two-anchor corpus
timing screen (or in-range multi-anchor calibration). Missing or ambiguous
evidence rejects the whole bundle before writing it. Many prior alignments
deleted the MOV after extraction; those samples cannot pass this export gate.

The bundle contains `index.json`, one `trials/<id>.json` per sample, compact
video under `samples/<id>/`, and hashed source metadata, native MOV, segment
manifest, and WDA report under `evidence/`. All capture paths resolve within
the bundle. Top-level `video_size` is the native MOV geometry;
`capture.sample_video_size` is the compact clip geometry. `frame_pts_s` is
native MOV presentation time. `frame_times_s` is the aligned sample's time
relative to estimated visible touch onset. The capture carries explicit
SHA-256 hashes for the compact clip, native MOV, WDA timing report, and copied
segment manifest. `calibration.visible_onset_pts_s` is the source metadata's
visible onset anchor; every native PTS minus relative frame time must agree
with it within 0.25 ms. The original metadata is named
`*.source-meta.json`, so the bundle cannot enter Model 1 corpus discovery as
an ordinary calibrated `meta.json` sample. Every trial remains `split=pilot`
and `quality.training_admission=false`.

## Frozen attempt converter (active and no-touch)

The offline converter reads retained `original.mov`, `execution.json`,
`wda-timing.json`, `planned.json`, and `reservation.json` for each selected
frozen trial. Its sealed export plan inventories **every** pilot trial with
explicit `split`, `action_class`, and `parameter_cell`. The operator assigns
these fields; the converter infers neither action classes nor outcomes. The
bundle has no eight-trial cap.

```sh
PYTHONPATH=src .venv/bin/python -m trueskate_ai.data.workshop_attempt_convert freeze-plan \
  --manifest /path/to/frozen-pilot-manifest.json \
  --assignments /path/to/reviewed-assignments.json \
  --run-id xr2-workshop-attempts-1 \
  --open-skate-sha OPEN_SKATE_COMMIT_SHA \
  --trueskate-ai-sha TRUESKATE_AI_COMMIT_SHA \
  --output /path/to/new/export-plan.json

PYTHONPATH=src .venv/bin/python -m trueskate_ai.data.workshop_attempt_convert convert \
  --manifest /path/to/frozen-pilot-manifest.json \
  --plan /path/to/export-plan.json \
  --attempts-root /path/to/retained-attempts \
  --trial-id trial_01 \
  --output /path/to/new/trial-01-bundle
```

`reviewed-assignments.json` contains a `trials` list with exactly one row per
frozen trial, such as
`{"trial_id":"trial_01","split":"train","action_class":"no_touch_after_reset","parameter_cell":"no_touch_reset"}`.
Omitting `--trial-id` converts the full inventory and requires every attempt.
A separate `trial_01` conversion writes
`<attempts-root>/trial_01/qualification.json`. The live runner checks its
pilot-manifest and five source hashes before `--remaining`. Qualification
certifies only technical capture, calibration, and event mapping; it does not
admit a training example or certify a game outcome.

Every dispatched event must map one-to-one to a successful WDA timing record
inside its host call interval. Visible start and end centre controls fit WDA
monotonic time to native video PTS. The middle control is held out and must
pass both a visible-time residual and a scheduled-WDA-time residual. The 14 s
no-touch slot is a **virtual** time anchor interpolated between the start and
end WDA controls using frozen slot spacing. Missing detections or records
reject export; host call time never becomes a fallback label. Each compact
clip retains the exact native PTS of its 32 selected frames.

The copied segment manifest references and hashes raw WDA timing, execution,
planned attempt, and canonical pilot-manifest JSON. Both repositories re-audit
these files so an active attempt cannot be relabelled as an empty-contact
source. Recorded resets must equal the frozen known payload and lie outside
the sample crop. Every record retains `training_admission=false`.

## Synthetic Model 1 pilot source

`SyntheticLinearClipDataset` is a separate loader for Open Skate's
`open-skate-model1-synthetic-v1` clips. It requires a content-hashed manifest:

```json
{
  "schema": "trueskate-ai-synthetic-pretraining-v1",
  "source": "open_skate_synthetic",
  "admission_scope": "synthetic_pretraining_pilot",
  "partition": "train",
  "samples": [
    {"path": "sample-001", "meta_sha256": "64 lowercase hex digits",
     "video_sha256": "64 lowercase hex digits"}
  ]
}
```

Each sample must have Open Skate's explicit synthetic schema, revision
provenance, a two-point constant-speed linear command in the real model's
target range, and strictly increasing frame times. It must link through
`provenance.background_trial_path` and `background_trial_sha256` to a copied,
accepted, **train-split no-contact** `workshop-trial-v1` record under the
synthetic root. The loader verifies that record and the compact video, native
MOV, WDA timing report, and source manifest against their explicit hashes.
For a no-touch background, the source manifest must contain only calibration
or reset controls and an audited `no_touch_observation` with
`sample_command_dispatched=false` and a PTS window covering the exported
frames. The aligner does not emit that observation. The frozen-attempt
converter can produce it from a technically accepted bounded no-touch
recording; no such XR2 recording is present in this checkout.
The synthetic sample itself must not claim XR tap calibration. The loader
returns the same batch keys as `BasicLinearClipDataset` but is not wired into
the default training command.

Trace-only is the current priority. Its provenance names `recorded_ios`, a
content-hashed trace style and `visible_touch_onset_relative_seconds`; latency
must be zero because the label clock already starts at visible onset. Scene,
camera and physics identity are required only for `full_synthetic`. Both arms
retain and verify the original background trial JSON as well as its relocated
copy. Frames must cover lead-in, the complete stroke and lift-off. Corpus
manifest entries may specify a confined `evidence_root` for a per-background
bundle; many recipes then share one copy of native source evidence.

## Explicit H2 pretraining run

Once XR2 data and a sealed `model1_experiment` manifest exist, the separate
pilot command runs synthetic pretraining followed by the current real trainer:

```sh
PYTHONPATH=src .venv/bin/python -m scripts.model1.train_basic_linear_synthetic_pilot \
  --synthetic-root /path/to/synthetic-clips \
  --synthetic-manifest /path/to/synthetic-admission.json \
  --real-data /path/to/accepted-real-corpus \
  --experiment-manifest /path/to/sealed-real-experiment.json \
  --real-train-budget 1000 \
  --synthetic-epochs 2 --real-epochs 40 \
  --synthetic-max-steps 10000 --seed 0 \
  --out-dir /path/to/new/h2-pilot
```

The declared real budget must equal the sealed manifest's training partition
size. This prevents a synthetic arm from quietly using more real clips than
its scratch control. Run the scratch control (`real_only`) through the
existing `train_basic_linear_regressor.py` with the same real manifest, seed,
real epochs, batch size, real learning rate and schedule, model width and
image size. Both arms must select on the
same **real** validation partition. The pilot keeps the real test partition
unopened (`evaluate_test=False`); use the existing frozen evaluation protocol
once model selection is complete.

The pilot accepts one synthetic arm and one Open Skate revision per manifest.
Before creating an output directory, the H2 wrapper rejects any background
session or exact compact/native media hash shared with the sealed real
validation or test partitions. It requires held-out session metadata; an
unidentified held-out session cannot pass this leakage check.
It records the synthetic manifest hash, arm, source revision, pretraining
epochs/steps/seed, the pretraining checkpoint hash, real partition counts,
real manifest fingerprint and fine-tuned checkpoint hash in
`pilot_report.json` and checkpoint metadata. The real optimizer starts fresh
from the pretrained weights. The default real trainer has no synthetic source
or changed admission. This pilot wrapper does not expose resume for either
phase; an interrupted run retains its completed checkpoints for inspection,
then needs a new output directory for a fresh attempt. Pilot pretraining
checkpoints hold only plain values (library versions are strings) because
the real trainer loads them weights-only.

The H2 arms carry Open Skate's evaluator model names: `real_only` is the
scratch control above and `trace_synthetic` or `full_synthetic` is a
synthetic run. `real_only_compute_matched` spends one completed synthetic
run's pretraining budget on real clips instead:

```sh
PYTHONPATH=src .venv/bin/python -m scripts.model1.train_basic_linear_synthetic_pilot \
  --reference-pilot-report /path/to/h2-pilot/pilot_report.json \
  --real-data /path/to/accepted-real-corpus \
  --experiment-manifest /path/to/sealed-real-experiment.json \
  --real-train-budget 1000 \
  --real-lr 0.001 --real-lr-schedule constant \
  --out-dir /path/to/new/h2-compute-matched
```

The reference must be a `trueskate-ai-synthetic-pilot-run-v1` report with
`test_evaluated: false`, for the same sealed manifest fingerprint and
partition counts. It fixes the model width, image size, pretraining epochs,
steps, seed, batch size, learning rate and schedule, the examples per epoch
(`synthetic_samples`), and the real fine-tune epochs, seed, learning rate,
schedule, batch size, image size, architecture and completed optimizer steps.
Its steps must
equal `ceil(synthetic_samples / batch_size) × epochs`. A missing or
inconsistent field fails before the output directory is created, and
synthetic-only options are rejected. `--real-lr` and `--real-lr-schedule` must
equal the reference run's recorded values. Both reference checkpoint files
must exist, match their hashes, and reproduce the reported budget/provenance.
Older reports missing this information fail closed. The
fine-tune batch size is the reference batch size, because the wrapper uses
one batch size for both phases.

Pretraining opens only the sealed manifest's train partition, with clip
content hashes verified; it never reads validation or test clips. Each epoch
draws `synthetic_samples` train clips with replacement (repeating clips when
the real partition is smaller) through the synthetic arm's model, AdamW
optimizer, loss, batch size, learning rate and schedule, seed and step count. It
writes `real_train_pretraining.pth` with checkpoint kind
`real_linear_compute_matched_pretraining_v1`. The real trainer accepts it only
when its `experiment_manifest_fingerprint` equals the fine-tune manifest's,
`pretraining_partition` is `train`, `sampling` is
`replacement_fixed_examples_per_epoch`, and `reference_pilot_report_sha256`
is a lowercase SHA-256: the hash of the reference report's bytes, which the
trainer checks only for form. The same real fine-tune then runs with the test
partition unopened. `pilot_report.json` uses schema
`trueskate-ai-compute-matched-pilot-run-v1` and records `arm`, the
pretraining checkpoint metadata, the reference report's path, hash and
synthetic arm, both checkpoint hashes, the real manifest fingerprint and
partition counts, the fine-tune epochs, seed, batch size, learning rate and
schedule, real validation metrics, and `test_evaluated: false`.

## Trace-only endpoint/duration prediction export

The present linear model returns two endpoints and duration; it has no
independent onset or contact-presence output. Use Open Skate's sealed
`kind=model1_linear` evaluation with `candidate=trace_synthetic` and a frozen
bootstrap seed. After validation-only checkpoint selection:

```sh
PYTHONPATH=src .venv/bin/python scripts/model1/predict_workshop_linear.py \
  --split-manifest /path/to/workshop-split.json \
  --trial-export /path/to/verified-confirmatory-export \
  --real-data /path/to/accepted-real-corpus \
  --real-experiment-manifest /path/to/real-experiment.json \
  --real-only /path/to/scratch.pth \
  --real-only-compute-matched /path/to/compute-matched.pth \
  --trace-synthetic /path/to/trace-finetuned.pth \
  --output /path/to/new/validation-predictions.json
```

Validation is the default. Test requires explicit `--partition test` and the
same checkpoint files. The producer verifies the complete trial inventory,
source hashes, exact 32-frame decode, common architecture and real experiment
identity. Scored exports must link through `provenance.source_corpus_sample`
to every sample of the actual strict real holdout, with identical video,
metadata, session, command and frame times. Separately relabelling an exported
training clip cannot make it held out. Submitted duration uses WDA's integer
millisecond quantization; original nominal targets remain in source metadata.
Output hashes bind both the real manifest and checkpoints.

Open Skate's `assemble-linear` joins validation/test artifacts only when their
checkpoint/source hashes match, and its sealed scorer rejects missing or extra
eligible trials. No-touch controls remain in the inventory but are not linear
regression targets. The existing small aligned-corpus exporter remains
pilot-only; a full confirmatory aligned export must be integrated with the
sealed real cohort before this scoring command can produce a research result.
Technical attempt acceptance cannot bypass ordinary real-data admission.

## Bounded XR2 Workshop collection plan

`prepare_workshop_transfer_pilot.py` has **offline** `freeze`, `preflight`, and
`inventory` commands. It has no live `run` command. The existing XR1 kickflip
repeatability runner has useful recorder and foreground guards but hardcodes
XR1 service/UDID assumptions. Neither its gesture recipe nor its availability
checks qualify an XR2 run. A pending RIG-BOARD request is not an approved slot.

The operator supplies a JSON file with schema
`xr2-workshop-h1-candidates-v1`, `device: "iPhone_XR2"`,
`park: "The Workshop"`, `device_logical_size: [414,896]`,
`operator_review`, `settings`, `board`, and `initial_state` objects, plus
exactly four `single_contact` and two `no_touch` candidates. Unknown scene
objects can remain empty in a provisional freeze; preflight flags them as
missing. Each candidate records `id`, `condition`, `reason`, `source`,
`hypothesized_effect`, and explicit `pre_sample_reset`. Active candidates
have two normalized `points` and `times_ms: [0, duration_ms]`; duration is
50–1200 ms, and the quantized W3C path must avoid protected controls. H1
does not impose Model 1's slope or horizontal travel limits. No-touch
candidates have empty points/times and no sample WDA action. One uses the
5 s reset and one omits it, so the controls have distinct planned conditions.
These recipes are hypotheses, not known game effects.

The [candidate template](../research/experiments/XR2-WORKSHOP-TRANSFER-PILOT-CANDIDATES.template.json)
contains the four proposed commands and two controls. Its XR1-derived paths
are explicitly unqualified for XR2; settings, board, and initial state are
empty because they have not been measured. It can be frozen as a provisional
schedule, but `preflight` will report the missing XR2 scene and operator
review evidence. Filling those fields changes the sealed manifest and
requires a new freeze.

The [provisional 24-trial manifest](../research/experiments/XR2-WORKSHOP-TRANSFER-PILOT-PROVISIONAL.manifest.json)
seals this exact template and the historically documented instrumented WDA
revision from `mvp_collect_linear.sh`. It makes no claim that this revision is
currently installed or qualified for these XR2 commands. Its preflight exits
2 with `live_ready: false` while the board slot and measurements remain open.

```sh
PYTHONPATH=src .venv/bin/python scripts/collection/prepare_workshop_transfer_pilot.py \
  freeze --candidates /path/to/reviewed-xr2-candidates.json \
  --manifest /path/to/new/pilot-manifest.json \
  --wda-revision 40_LOWERCASE_HEX_DIGITS

PYTHONPATH=src .venv/bin/python scripts/collection/prepare_workshop_transfer_pilot.py \
  preflight --manifest /path/to/pilot-manifest.json \
  --board-evidence /path/to/board-approval-snapshot.json \
  --timing-qualification /path/to/xr2-timing-qualification.json
```

Freeze assigns each candidate once in each of four seeded blocks: exactly 24
reserved trial slots, with no adaptive replacements. Each slot is a separate
one-minute recording plan: centre control at 1.5 s, optional reset at 5 s,
active sample or no-touch interval at 14 s, reset at 22 s, centre control at
30 s, reset at 49 s, centre control at 57 s, stop at 59 s. The manifest seals candidate payloads, every command
payload, order, context, WDA build revision, and implementation file hashes.
These command times and controls still require XR2 operator validation. No
recording or training admission follows from freezing the plan.

`preflight` checks the manifest, a local RIG-BOARD ownership snapshot,
and a matching accepted timing qualification artifact. It **always** reports
`live_ready: false` and exits with status 2: a laptop file cannot prove current RIG-BOARD ownership,
XR2 WDA/Appium reachability, session idleness, recorder/tunnel state, True
Skate foreground, or the installed timing build. A separate reviewed XR2 live
runner must establish those conditions before any attempt; it must reserve
each slot before touching the phone, run the existing gameplay/foreground
guards, preserve every failure, retrieve one native MOV per attempt, and never
retry or replace an attempt. It must never build WDA, start or restart a
service, touch XR1, or modify shared tunnels/locks.

`scripts/collection/run_workshop_transfer_pilot.py` is that runner. It has
never run on XR2 and is exercised offline only
(`tests/test_workshop_transfer_live.py`). It runs on training-server only and
refuses the provisional manifest: it needs `operator_review.status:
"reviewed"` and non-empty `settings` (with a boolean `allow_idle_navigation`),
`board` and `initial_state`, so a new freeze comes first. `--trial-id`
accepts only the next unreserved slot (`trial_01` is the technical smoke
test); `--remaining` runs the rest in order and stops at the first failure. A
gap, or an incomplete or failed attempt, blocks all further runs. Before
opening an XR2 Appium session (4726, existing WDA 8103) it requires RIG-BOARD
exactly one live granted or active request on the whole board, exclusive and
owned by `codex open-skate-workshop-transfer`, no existing Appium or WDA session, True
Skate in front, an idle recorder, the root RemoteXPC tunnel and an XR2 tunnel
entry, zero leftover attachments (dry-run listing only), and an idle timing
build matching `wda_revision`. Each attempt writes `reservation.json` and
`planned.json` before any touch, then `initial-settle.json`,
`initial-scene.png`, the native `original.mov`, `wda-timing.json` and
`execution.json`; a failure adds `live-failure.json` and stops the recorder
once. It never builds WDA, starts or restarts a service, manages a tunnel, or
contacts XR1.

The operator's request status is authoritative for the grant. `now.who` may
still name the granting session (as on 2026-10-15); it is retained as context,
not substituted for the grant. Scheduled/pending, multiple live requests or
another owner's live request all block execution.

The schedule prepares each full guard up to 1.5 s before its slot and keeps
the 0.10 s dispatch lateness gate. Recording startup longer than 1 s aborts
before a touch; the 59 s hard stop is measured from the start call. Every
attempt resets and settles before recording. Recorded resets settle inside
the next preparation deadline. No slow guard follows the final control.
The former strict-xfail deadline test now passes. These are offline timing
guarantees; live XR2 timing remains unmeasured.

Attempts live only under
`/Users/training-server/Desktop/XR2-WORKSHOP-TRANSFER-PILOT/attempts`, with a
manifest binding at its parent. There is no live `--attempts-root` override.
Trial 01 is no-touch technical qualification. `--remaining` requires its
independently produced, hash-verified `qualification.json`; failed attempts
cannot be replaced by selecting a fresh output directory.

A review may explicitly set `scope: trial_01_no_touch_technical`. That scope
authorizes only the first no-touch qualification, while leaving active probes
unqualified. Both the CLI and underlying runner reject later trials or
`--remaining` under this scope. Broader candidate review requires a new freeze.

After recordings have been collected under a separately approved procedure,
run `inventory` on a laptop:

```sh
PYTHONPATH=src .venv/bin/python scripts/collection/prepare_workshop_transfer_pilot.py \
  inventory --manifest /path/to/pilot-manifest.json \
  --attempts-root /path/to/retained-attempts \
  --report /path/to/new/native-mov-inventory.json
```

This read-only pass accounts for all 24 slots including absent or failed
attempts, hashes each retained `trial_XX/original.mov`, and probes exact native
frame PTS and 828×1792 geometry. It does not modify MOV files, estimate touch
onsets, label game outcomes, or admit anything to a training corpus.
