# Confirmatory XR2 Workshop aligned export

This offline path exports a **complete sealed real Model 1 linear cohort** as
`workshop-trial-v1` records for the trace-only comparison. It reads existing
aligned samples; it does not collect, align, train, score, or admit a transfer
JSON into training. The existing at-most-eight pilot exporter remains separate.

## Inputs and freeze order

Before confirmatory capture, freeze a protocol JSON listing every planned
attempt, its train/val/test split, and the trace-only evaluation. Keep every
attempt in the inventory after capture, including failed recordings, rejected
alignment, strict-loader rejections, and slots not run. The exporter can check
completeness against this protocol; it cannot prove when the protocol was
created. Retain the original protocol and acquisition logs for that audit.

Example protocol shape (illustrative values, not a real XR2 schedule):

```json
{
  "schema": "xr2-workshop-confirmatory-protocol-v1",
  "attempts": [
    {"attempt_id": "run01_slot001", "split": "train"},
    {"attempt_id": "run09_slot001", "split": "val"},
    {"attempt_id": "run15_slot001", "split": "test"}
  ],
  "evaluation": {
    "kind": "model1_linear", "candidate": "trace_synthetic", "seed": 2026,
    "scales": {"endpoint_xy": 0.03, "duration_s": 0.10},
    "action_classes": ["linear"]
  }
}
```

After alignment and strict real-cohort sealing, prepare an assignments JSON
with **exactly one row per protocol attempt**. Each admitted row needs a
`source_corpus_sample` relative to the real corpus root, its explicit class
and parameter cell, and nonempty measured context objects. An excluded row
retains an explicit reason and cannot claim a real cohort sample. In a real
study, retain the corresponding failed attempt evidence beside the protocol;
the exclusion reason is an audit label, not a substitute for raw evidence.

```json
{
  "schema": "xr2-workshop-confirmatory-assignments-v1",
  "attempts": [
    {
      "attempt_id": "run01_slot001", "split": "train",
      "disposition": "admitted",
      "source_corpus_sample": "run01/The_Workshop/sample_000001",
      "action_class": "linear", "parameter_cell": "cell_train_001",
      "settings": {"verified_setup_record": "example"},
      "board": {"verified_board_record": "example"},
      "initial_state": {"verified_initial_state_record": "example"}
    },
    {
      "attempt_id": "run01_slot002", "split": "train",
      "disposition": "excluded", "exclusion_reason": "alignment failed"
    }
  ]
}
```

The examples above are fragments: a real protocol requires nonempty train,
validation, and test partitions and validation/test coverage of every declared
action class. A `model1_experiment` manifest must contain precisely
`train`, `validation`, and `test` partitions, with immutable sample content
and exact command keys. Parameter cells, sessions, recordings, and normalized
commands cannot cross splits.

## Offline commands

Run from the TrueSkate-AI checkout, with `PYTHONPATH=src` and its `.venv`:

```sh
PYTHONPATH=src .venv/bin/python -m trueskate_ai.data.workshop_confirmatory_export freeze \
  --source-root /path/to/strict-real-corpus \
  --real-manifest /path/to/sealed-model1-experiment.json \
  --protocol /path/to/pre-frozen-protocol.json \
  --assignments /path/to/complete-assignments.json \
  --run-id confirmatory-run-id --open-skate-sha FULL_OPEN_SKATE_COMMIT_SHA \
  --output /path/to/confirmatory-plan.json

PYTHONPATH=src .venv/bin/python -m trueskate_ai.data.workshop_confirmatory_export export \
  --source-root /path/to/strict-real-corpus \
  --real-manifest /path/to/sealed-model1-experiment.json \
  --protocol /path/to/pre-frozen-protocol.json \
  --assignments /path/to/complete-assignments.json \
  --plan /path/to/confirmatory-plan.json \
  --output /path/to/new-confirmatory-export
```

`freeze` seals the raw input file hashes, real manifest fingerprint, complete
cohort content fingerprints, all attempts, explicit assignments, and the
native MOV/WDA/segment evidence and frame PTS for every admitted sample.
`export` rechecks all of them by calling the strict aligned-sample preparation
for **every** admitted sample. Both steps require accepted timing calibration,
matching WDA command
evidence, a native MOV with uniquely identified native frame PTS, the segment
manifest, a 32-frame compact clip, and exact source hashes. Missing native
MOV or any changed source aborts before an output directory is published.
The export has no eight-sample pilot limit and never re-labels a pilot JSON.

The output contains `trials/*.json`, `index.json`, `split-manifest.json`,
`confirmatory-plan.json`, and copied content-addressed media/evidence. The
index retains the full attempt count and every excluded attempt. The split
manifest contains admitted strict real samples, in Open Skate's canonical
format, for `scripts/model1/predict_workshop_linear.py`; excluded attempts
remain in the sealed plan and index because this aligned-sample path cannot
invent accepted trial records for failed raw captures. The prediction producer
independently checks the real validation/test sample links and media hashes.

All submitted waypoints describe **commanded WDA touches**. They are not a
measurement of physical screen contact or proof of a game outcome. Every
exported trial has `quality.training_admission=false`.
