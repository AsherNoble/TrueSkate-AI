# Export aligned XR2 Workshop clips for Open Skate

The offline exporter packages one to eight existing XR2 Workshop samples into
`workshop-trial-v1` records. Each record pairs the WDA command submitted to
iOS with a compact clip, its frame times in the native recording and the
evidence used to align them. Screen contact and trick outcome are unmeasured.

With the project environment active and `ffprobe` on the path, run this command
from the checkout. Repeat `--sample` for each sample in the same bundle.

```sh
PYTHONPATH=src python -m trueskate_ai.data.workshop_trial_export \
  --source-root /path/to/existing/corpus \
  --sample sess-1/The_Workshop/sample_000001 \
  --run-id workshop-transfer-pilot \
  --open-skate-sha FULL_OPEN_SKATE_COMMIT_SHA \
  --output /path/to/new/transfer-bundle
```

The default `model1_strict_linear` scope uses the linear loader's admission
criteria. The optional `h1_known_command` scope also allows single-contact,
two-point, constant-speed gestures outside the model's target range. Both need
the native MOV, the aligned segment manifest, the source WDA timing report,
accepted calibration and an unambiguous native frame time for each clip frame.
If the original MOV was discarded, the sample cannot be exported.

The output directory must be new. Its `index.json` lists the trials, `samples/`
holds the compact videos, and `evidence/` holds the original MOVs, metadata
and timing reports. Each trial records native MOV frame times as
`capture.frame_pts_s` and times relative to estimated visible onset as
`capture.frame_times_s`. The bundle is labelled `split=pilot` and
`quality.training_admission=false`.
