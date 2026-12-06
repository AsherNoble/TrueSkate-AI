# TrueSkate-AI

Behavioural cloning for the iOS game True Skate. The inverse dynamics model
(IDM) learns to recover touch gestures from gameplay clips; the policy learns
to play from expert recordings labelled by the IDM. Collection runs on physical iPhones
through Appium/WebDriverAgent and bounded XCTest screen recordings.

**Current work:** the first end-to-end kickflip in Workshop, which needs a rough
curved IDM that can read real trick-speed gestures. Linear IDM is the
current trained model; hold, heatmap and temporal variants remain runnable
experiments. The policy is implemented but unfinished; this repository does not
claim an expert gameplay policy. CMA-ES and PPO are retired; their history and
useful results remain accessible.

## Start here

- [System map](research/SYSTEM_MAP.md): what we're building, what's blocking, the open decision
- [Recent journal](research/JOURNAL.md)
- [Workflow commands](docs/WORKFLOWS.md)
- [Gesture and coordinate contract](GESTURES.md)
- [Rig deployment and rollback](DEPLOYMENT.md)
- [XR remote control: launch, diagnose and recover](docs/XR_CONTROL.md)
- [Research archive and recovery](research/ARCHIVE.md)
- [Rig reconciliation](research/history/RIG_RECONCILIATION.md)

## Setup

Python 3.11+, with `.venv` as the sole virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
git config core.hooksPath .githooks   # refuse commits on main
```

For offline training/tests only: `python -m pip install -e '.[training,test]'`.
The `device` extra adds macOS Apple Vision bindings; `cloud` adds Modal.
Physical collection also needs Appium, WebDriverAgent, ffmpeg and
libimobiledevice. Device UDIDs and credentials live in the private, gitignored
`.env`. XR phones normally live on `training-server`.

## Layout

| Package | Responsibility |
|---|---|
| `collection` | XCTest capture, calibration, contamination guards and colour capture |
| `data` | Sampling, clip decoding, labels, corpus audits/manifests and shards |
| `idm` | Hold, heatmap, temporal and linear variants; scaling and certification |
| `policy` | Gesture tokens, gesture assembly, sequence policy and inference |
| `sim` | Device sessions, normalised gestures and touch execution |
| `vision` | Shared scene, board and OCR utilities |
| `monitoring`, `utils` | Monitoring and shared utilities |

Canonical entrypoints are in `scripts/collection`, `scripts/idm`,
`scripts/policy`, `scripts/data`, `scripts/inspect`, and `scripts/ops`.
Old training/cloud/collection script paths are compatibility launchers for
existing deployment callers. Datasets and checkpoints are external artifacts;
the archive index explains what Git preserves and what it does not.
