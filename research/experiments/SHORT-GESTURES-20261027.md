# Fast, short gestures: research and implementation map — 2026-10-27

Question: what has the project established about commanded, delivered and visible gestures?
Result: repeatable delivery warps, trail-measurement errors and model errors are distinct.
Decision: extend existing native-touch measurement to the current short direct gestures before blind scaling.
Next: scope that measurement; no new rig work or cloud spend is launched here.
Link: [system map](../SYSTEM_MAP.md); retrospective synthesis, no new scoring.

## Leading findings

| Investigation | Established result | Limit |
|---|---|---|
| Linear duration×length,135clips | Board moves in120/120at15–50ms,0/15at10ms;19flicker-only clips still move it | One session,30Hz video; no universal input-collapse threshold |
| Curved100clip audit | Good/judged rises from12%below16ms mean segment spacing to91%at≥150ms | Visual fidelity assessment; timing/shape/rendering are entangled |
| Simulator transfer | Native compiled events match inputs, but delivered paths ease/quantize;10×20ms moves take333.3ms;15/16ms cases can merge | Local iOS18.6simulator, not physical short-XR proof |
| Physical UIKit helper,80requests | Tested400–800ms trajectories have highly repeatable positions/releases and repeatable4.8–9.9pt deviation from linear timing | W3C route; frozen hold-observability gate failed, approved amended gate passed; not75ms direct gestures |
| Trail study | Half-intensity~92ms,old detector visibility~194ms; centroid/leading-edge estimates differ | Position alone cannot establish hold/release; background/retracing confounds remain |
| Model1linear diagnostics | Reviewed28/30endpoint misses retain visible true tips; narrow time read reduces short failures15% | Older linear model;85%of those short failures remain |
| Trick Model1MVP | 99%on-time at both ends on old test;90%within5%path,37%within2%; pop endpoints median13pt short | Model error and command/trail disagreement are not fully separated |
| Outcome tolerance | Known kickflip19/19despite~100ms start-gap variation; XY shifts land10/10at0,8/10at2%,1/9at5%,0/10at10% | One recipe; whole-path shifts differ from model errors |
| Model2raw comparison | Exact raw Varial lands, trained output fails, restored path lands | Establishes a separate learned-path problem, not universal executor accuracy |

## What development already exists

- Instrumented WDA timing and validated client reports separate request entry,
  preparation, iOS submission/completion, stability wait and return. These are
  command/callback clocks, not independently measured contact or display times.
- Native-video decoding, original PTS, start/end clock fits, held-out middle
  controls, exact-frame review and contamination checks underpin the measurements.
- Native UIKit helper buffers normal/coalesced touch coordinates/timestamps and
  callback/display clocks separately; physical dispatcher, analyzer and replay
  evidence are retained on the unmerged branch below. Do not call it a shipped
  production touch-logger feature.
- Simulator logger, source-backed easing analysis, boundary probes, mathematical
  inverse and duration predictors are research artifacts. No general physical
  compensation fix was deployed; adding waypoints changes scheduling itself.
- Trick Model1uses120native60Hzframes,50–600ms contacts,1–4pieces≥40ms,
  including zero-distance holds. Those floors are conservative support choices,
  not measured universal physical limits. Multiple contacts are modeled per clip.
- Trick admission re-times individual gestures against visible-path brightening,
  retaining recording/estimate fallback provenance. It changes timing alignment;
  it does not calibrate away every intermediate position/speed/endpoint error.
- Direct WDA gestures avoid W3C preparation/stability overhead. One request per
  contact prevents bundled sequential paths being drawn as one connected gesture.
  The remaining~250–300ms return gap is measured and affects replay scheduling.
- Timing-safe complete-plan execution now preserves curves/holds, explicit initial
  pauses and serialized requests, records actual timing, and runs with freshness,
  ownership/foreground, calibration and20s guards. It does not replan mid-sequence.
- Pico USB report generation works at3ms spacing; tested motion supports throughput.
  Clean1ms game-contact delivery and reliable curved transfer remain unvalidated.

## Important corrections and negative results

A missing/tap-like trail does not prove that no movement reached the game.
The early apparent170ms hold collapse in curved clip67 was invalidated:retracing
and old glow fooled the tracker. A single fixed lag or speed multiplier does not
explain every path. The compensation study's2ms duration MAE applies to its long-
segment simulator domain; boundary cases can miss by hundreds of milliseconds.
The physical helper's8.33ms grid is not the simulator's~16.67ms grid.

Delivery need not equal the requested straight time profile for command-labeled
Model1training to work: a stable, observable mapping can be learned through the
same executor. It does not automatically recover original human finger motion,
transfer between executors, or undo stochastic/missing input. A small curved
learning pilot did run:320training clips,25%of80test clips recovered, validation
still improving; replay was skipped. This was not proof of reliable human transfer.

## Source and development locations

Main-branch records:
- [Linear length](LINEAR-LENGTH-20261003.md),[curved audit](CURVE-AUDIT-20261003.md),
  [jagged probe](CURVE-JAGGED-20261002.md).
- [Linear failure analysis](M1-DIAG-20260928.md),[decoder readout](M1-ENDPROBE-20260930.md),
  [trick MVP](MODEL1-TRICK-MVP-20261016.md).
- [Repeatability](KICKFLIP-REPEATABILITY-20261009.md),
  [position tolerance](KICKFLIP-TOLERANCE-20261015.md),[Pico](HID-USB-20261006.md).

Unmerged retained branch `codex/learn-replay-pilot-20261013`, tip
`0e1d0f3ba81c43f03573ab25842950f29d6e7ad0`:
- `research/experiments/EXEC-TRANSFER-20261013.md`:simulator, trail, label semantics,
  decoder/refit and compensation investigations. Reports/scripts are in its
  `research/evidence/EXEC-TRANSFER-20261013/`; some original temporary media is lost.
- `research/experiments/PHYSICAL-TRANSFER-20261013.md`:helper80and game20cohorts.
  Helper source `research/evidence/PHYSICAL-TRANSFER-20261013/helper/main.m`;
  `run_helper.py`,`analyze.py`,`analyze_game.py` alongside it. Logs/code remain.
- `research/experiments/LEARN-REPLAY-PILOT-20261013.md`:430admitted/600slots,
  320train/30validation/80test; unchanged curved-model pilot and timing analysis.
Recover a record with `git show <tip>:research/experiments/<record>.md`.
No source from that worktree is changed or merged by this synthesis.

Current code: `src/trueskate_ai/collection/wda_action_timing.py`,
`src/trueskate_ai/model1/trick/{contract,recording,admission,model,decoder}.py`,
`src/trueskate_ai/sim/timed_waypoints.py`, `src/trueskate_ai/model2/scene/`.

## Recommended next discriminator

Reuse the physical helper approach with the actual current direct endpoint and
representative75ms pop /60+40ms flick, including holds and multiple repeats.
Keep delivered touch timestamps/positions separate from game-video trail timing.
This tests the command→touch link feeding Model1labels, before using more credits.
If short delivery is stable, assess learning its command inverse and path coverage;
if it is inconsistent or omits required motion, improve delivery/hand execution
before scaling those labels. Scope any rig use separately; no new test is run here.
