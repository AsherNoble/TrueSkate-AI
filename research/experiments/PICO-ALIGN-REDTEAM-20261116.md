# Pico alignment red team — 2026-11-16

Question: break the approved three-clip correction before wider relabelling/training.
Result: supported hold gestures are corrupted; fitter accepts contradictory/static evidence; normal training still uses old labels.
Decision: retain the three operator approvals but do not promote v3 to general corpus use yet.
Next step: fix the shared report-path contract, fit admission and training integration, with regressions below.
Link: trustworthy Model 1 training labels → expert labels → Model 2 kickflip loop.

## Scope and method

User explicitly requested red-team agents, then an additional `attack_everything` agent scoped to this code and its immediate surroundings, not the project generally. Three initial reviewers independently attacked fitting, sampling/contracts, and training integration; the fourth completed the cross-layer adjacent-code attack. Parent reran their concrete reproductions. All checks were offline/synthetic or source/history inspection; no rig, collection, paid training or test-set scoring. Production implementation was not changed during the audit.

The three approved real clips remain approved. The following failures show why that result and 30 passing checks did not establish safe generalization to other supported gestures or a protected training pipeline.

## Ranked findings

### 1. High: interpolation invents motion during a real hold

`collect_pico_gestures.transitions()` stores only changed states. It drops the last unchanged report before movement. Both the fitter and `aligned_states()` treat the resulting sparse changes as adjacent path samples. The current hold test retained a duplicate report that the real collector removes.

Reproduction uses actual `pico_gestures.knots`, `Submission` and the exact collector transition function: hold x=.2 for 800 ms, then move toward .8 over 40 ms. Saved reports jump from x=.2 at 100 ms to .45 at 916.667 ms. The sampler yields x=.322449 at 500 ms and .444898 at 900 ms, when the intended position is still .2: up to **101.4 horizontal screen points** of hold error. This is a valid supported gesture, not malformed input.

Fix: preserve/reconstruct the last unchanged sample before motion in one canonical path shared by fit and output. For old recordings, use known schedule/report timing only where justified; refuse ambiguous gaps. Do not merely change output while fitting the wrong path.

### 2. High: fit success conceals conflicting observations

`fit_motion_offset()` measures residuals of retained per-gesture medians, not all observations.

- Eight gestures each observed at offsets .76/.84 s: accepts .80 s with zero reported p90 scatter, though every observation is 40 ms away.
- Eight gestures at .80 s and seven at .90 s: accepts .80 s with zero scatter after discarding nearly half the gestures.

Fix: enforce within-gesture consistency, minimum retained fraction and temporal coverage; include rejected observations in diagnostics. A good median is not evidence of a single valid recording clock.

### 3. High: static scenery can pass as moving evidence

`moving_tip()` sees one image at a time; its speed check measures the supplied path, not observed head motion. A synthetic fixed orange trail-shaped image repeated unchanged across eight path repetitions produces an accepted offset .817911 s with effectively zero gesture scatter. The extracted endpoint barely moves while video time advances.

Fix: require endpoint progression consistent with elapsed time, and background/appearance evidence. This deliberately adversarial synthetic result does not establish that scenery fooled the three real recordings.

### 4. Medium: speed changes bias the spatial trail model

The fitted spatial exponential assumes constant speed, but admission checks straightness without checking speed consistency. An independently rendered fading trail changing 1200→300 points/s 10 ms before its endpoint gives an accepted endpoint **18.161 ms ahead** of truth (fit RMSE .0286, below .10). Changing 600→2400 gives **9.188 ms behind**.

Fix: initially use constant-speed sections as anchors, or render the known temporal path history instead of a single spatial decay.

### 5. High: normal training still takes the defective route

`label_pico_recordings.py` still calls old `pico_labels.frame_states()`. `build_pico_bundle.py` globs those `*.labels.npz` files without sampling-version checks. The new alignment script writes isolated `labels.npz`/`alignment.json`; its layout and provenance are not consumed by the standard builder. `PicoClipDataset` reads old states directly. The review fix has not protected future training.

Fix: explicit corrected-label generation, with required label/sampler provenance in new bundle creation and training admission. Preserve historical bundles, but do not silently admit them to a new corrected run.

### 6. High: label changes do not change bundle identity

`pico_clips.bundle_hash()` hashes only `bundle.json`, whose entries name files without their contents. A synthetic target changed x=.3→.8, loaded successfully, and kept the same bundle identity. That identity is used for upload/checkpoint compatibility. A stale/corrected mixture can therefore escape the existing check.

Fix: bind actual label contents and sampling version to bundle/checkpoint identity. This is cache/compatibility correctness, not a research freeze protocol.

### 7. Medium: a real short second-finger contact escapes clip admission

The additional `attack_everything` agent reproduced this using actual gesture generation, `Submission`, receiver 2 ms timing and collector compression. A valid 20 ms second-finger gesture produces down/up reports at 318/334 ms. One dropped native frame, with video phase 2 ms, leaves frames at 302/335.333 ms. The allowed 33.333 ms gap contains the whole contact: zero sampled second-contact frames, and `clip_starts()` admits `[0]` as single-finger.

Fix: retain source contact intervals and check interval overlap for admission before reducing events to frame labels. The same loss can affect counting short first-finger gestures. This is supported input, not proof the three approved clips contain this fault.

## Secondary defensive gaps

Synthetic malformed/truncated inputs can retain contact indefinitely after a missing final lift or accept out-of-range states. A hand-edited bundle can place the same recording in train and validation; normal builder assignment does not do this. Source/bundle-root `.menu` markers are ignored by the Pico path in the synthetic reproduction. These are not evidence of actual corpus contamination, and marker conventions need integration with the source contract rather than assuming any arbitrary marker placement is authoritative.

## Historical attribution

The specific stepwise Pico sampler entered Git on 2026-11-13 (`29219824`; bundle integration `67e4c2e6`). Older Trick Model 1 already used `Gesture.positions`/interpolation; Model 2's `touch_states` already used `np.interp`; Linear Model 1 uses endpoint/duration targets. The current journal says Pico retraining is held. The audit found no evidence of a completed real training run on this Pico bundle. **“All previous training runs used this specific defect” is not established.** Other historical timing errors remain a separate question.

## Reproduction

From the session worktree, using the main checkout's `.venv/bin/python`:

```sh
PYTHONPATH=src <main-venv-python> research/evidence/PICO-ALIGN-REDTEAM-20261116/sampling_repro.py
PYTHONPATH=src <main-venv-python> research/evidence/PICO-ALIGN-REDTEAM-20261116/fit_repro.py
PYTHONPATH=src <main-venv-python> research/evidence/PICO-ALIGN-REDTEAM-20261116/speed_repro.py
PYTHONPATH=src <main-venv-python> research/evidence/PICO-ALIGN-REDTEAM-20261116/training_repro.py
```

Also run `contact_admission_repro.py` from the same evidence folder for finding 7. Small source/results are retained beside the scripts. Training reproduction writes synthetic scratch files under `tmp/redteam-training`, never the corpus. Recommendation: fix findings 1/2/3/5/6 before corpus promotion, restrict speed-change anchors for finding 4, then regenerate a separate corpus candidate and assess validation-selected training without rescoring the test split.

## Synthesis and recommendation

The shared problem is conflating compressed change events, a continuous trajectory and frame-sampled training targets. Use a canonical trajectory with explicit contact intervals, then fit/sample/admit from that contract. Add a regression through the real producer: generator → receiver timing → receipt compression → path reconstruction → sampling → clip admission → training targets. Fix the hold and training-route blockers first; then false-fit admission and event-aware clip exclusion. Do not solve these failures by further tuning a global offset.
