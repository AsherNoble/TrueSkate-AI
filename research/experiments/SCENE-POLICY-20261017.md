# Workshop scene policy integration — 2026-10-17

Question: can Model1 labels from mixed human attempts train Model2 to generate complete live trick sequences?
Result: raw replays land Hard Flip and Varial Kickflip (operator);20 learned arms yield no successful reproduction.
Decision: the pipeline operates, but the learned multi-trick milestone remains unmet; preserve raw labels and all failed arms.
Next: recommend preserving proven complete paths while first training scene selection; no further training tranche is authorized.
Link: [execution evidence](../evidence/SCENE-POLICY-20261017/execution-summary.json), branch `codex/scene-policy`.

## Pipeline and contracts

Six recent RGB207×448 frames at30Hz over167ms enter Model2, ending before the first labelled touch. No trick name or requested action enters the network. Dataset and live use the same temporal sampler and RGB preprocessing; live arrays now match cached contiguous NCHW layout exactly.

Eight candidates each predict a complete variable-length sequence: gesture count, segment counts, motion/hold choices, normalized coordinates, durations and inter-gesture gaps. The joint likelihood sums all masked terms within a candidate before mixing candidates; scales are0.02 screen units and50ms. Inference samples one candidate once, with no averaging, constituent switching, added coordinate noise or resampling after rejection. Capacity comes from the reviewed corpus, not Model1's four-gesture window.

The general `scene_sequence_v1` interface retains curved paths, stationary holds, pauses and onset offsets;2–15 timed points per path, with no Model1-specific duration limit. The direct WDA compiler is separate from the existing W3C payload method. It checks complete paths before/after XR quantization and rejects unsafe/protected-control or collapsed moving paths before touching. It never shortens or straightens a source to make it executable.

Each gesture uses one direct HTTP request. The sequence clock begins at first submission after inference; later submissions wait until both the predicted onset and preceding request return. Requested/actual times and payloads remain in execution evidence. The first submission requires newest input receive age≤250ms; that does not measure physical capture latency. Execution is bounded20s, without automatic retry. XR1 logical414×896 is verified; hardware compatibility is not established.

`scene_dataset_v1`/`scene_policy_v1` stay distinguishable from legacy formats. Old Model1 artifacts, loaders and test data remain untouched. Human-review pages extend the temporary native-frame review server rather than static pages.

## Human data and review

Operator supplied30 complete attempt clips, totalling99.913s, from Downloads/Clips. Copies are renamed `workshop-attempt-001.mp4` through030 in ignored `data/workshop-scene-demos-20261017/`; originals are unchanged. This is substantially less than the original ten-minute aim. Operator confirmed iPhone11, logical375×812, exports750×1624 at60Hz. No exact file duplicates; native timestamps are monotonic and decoder-counted, because header frame counts are unreliable.

Per operator direction, assign IDs and split complete clips before extraction; parent recording IDs are optional. Momentum inherited from preceding attempts is intended scene input. With this small convenience sample, validation is a diagnostic, not evidence of broad generalization. Trick names are optional reporting metadata only.

Fixed Trick Model1 MVPv0,128×288,epoch46 uses overlapping120-frame windows, stride60. Join raw position/contact/down/up predictions by distance from window boundaries with deterministic ties, then decode whole episodes. Do not concatenate separately decoded gestures or truncate to four. Native timestamps and additional pre-touch context remain intact. Short clips016/021 pad only Model1 input context, retaining real output frames and explicit warnings.

Model1 proposes112 touches. Every episode has a four-segment-fit warning; six have duration-support warnings. These expose training limits rather than authorizing silent simplification. Raw predictions remain beside separate review/correction sidecars.

[Operator action review](../evidence/SCENE-POLICY-20261017/action-review.json):27 usable, one incorrect025, two incomplete ratings explicitly rejecting flawed sources004/011. Those two are source exclusions, not Model1 failures. The source outcome field was removed entirely, preserving draft identity and existing ratings. No source landing labels were requested.

A one-export boundary-checkbox waiver was explicitly requested by the operator, recorded in the receipt/sidecar and applied only to that export. Normal validation was restored; the review server stopped after export. All other path/context checks remain strict.

[Coverage](../evidence/SCENE-POLICY-20261017/action-coverage.json) retains21 raw examples:15train/6validation, capacity6gestures/4segments. Six otherwise usable examples fail context/path checks:001/021/028/029/030 lack pre-touch history;024 is unsafe;028 also collapses under quantization. Incorrect025 is unsafe too. Nothing was repaired or moved across splits. All caches were loaded/checked. [Repertoire inventory](../evidence/SCENE-POLICY-20261017/repertoire-coverage.json) includes all30 sources and exclusions; HUD names are provisional and may persist from a preceding trick.

## Replay evidence: Model1 labels to WDA

[Execution summary](../evidence/SCENE-POLICY-20261017/execution-summary.json) separates raw replay, assisted visual references, executor control and learned stages. Reviewed replay landings cannot count toward the learned full-chain milestone.

| Evidence | Observed result |
|---|---|
| Raw replay11, source019 | Operator confirms landed Hard Flip; HUD129;3,566 native frames; calibration residual−7.711ms. [Verdict](../evidence/SCENE-POLICY-20261017/replay-11-outcome.json) |
| Raw replay12, source008 | Operator confirms landed Varial Kickflip, poor quality;3,563frames;+0.360ms. This overrides the agent's provisional Varial Heelflip HUD reading. [Verdict](../evidence/SCENE-POLICY-20261017/replay-12-outcome.json) |
| Raw replay13, source020 | Agent sees KICKFLIP50 and upright return, not a double;3,566frames;+3.409ms. Operator verdict pending |
| Other raw replays | Source017/002/005/007/022 end underside-up;016/014 show OLLIE/upright return. Source HUD names are provisional; formal operator outcomes remain pending |
| Assisted references06/10 | Agent visual reconstructions of017/016, not instrumented touch truth. Both miss intended behavior: FAKIE/upright or underside-up. Not used in training |
| Downstream control01 | Exact approved candidate19 with original scheduling unchanged: KICKFLIP/upright by agent inspection;3,536frames;−2.407ms. Operator verdict pending |
| Technical replay02/03 | Acquisition gap / first calibration-marker deadline; zero trick touches. Retained and counted, not silently replaced |

All executable replay recordings through15 pass native frame-count/timing admission. Raw plus approximate reference failures do not isolate Model1 error while the known-good control works; setup/human-to-WDA transfer remains unresolved for those behaviors. Two confirmed raw replay behaviors establish useful label/executor transfer, not Model2 success.

## Training and complete-candidate diagnostics

With explicit operator approval to upload the21 six-frame observations and labels to private Modal storage, ran one width64/layer1, seed0 model, batch8, AdamW3e−4. Early stopping after ten unimproved validation epochs ended at48; validation selected38 (jointNLL448.114). No test scoring, second architecture/seed or corrected-label training comparison.

[Training summary](../evidence/SCENE-POLICY-20261017/training-summary.json) records US$0.685952 reserved conservatively, not a billing claim. Checkpoint/history/diagnostics remain in the private volume `trueskate-models:/scene-policy-v1/scene-20261017-raw-01/training/` and ignored local cloud folder. The600s cap and approved US$10 total budget were respected.

Validation:23/48 candidate outputs invalid;2/6 sampled outputs invalid. Normal/blank/shuffled jointNLL448.114/446.327/451.816 and nearly constant mixture probabilities provide little evidence of useful scene dependence. Candidate variety/loss is not a landed behavior.

[Training candidate groups](../evidence/SCENE-POLICY-20261017/training-candidate-groups.json): candidate5 best fits9/15 training examples, including opposite second-gesture x changes−0.245..+0.399; its live output barely moves sideways. The whole-sequence objective prevents mixing heads but does not prevent one head averaging incompatible examples. Offline packing/likelihood audit found no target-alignment or cross-gesture candidate-mixing defect.

The unconstrained end-to-next-start gap can be more negative than the independently predicted duration, producing decreasing/negative onsets. Four of eight heads on a saved live scene are invalid, about35% probability mass. The decoder rejects them rather than clipping, reordering or resampling. Positive onset intervals could remove this structural failure while preserving overlapping gestures, but change timing targets/checkpoint semantics and require compatible version handling and retraining.

## Live latency and v1 learned arms01–10

| Learned result | Count | Evidence |
|---|---:|---|
| Executed |2|02/05 both naturally sample candidate5; no identifiable trick by agent inspection; calibration accepted |
| Stale before first touch |5|01/03/04/06/07 at251–301ms receive age; no retry |
| Invalid prediction |3|08/09/10 reject unordered or negative onsets; no trick touches |

Learned02:3gestures,151.75ms inference,246.884ms receive age;3,566frames,−6.283ms residual. Learned05:3gestures,143.996ms inference,202.043ms age =21.260ms pre-inference+35.960ms foreground guard+small remaining overhead;3,565frames,−1.623ms. No learned landing is established. Ten of20 learned slots remain; no candidates were forced to manufacture diversity.

Rig CPU model-only median/p95: width128/two177/196ms, width64/one155/186ms. Runtime-only four-thread channels-last convolution plus frozen/fused encoder preserves outputs within4e−7; portable checkpoints remain unchanged. Matching live input's contiguous NCHW strides to cache/warm-up saves~15ms (110/133ms versus125/148ms). These exclude preprocessing/guards; live freshness remains marginal.

A10s no-touch stream diagnostic received248 frames (~25fps),43/51ms median/p95 gaps. Acquisition waits≤1s for valid history containing a newly received frame; the six-frame sampler remains unchanged. Condition notifications avoid polling wake-up delay before inference; transport errors abort immediately. No extra polling occurs between gestures.

Multi-megabyte observation and successful decision writes now occur after recorder/timing stop, with exact frames retained even on rejection. Write failure is explicit. Foreground-guard timing and input age at inference start survive stale aborts. Marker scheduling reuses existing `deadline_sleep`, prepares guards500ms early and preserves original0.5/28/57.5s targets and100ms lateness gate.

In-process direct HTTP replaces subprocess curl (read-only status median142ms versus36ms). It has one total deadline, bounded responses, cleanup and no retries. Requests still return about350–850ms for these short gestures, delaying later onsets by69–253ms in recent replays. WDA was not rebuilt or restarted. Exact50,000µs native frame gaps tolerate1ns binary subtraction error;50,001µs still rejects, with timestamps/video unchanged.

## Verification, rig and pending decision

Full repository suite after v2:963passed,2skipped,11warnings. The initial sandbox attempt could not bind loopback HTTP fixtures; the permitted rerun passes unchanged. Coverage includes variable counts, curves/holds/pauses/padding, window seams/timestamps, split isolation and pre-touch leakage, incompatible whole-sequence mixture targets, candidate-specific counts/reload, direct payloads/deadlines/late returns, invalid/stale/error stops, persistence/transport and legacy compatibility. Archive/public-safety/diff checks pass.

Collection remains OFF. Isolated staging uses healthy WDA revision `ae50404aac12d9f8c41f6c3fa8776e97975eaef5` and an owned temporary loopback Appium4725. Main rig release189dfde and primary services stay untouched. Each replay/learned arm separately checks ownership, foreground, tunnel/attachments, recorder idle and XR1 geometry, then performs the operator-authorized reset with screenshot/menu/settle guards. XCTest recordings remain at most one minute.

Operator approved the bounded follow-up: at most45minutes implementation plus one600s Modal run, same architecture/seed/data; ordered onset intervals and initialization from distinct complete training examples. Reserve approximately US$0.69 more (total≈US$1.38 ofUS$10). If valid distinct candidates improve, use remaining learned slots; otherwise stop new training and report. Implemented `scene_policy_v2`: positive onset intervals and deterministic farthest-first initialization of eight whole training sequences. All8 initialized real-corpus heads compile; old v1 checkpoint reload keeps original end-gap outputs. Three focused compatibility/initialization tests pass. The single approved second training job completed; its result follows below. No corrected labels, split changes or silent checkpoint patching.

Bulk originals, predictions, sidecars, caches, payloads, observations and videos stay ignored in `data/workshop-scene-demos-20261017/`, mirrored for rig attempts under `trueskate-evidence/SCENE-POLICY-20261017/`; their `INDEX.md` files identify artifacts. Human-confirmed verdicts and compact decision evidence are committed. No Model1 retraining, spin buttons, hardware work or continuous play was added.

## Approved v2 result and next arms

Second run `scene-20261017-raw-02` completes27epochs, validation selects17 (jointNLL1696.579; training258.809). [V2 summary](../evidence/SCENE-POLICY-20261017/training-summary-v2.json) records the same architecture/seed/raw data and explicit ordered-onset/whole-training-example initialization. All48 validation candidates compile, with eight distinct complete outputs per scene; training best-fit usage includes all8heads (largest6/15). This improves structural validity and available complete outputs; validation fit is poorer and normal/blank/shuffled NLL1696.579/1696.555/1696.583 shows weak scene dependence. No new landing claim. Aggregate reservationUS$1.371904, not billing. Proceed with the remaining ten individually reset/armed learned slots without forcing candidates; checkpoint v1 remains unchanged.

First v2 arm11 aborts at251ms receive age without touches. Moved the existing five zero-frame runtime warm-ups from before slow session setup to immediately before fresh acquisition. The actual scene is acquired after warm-up; no input is retained across it. Same sampler,250ms first-submission check, one prediction, guards and lead-time cap remain. Focused synthetic lifecycle tests cover warm-up-before-acquisition and the replay path without warm-up.

V2 learned12/13/14 naturally sample heads1/2/3, execute3/4/5gestures with receive ages202.099/200.697/201.700ms and inference104.021/129.633/135.780ms. All recordings pass calibration (−6.244/−2.814/−5.394ms). Arms12/13 end underside-up by agent inspection. Head2's unchanged raw template005 also fails in replay15; head1's raw003 later lands in replay16 (operator confirmed). No forced heads, extra scene prediction or relaxed freshness.

[Matched reconstruction comparisons](../evidence/SCENE-POLICY-20261017/reconstruction-comparison.json): learned12 vs source003 shifts points up to8.52%, requested catch100ms earlier, actual catch45ms earlier. Operator confirms exact raw003 replay16 landed Varial Kickflip91, whereas learned12 ends underside-up. Model2 drift away from an executable training initialization is therefore a strong suspect for this pair; compiled payloads match predictions. Learned13 drifts9.63%, but exact raw005 also fails. Learned14 drifts only0.11%, yet exact raw022 and learned14 both fail. Failures have multiple causes; do not infer Model1 label error from the shared failures.

Operator rates learned15 (OLLIE43) as a failed Kickflip that became an Ollie; do not count it as successful source-behavior reproduction. [Saved verdict](../evidence/SCENE-POLICY-20261017/learned-15-outcome.json). Raw replay16 Varial Kickflip is operator-confirmed [here](../evidence/SCENE-POLICY-20261017/replay-16-outcome.json). Runtime observed behavior and failed demonstrated-behavior reproduction are retained separately.

## Closeout

[Final summary](../evidence/SCENE-POLICY-20261017/final-summary.json):16replays (13raw,2approximate assisted references,1original kickflip control) and all20learned arms. Raw operator-confirmed landings: HardFlip11, VarialKickflip12/16. Learned:11execute,6stale,3invalid; zero successful demonstrated-behavior reproductions observed. Final9 warm-runtime v2 arms all execute at195.538–202.444ms age,104.021–141.349ms inference; all25 executable recordings pass native timing/calibration. V2 naturally samples heads0/1/2/3/5/7; no forced diversity. V1/v2 checkpoints remain separate. HardFlip source019 was validation-only and never entered training or initialization.

Verified recorder/session idle and released lock; stopped only owned Appium4725. Healthy WDA/primary services stay untouched. Two Modal reservations totalUS$1.371904, not billing. Full suite963passed/2skipped, followed by23passing focused tests for warm-up/acquisition/execution. Archive/public-safety/diff checks pass. Bulk artifacts copied with file-size checks to the canonical laptop `TrueSkate-evidence/SCENE-POLICY-20261017/`, with `INDEX.md` mapping repository paths; requested repo clip copies remain. Rig bulk evidence remains at its canonical same-ID folder.

Recommendation: first preserve proven complete paths while learning scene-to-candidate selection, then measure coordinate adjustments against the outcome tolerance. This targets the working raw003→failed learned12 counterexample. Other raw/near-exact learned pairs both fail, so their setup/label-to-WDA transfer still needs diagnosis; no blanket Model1 conclusion or automatic mid-trick-feedback prescription. Another training tranche or architecture change needs a separate proposal.
