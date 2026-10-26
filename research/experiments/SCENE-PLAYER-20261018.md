# Repeating Workshop WDA player — 2026-10-18

Question: can the existing pipeline scale to mixed clips and repeated scene-driven play?
Result:315causal plans; run1selected;15live plans execute, no confirmed landed trick.
Decision: train the approved unified policy; retain raw approval, bad verdicts and technical exclusions.
Next: use proven candidate19kickflip control before changing Model2; recoverable failures can be retried within budget.
Link: [workflow](../../docs/SCENE_POLICY.md); session branch `codex/scene-policy`.

## Approved pass

Operator approved a two-day refinement, up to US$10 additional cloud spend, and up to30minutes active rig testing. Expert clips total15minutes including the original30 (~100seconds); varied clips may contain multiple tricks, pushes and pauses. No source IDs or trick names required. Operator chose generated sequences, feedback between sequences and flagged-plus-10% review. Model1 stays fixed. Robotic hand, spin buttons, park navigation and mid-trick feedback remain outside scope.

## Implementation

Incremental import copies/renames clips and preserves persisted prior train/validation assignments. Label CLI can reuse old labels, load Model1 once and resume per-source inference caches tied to source stat/checkpoint bytes. Raw signals/gestures remain intact. Native timestamp scans now have a128-source in-process cache keyed by resolved path, size, mtime and inode; changed files invalidate it, in-probe mutations reject, and callers receive independent arrays. Intake also stops eagerly re-probing known durations; nonzero PTS origins do not inflate fallback durations. All117scene tests pass after these fixes.

V2 review sidecars partition complete chronological gestures without dropping, duplicating or cutting touches. Split/merge edits invalidate changed memberships and retain prior reviews. All flagged clips and a deterministic10% sample of clean clips require human review of every sequence; other clean rows may remain explicitly unchecked. Reviewed gameplay intervals admit WAIT examples; no source outcome field exists.

`scene_dataset_v2` contains ACT and WAIT examples with separate review provenance. All source actions, including rejected/uncertain ones, block WAIT sampling. Observations remain causal six RGB207×448 frames. WAIT is sampled every200ms inside reviewed gameplay and away from clip endings/actions; no WAIT sequence loss. Epoch sampling pairs every ACT with one seeded WAIT example.

`scene_policy_v3` adds one scene-level ACT logit to the existing eight-head whole-sequence policy. V1/v2 loaders and ungated outputs remain compatible. Training uses seed0, batch8, AdamW3e-4, at most100epochs/patience10, validation ACT joint likelihood for selection, gate confusion/BCE separately. The approved conditional second run lowers coordinate/timing learning rate to3e-5; other parameters stay3e-4. Wrapper enforces at most two reservations and US$10 total in the new tranche ledger.

Session runner retains the model, stream and owned connection. WAIT submits no touch; ACT samples one complete candidate. It observes again between sequences and resets initially, after three sequences or after ten seconds of uninterrupted WAIT. Each reset checks foreground/ownership and a screenshot for blocking menus, uses the documented reset button and settles3seconds. Every error stops without retry.

The existing0.5/28/57.5second calibration markers remain. Gameplay windows end at27/56.5seconds; admission reserves the full20second execution budget plus0.5seconds for the guard. Late selected sequences are recorded as deferred, never resampled to fit. This conservative first version may leave idle time before calibration. Requests additionally receive an absolute window deadline. The250ms input freshness check remains. Each recording is under one minute; the session ledger reserves90seconds for setup/recording/retrieval per invocation against30minutes active rig time. Partial sessions consume their reservation; overruns are charged in full.

Session evidence retains exact model observations, gate/candidate probabilities, submitted payloads, decisions, resets and outcomes. Writes occur after recording. Calibrated sessions can be trimmed into per-sequence clips; each sequence gets an independent outcome sidecar and report row. Session waits/resets are counted separately from learned tricks.

## Verification and current blocker

Synthetic scene/data/loader checks pass, including one-epoch gated training and reload. Full regression suite:986passed/2skipped. Later final scene checks:107passed; deadline/status transport checks:34passed. Synthetic tests include gated training/reload, split/merge HTTP export and independent session outcome reporting. No cloud job, new training upload or phone touch has occurred in this pass. On2026-10-26 the operator supplied38additional60Hz clips (12min21s), bringing the total to about14min. All original30 manifest rows and splits are unchanged. The new clips are renamed in the evidence folder; fixed Model1 labelling completed locally on MPS, with synthetic CPU/MPS signal differences below7e-6. It proposes1290touches in65new groups. Before review,23groups fail compilation:11bounds,5over20seconds,2pixel collapses,1protected control and4unrepresentable. These remain explicit, without clipping paths or truncating sequences. All30prior verdicts/corrections/boundary values are preserved, including the historical one-export exception metadata; the ordinary boundary check remains active for this export. No additional footage is needed before this pass.

Recommendation: use the expanded footage to train this pass; retain exact raw replay comparisons to identify Model2 drift separately from human-to-WDA transfer failures. Do not infer learned landings from candidate validity or old replay successes.

## Review playback performance (2026-10-26)

Playback now uses the browser video decoder with bounded HTTP byte-range serving; overlays follow presented video timestamps rather than elapsed wall time. Native paused stepping seeks near the requested original PTS and selects that exact timestamp, with canonical decoding as fallback. The JPEG LRU holds at most8frames/8MiB, and never pre-encodes120frames. Review draft identity, labels, split/merge and export checks stay intact.

All128scene tests pass. An isolated fresh Chrome profile played72seconds of the85-second source without a presented-frame gap above250ms, then two5second replays; starts1.57/0.32/0.16seconds. The cold run dropped11of4329decoded frames (~0.25%); the two replays added none. A late paused frame loaded in0.70seconds. At source frame3600, fast seeking took0.35seconds versus6.67seconds for canonical decoding, with identical pixels. This is a local browser performance check, not a learned-policy result.

Recommendation: finish human label/boundary/gameplay review through this player, then train the approved pass. User playback confirmation remains pending.

## Chrome HEVC compatibility (2026-10-26)

The operator still saw black playback with a frozen native-frame counter. In isolated Chrome with GPU acceleration disabled, an original HEVC clip reproduces this: media time advances, but decoded frames and video dimensions remain zero and no presented-frame callbacks arrive. The GPU-enabled performance test did not cover this decoder configuration.

A full-size H.264 copy renders and advances normally in the same failing configuration. Review now builds a versioned resumable playback cache, verifying every source/preview frame count and native PTS (within one1/60000second tick); source files, raw labels and the browser draft key stay unchanged. Zero-dimension playback fails visibly while retaining the native paused image. All136scene tests pass. All68copies are complete: every frame count matches and the largest PTS error is0seconds. GPU-disabled Chrome plays72seconds and two5second replays without presented-frame gaps over250ms; starts0.20/0.18/0.16seconds, four dropped frames total. Space advances from original frame3, pauses later and the button resumes. A late original paused frame loads in0.35seconds. The same-origin viewer is active with the original draft key; operator confirmation remains pending.

## Operator raw-label admission update (2026-10-26)

After broadly viewing62of95sequences, the operator asked to stop manual review and explicitly include the remaining raw labels. This overrides this corpus's earlier mandatory human-review admission rule; it is broad screening, not fine position/timing ground truth. Export retains every entered verdict, unchecked boundary value and reviewer provenance. Unfinished raw rows can enter training as unchecked under a reasoned approval scoped to these recordings; explicit bad verdicts and ordinary geometry, timing, causality and contamination checks remain. Approval travels into dataset/checkpoint metadata and is not inherited by newly added sources. Default review admission remains unchanged without explicit approval. All140scene tests pass, including partial HTTP export and training admission.


## Unified timed plans (approved 2026-10-26)

The operator replaced separate ACT/WAIT classification with one complete plan:
initial delay plus a full sequence, or500ms without a gesture. The500ms horizon
limits first touch, not trick duration. V4 keeps the encoder/Transformer/eight
heads; count includes zero. One candidate explains delay, structure, coordinates,
holds and timing jointly. Pause targets mask delay/trajectory regression. V1–v3
checkpoint loaders remain. Runtime consumes inference from the predicted pause,
checks250ms input age at acceptance and250ms unplanned first-touch lateness,
retains the original input timestamp and monitors live receive freshness.

Original-frame artifact inspection scanned50,464frames and visually checked189
samples across68sources; no menu/cut intervals were flagged. Challenge banners
remain gameplay. This is agent menu/artifact inspection, not fine gesture review
or a judgement about an appropriate pause. The latest exported operator review
still owns gesture eligibility, including unchecked raw approval and three bad
verdicts. Rejected label sources supply no pause labels; every invalid proposed
sequence blocks its activity span. Complete sequences never shrink to pass.

Dataset v3 has254training examples(109gesture/145pause) across33recordings and
61validation examples(31gesture/30pause) across10recordings. All95demonstrations
remain in coverage;44supply gesture targets. Capacity is25gestures/foursegments.
The51exclusions are23without clean causal context,threebadverdicts,12bounds,
threepixel collapses,fiveover20s,oneprotected control andfourunrepresentable.
All315original RGB caches load. One training pause and seven deterministic
farthest-first complete training plans initialize the candidates.

Initial full regression:1037passed/two skipped; later final suite1044passed/two skipped.
Archive/public-safety checks pass. Private timed-20261026/INDEX.md maps retained evidence.
Modal pricing was checked against the repository pins before either job.
### Run1 and conditional run2

Run1(`timed-20261026-01`) stopped after36epochs; validation selected26 at joint
NLL555.624(gesture1092.793,pause0.5487). All488validation candidates and2032training
candidates compile. Sampled validation outputs were20gesture plans/41pauses;
all eight heads were sampled. Blanked/shuffled scenes barely change likelihood.
Only3of31gesture validation examples match both gesture/segment counts; their
worst point error is19.8%. Initial-delay absolute error p90 is260ms across31.
These are offline proxy errors, not outcome judgements.

Relative to its exact initialization example, head3 preserves structure but
moves its worst point16.5% and changes timing. This justifies the explicitly
approved lower-rate run2: coordinates, durations, inter-gesture timing and initial
delay3e-5; all other parameters3e-4, same315examples/architecture/seed0. Both
1800s reservations totalUS$2.115712(not billing); no third job/retry authorized.

A provisional epoch16 compatibility benchmark is retained separately; it is not selected.
### Completed comparison and rig recovery

Run2stopped at22epochs and selected12: joint validation NLL953.829,
366/488valid candidates,4/61sampled plans rejected. Keep run1epoch26 by the
approved validation rule; both jobs are used. The exact selected checkpoint's
rig CPU median/p95 is143.6/161.2ms(model only,20repeats). The compact
[summary](../evidence/SCENE-PLAYER-20261018/timed-summary-20261026.json) retains both results.

Expired WDA signing required desktop Xcode authentication and renewal throughNov2.
XR1needed its obsolete WDA helper removed to free one development-app slot,
operator trust verification, and a root tunnel refresh registering both devices.
The shared launcher retains XR2; a separate existing launcher handles XR1.

A fake-clock edge case found inference shortening the20s budget. Nominal initial
delay+sequence still fits20s; actual request budget now retains the legacy20s
from first submission, capped by calibration.60execution checks pass, including
exact-cap completion and overrun rejection. No freshness/safety guard changed.


The default build lacked the required timing revision. Tagged desktop signing
succeeded after the initial180s compile cap expired; the final cached build took174s
within a900s offline cap. SourceAE is clean and the running endpoint reports its
exact revision. A process-local wrapper retains the tag/DerivedData through the
XR1launcher. Stable source/service definitions and healthy XR2 remain unchanged.
Private wda-instrumented/ and tagged-xr1-launcher/ retain logs and verification.
### Bounded live rollout

Five recordings execute15complete Model2plans(76individual requests) and18pauses;
one separate pause-only session stops on363ms stale input before learned touch.
Candidates4/6/7execute8/4/3times. Gesture-plan input ages78–186ms, first-touch
unplanned lateness4–46ms;10plans deliberately wait after inference. All original
observations, complete outputs/probabilities, payloads/timing and videos remain.
All five recordings pass calibration; middle errors−3.4to+6.7ms. Video processing
overlapped the stale failure; later processing moved to laptop.
All15operator QuickTime judgements:14failed/one unclear,zero landed. Candidate4does not
get airborne; candidate6pushes but its pop/flick fails; candidate7three times makes a
half-kickflip and lands upside down. A controller reset after three plans is
reported separately, never as policy success. All outcome records are retained.
Ledger charges1773.06s of1800s across18maintenance/session reservations; no new
session fits. Temporary Appium stopped; tagged XR1/shared XR2 WDAs preserved.
Approved target comparison:two recordings/four additional rig minutes,no cloud.
Both plans12gestures; worst point difference0.75%,onsets70ms,pauses321/136ms.
First target trial rejects before touch:global gap latch,51ms input age; retained.
Operator explicitly revoked blanket no-retry stops. Scoped gaps from actual input
(including inference), retaining failure/gap evidence;82focused checks pass.
Retry runs both arms in one recording with independent guarded resets/three-second
settles.24requests execute; inputs52/55ms,lateness35/39ms,calibration−0.8ms.
186.4s/240s charged; WDAs healthy, Appium stopped. Operator:both half-kickflip,
upside down, then failed pops/flicks. Target transfer fails without learned drift.
Both arms are diagnostic replays, not new generation successes. Operator adds
20rig minutes for continued diagnosis; exact candidate19control/original schedule next. [Comparison](../evidence/SCENE-PLAYER-20261018/comparison-summary-20261026.json).
