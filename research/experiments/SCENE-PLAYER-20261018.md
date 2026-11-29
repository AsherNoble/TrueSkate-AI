# Repeating Workshop WDA player — 2026-10-18

Question: can the existing pipeline scale to mixed clips and repeated scene-driven play?
Result:restored baseline lands two distinct unforced live tricks:Varial Kickflip and Pop shove-it.
Decision: preserve original and restored baseline separately; labels, splits and safety guards stay.
Next:improve when to pause/stop after failure while preserving working paths; no new run launched.
Link: [workflow](../../docs/SCENE_POLICY.md); session branch `codex/scene-policy`.

## Approved pass

Operator approved a two-day refinement, up to US$10 additional cloud spend, and up to30minutes active rig testing. Expert clips total15minutes including the original30 (~100seconds); varied clips may contain multiple tricks, pushes and pauses. No source IDs or trick names required. Operator chose generated sequences, feedback between sequences and flagged-plus-10% review. Model1 stays fixed. Robotic hand, spin buttons, park navigation and mid-trick feedback remain outside scope.

## Implementation

Incremental import retains prior splits/reviews and caches fixed Model1 inference.
Whole-gesture partitions retain curved paths, overlaps and holds without clipping.
Historical v2datasets/v3checkpoints retain their ACT/WAIT gate and load compatibly;
unified v4below replaces it. All eligibility/exclusion provenance remains explicit.

Session runner retains the model, stream and owned connection. WAIT submits no touch; ACT samples one complete candidate. It observes again between sequences and resets initially, after three sequences or after ten seconds of uninterrupted WAIT. Each reset checks foreground/ownership and a screenshot for blocking menus, uses the documented reset button and settles3seconds. Each error stops that recording; inspect and retry within operator-authorized resources.

The existing0.5/28/57.5second calibration markers remain. Gameplay windows end at27/56.5seconds; legacy admission reserves20seconds plus0.5seconds. Timed plans now estimate serialized request time with500ms overhead per return; actual execution retains20seconds and the absolute calibration deadline. Late selected plans are deferred, never resampled or truncated. Requests additionally receive an absolute window deadline. The250ms input freshness check remains. Each recording is under one minute; the session ledger reserves90seconds for setup/recording/retrieval per invocation against30minutes active rig time. Partial sessions consume their reservation; overruns are charged in full.

Session evidence retains exact model observations, gate/candidate probabilities, submitted payloads, decisions, resets and outcomes. Writes occur after recording. Calibrated sessions can be trimmed into per-sequence clips; each sequence gets an independent outcome sidecar and report row. Session waits/resets are counted separately from learned tricks.

## Verification and current blocker

Synthetic scene/data/loader checks pass, including one-epoch gated training and reload. Full regression suite:986passed/2skipped. Later final scene checks:107passed; deadline/status transport checks:34passed. Synthetic tests include gated training/reload, split/merge HTTP export and independent session outcome reporting. No cloud job, new training upload or phone touch has occurred in this pass. On2026-10-26 the operator supplied38additional60Hz clips (12min21s), bringing the total to about14min. All original30 manifest rows and splits are unchanged. The new clips are renamed in the evidence folder; fixed Model1 labelling completed locally on MPS, with synthetic CPU/MPS signal differences below7e-6. It proposes1290touches in65new groups. Before review,23groups fail compilation:11bounds,5over20seconds,2pixel collapses,1protected control and4unrepresentable. These remain explicit, without clipping paths or truncating sequences. All30prior verdicts/corrections/boundary values are preserved, including the historical one-export exception metadata; the ordinary boundary check remains active for this export. No additional footage is needed before this pass.

Recommendation: use the expanded footage to train this pass; retain exact raw replay comparisons to identify Model2 drift separately from human-to-WDA transfer failures. Do not infer learned landings from candidate validity or old replay successes.

## Review playback

Byte-range browser playback and native paused frames retain source PTS. H.264
review-only copies fix GPU-disabled Chrome's HEVC black playback; all68copies
match original frame counts/PTS. The original RGB frames remain training inputs.
Review exports retain checked/unchecked status and explicit bad verdicts.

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
Exclusions:23causal context,threebadverdicts,12bounds,threepixel collapses,
fiveover20s,oneprotected control,fourunrepresentable.
All315RGB caches load; one training pause and seven farthest-first plans seed heads.

Initial full regression:1037passed/two skipped; later final suite1044passed/two skipped.
Follow-up regression:1062checks pass/two skipped;20loopback tests rerun with permission.
Archive/public-safety checks pass; private INDEX.md files map retained evidence.
Modal pricing was checked against the repository pins before either job.
### Run1 and conditional run2

Run1(`timed-20261026-01`) stopped after36epochs; validation selected26 at joint
NLL555.624(gesture1092.793,pause0.5487). All488validation candidates and2032training
candidates compile. Sampled validation outputs were20gesture plans/41pauses;
all eight heads were sampled. Blanked/shuffled scenes barely change likelihood.
Only3of31gesture validation examples match both gesture/segment counts; their
worst point error is19.8%. Initial-delay absolute error p90 is260ms across31.

Relative to its exact initialization example, head3 preserves structure but
moves its worst point16.5% and changes timing. This justifies the explicitly
approved lower-rate run2: coordinates, durations, inter-gesture timing and initial
delay3e-5; all other parameters3e-4, same315examples/architecture/seed0. Both
1800s reservations totalUS$2.115712(not billing); no further paid job authorized.

### Completed comparison and rig recovery

Run2stopped at22epochs and selected12: joint validation NLL953.829,
366/488valid candidates,4/61sampled plans rejected. Keep run1epoch26 by the
approved validation rule; both jobs are used. The exact selected checkpoint's
rig CPU median/p95 is143.6/161.2ms(model only,20repeats). The compact
[summary](../evidence/SCENE-PLAYER-20261018/timed-summary-20261026.json) retains both results.

WDA signing renewed throughNov2; operator restored trust and both tunnel catalogs.
Tagged source ae50404aac12d9f8c41f6c3fa8776e97975eaef5 is verified at runtime.
Desktop build174s followed a retained180s timeout; private wda-instrumented/
and tagged-xr1-launcher/ retain logs/build. Stable checkout/services unchanged.
The executor preserves20s from first submission/calibration deadlines;60checks pass.

### Bounded live rollout

Original rollout:five calibrated recordings,15plans/76requests,18pauses;
one stale rejection before touch. Input ages78–186ms, lateness4–46ms.
Operator:14failed/one unclear, zero landed. Head4never airborne; head6pushes
without a trick; head7half-kickflips upside down.1773.06/1800rig seconds charged.
All observations, outputs/probabilities, payloads, timing, resets/videos retained.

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

## Working path restoration and live follow-up

Operator authorized20additional rig minutes or discretionary extension, no cloud.
Original candidate19control lands Kickflip(original runner, downstream control).
Saved Model2head1lands Pop shove-it; heads2/3/5half-flip upside down.
Exact raw training003-plan00004lands stationary Varial, whereas best-fit parent
head4does not attempt a trick. This isolates loss of a working training path.

Approved local repair restores only head4from that training example, freezes the
encoder and seven other bodies, and trains head4+mixture with a path anchor.
Validation selects epoch0:594.896 versus parent's555.624;10epochs/16.7seconds.
There is no accepted gradient update. All seven other bodies remain exact across
315observations;2520/2520plans compile, restored WDA payloads match raw target.
Parent remains preferred by validation; restored baseline is reported separately.

Fresh forced-head1diagnostic:operator confirms one Pop shove-it, two failures.
Fresh unforced restored baseline session02:operator confirms stationary Varial
Kickflip(head4); head2half-heelflip fails. These are separate from raw replays.
Six further recordings complete42plans:one aborts on an active261ms stream gap;
three later sessions pass video calibration, two fail markers. Failed admission
and partial prefixes remain visible; HUD text alone never establishes a landing.
Follow-up ledger reaches1184.45/1200seconds, all previous reservations retained.

Bounded600second extension uses operator's explicit discretion. Temperature4
samples unchanged complete candidates more evenly; default1is unchanged and both
raw/effective probabilities are retained. No forced head, path edits, coordinate
noise, new labels or paid training. All freshness/foreground/calibration limits
remain. Six recordings calibrate:34plans/253requests,19pauses; four head1clips
reviewed:two fail; operator confirms both session11shove-its landed upright.
Together with session02Varial,this reaches the two-trick Explore milestone for
restored epoch0baseline. Later Heelflips fail; reliable play is not established.
Rig idle,1727.43/1800follow-upseconds charged. [Repair](../evidence/SCENE-PLAYER-20261018/local-repair-summary-20261026.json).
