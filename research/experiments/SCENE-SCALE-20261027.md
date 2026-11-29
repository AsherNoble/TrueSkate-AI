# More expert data for timed Model 2 — 2026-10-27

Question: does more distinct expert play improve the existing timed policy?
Result: preparation only; all68imported clips (~14min) are already used. New source pending.
Decision: compare Model1labeler versus Model2policy scale-up before allocating the US$22.
Next:choose the next experiment from the comparison below; preserve both existing checkpoints.
Link: [system map](../SYSTEM_MAP.md); follows SCENE-PLAYER-20261018.

## Proposed pass

The operator requests more data with the latest Model2design and reports US$22
Modal credits. This unblocks Model2scene selection and learned timing in the
expert video → Model1labels → Model2plans → WDA → landed-trick chain.
It is Explore work. No paid job or rig session has started for this pass.

- Same v4design:width64, one Transformer layer, eight complete candidates;
  six RGB207×448frames over167ms;500ms action-start horizon; joint plan loss.
- Same training defaults:seed0,batch8,AdamW3e-4,100epochs maximum, validation
  selection and ten-epoch patience. No architecture sweep or Model1retraining.
- Preserve both existing checkpoints. The restored baseline has actual live
  Varial/Pop shove-it landings but worse validation; its selected epoch was0.
  Check compatibility before choosing the new run's initialization; do not
  silently change output capacity or discard long complete targets to fit it.
- Add distinct human Workshop demonstrations, targeting another60–120minutes
  if none are ready. Retain natural pauses, successful landings, failures and
  the operator's actual recovery. Visible touch trail, original60Hz footage.
  Use short complete attempts or clearly separated episodes; retain real lead-in
  and landing context. Do not duplicate footage to inflate corpus size.
- Existing Model1labels new footage. Keep all technical exclusions, original
  RGB frames, causal inputs, rejected-action pause blockers and recording splits.
  Old verdicts/splits stay fixed; new recordings receive split groups before
  inference. Exclude generated-policy sessions and executor controls from expert data.
- Report usable gesture/pause counts in both splits, all excluded demonstrations,
  and review provenance. Old batch-scoped unchecked-label approval must not be
  silently copied to new sources. Confirm admission policy with the new batch.

## Time and credit box

Current published rates were checked2026-10-27:one L4 US$0.000222/s, CPU
US$0.0000131/core/s, RAM US$0.00000222/GiB/s. L4+4cores+16GiB is
US$1.115712/hour. Reference:https://modal.com/pricing .

Prior254train/61validation run completed36epochs in610seconds, including a
slow first epoch; subsequent epochs averaged roughly13.5seconds. A simple
linear estimate for60–120additional minutes is about2–4training hours for
100epochs (~US$2.25–4.50compute), before labelling, diagnostics and overhead. This is
an estimate, not a claim about an unbuilt dataset; measure a short run first.

- Target≤US$2 for necessary cloud preflight/labelling/throughput measurement.
- Allow≤US$16 for training and justified continuation/comparison on the same design.
- Keep US$4 for build, startup, storage/transfer and recovery overhead.
- US$22 aggregate ceiling for this new pass, separate from old ledgers. Charge
  actual reserved resources, retain failed-job costs and use explicit run IDs.
  Credits are a ceiling; stop when validation stalls instead of spending them
  solely to exhaust the balance. Do useful labelling/preparation locally first.
- Preparation time box:initial offline inventory/proposal≤1hour; expanded batch
  labelling/cache preparation≤2hours before reporting actual progress/ETA.
  Paid scheduling gets a measured wall-time cap that fits the remaining budget.
  The old two1800second-run cap belonged to the completed prior pass.

## Decision rule

If the expanded dataset has usable gesture and pause examples in both splits,
run the measured training schedule and select by validation joint likelihood.
Compare on the same expanded validation split, never the research test split;
do not compare its absolute loss directly with the old smaller validation set.
Report candidate usage/validity, path drift, delay errors and blank/shuffled scenes.
If new labels/data fail eligibility, fix or exclude them openly before spending.
If training regresses or erases working paths, retain the baseline and inspect
that failure before further spend. Recoverable infrastructure failures can be
fixed and retried within remaining credits; no blanket no-retry rule.

A later bounded live comparison needs a concrete rig time box; the rig remains
idle during data preparation. Compare whole plans, keep calibration/freshness
and all executor guards. A new model is useful when its actual phone behavior
improves, beyond merely scoring better offline.

## Allocation comparison requested by the operator

Direct Model2scale-up is provisional; the operator asks to compare it with
improving the trick Model1labeler. No training or new collection is launched.

| Option | Benefit | Main risk | Data work |
|---|---|---|---|
| More trick Model1data | Better paths could improve labels for existing and future expert footage | Short endpoint bias partly reflects label/picture disagreement; more examples alone may retain it. Does not fix Model2path drift | Controlled WDA examples with known gestures; technical admission and representative fast paths |
| More Model2expert data | More scene/action examples could teach selection, waits and recovery at plan boundaries | More labels from current Model1carry its errors; known path averaging/loss may persist | More distinct expert Workshop play, then labelling and eligibility checks |

Evidence:Model1trained on182clips/402strokes; its old controlled test reached37%
at2%worst-path tolerance. That is not a measurement of accuracy on expert video.
The kickflip position-control study supports2%as a useful rough outcome scale.
Model2has254training examples from about14minutes of video; only44distinct gesture
demonstrations are usable across both splits. Blanked/shuffled scenes barely alter
its likelihood. An exact raw training Varial lands; the trained path fails; restoring
that path makes it land again. Both links have demonstrated weaknesses.

Recommendation for discussion:inspect the known Model1endpoint/label mismatch,
then a small targeted Model1data pilot (proposed cloud≤US$4–6). If it improves
validation and label-to-WDA transfer, re-label the existing expert recordings and
train the unchanged Model2design (proposed cloud≤US$2–4). Compare phone outcomes
and working-path preservation, not absolute likelihoods across changed targets.
If Model1does not improve, retain it and direct remaining credits toward expert
coverage/Model2reproduction. Keep≥US$12unallocated initially. Collection and live
comparisons need a concrete bounded rig proposal before execution.

Neither data scale-up adds mid-plan feedback:the current runner completes its
accepted plan even if an early gesture fails. Model2can learn different choices
at its next observation, but cannot abort that plan through training alone.

The operator connects the endpoint issue to the existing fast/short WDA research.
[Recovered research/development map](SHORT-GESTURES-20261027.md) includes the native
physical touch logger and simulator/learning investigations retained off main.
The proposed first step should extend that work to short direct gestures, rather
than repeat a generic mismatch investigation or assume the long-helper result
already proves transfer at pop/flick speeds. No new experiment is authorized here.
