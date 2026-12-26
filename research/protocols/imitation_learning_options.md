# Imitation-learning alternatives and data-collection research agenda

Researched 2026-10-13 against repository
`5ff12564d6fc50d92686d553867bef85924197af`.

This is a literature/source review and proposed agenda, not experiment results
or authorization to collect a new tranche. Three parallel research agents covered
direct capture, observation-based imitation, and collection/policy design. They
exchanged findings and challenged one another's assumptions; the parent reviewed
hierarchical learning, project constraints and the final recommendations.
No devices, collectors, training jobs or game binaries were changed.

## Scope and operator constraints

The objective remains imitation learning / behavioral cloning. There are two
different possible outcomes: reproduce the expert's original touch stream, or
learn competent behavior that achieves expert-like gameplay. The second does
not logically require solving the first exactly. Alternative methods must still
produce controls that the real execution backend can deliver.

The operator is open to Android for trustworthy touch labels. The operator
explicitly **cannot perform their tricks with a gamepad**. Consequently gamepad
BC is excluded as an expert-demonstration route. Controller input remains an
optional diagnostic tool, not an inferred replacement for finger expertise.

The existing [direct-touch feasibility review](direct_touch_telemetry.md)
contains access and synchronization details. Its recommendation is unchanged:
passive Android touch recording first, app-boundary or developer-supplied logging
if app-delivered input is required. Neither has been validated in True Skate.

## Operator follow-up, 2026-10-14

The [selected-options elaboration](imitation_learning_selected.md) uses the
conversation's numbering. In that numbering, 2=R04, 3=R02, 4=R03, 10=R11 and
11=R10; other numbers match. The operator selected 1, 2, 5 and 8–13.

R02 is a variant within the existing Model 1/VPT-style inverse-labelling family,
not a separate architectural alternative. Retain the orange trace as useful
additional evidence. Deprioritize R03's coarse hierarchy for faithful expert
reproduction, following the operator's conjecture; this is not an experiment
establishing that all hierarchical models fail.

## Recommendation

Investigate a small, measured **expert touch plus video** dataset as a common
foundation. It can serve direct BC immediately, independently diagnose Model 1,
and ground alternative uses of older videos. A recording feasibility pilot is
not enough data to establish a successful policy.

Use a simple causal BC policy as the first learning baseline. Evaluate short
contact-aware action chunks next if a suitable executor is available. Reuse
archived footage through perception pretraining or refinements within the
existing inverse-model family, with identical measured-data budgets in comparisons.

Retain Model 1 development while feasibility is unresolved. Paper results below
are evidence for methodological ideas; **none establishes True Skate success**.

## Project evidence that constrains every option

- The 91.04% result is controlled linear clip recovery, not accuracy on continuous
  expert curves, overlaps or spin ([STATUS](../STATUS.md)). Generated 0.30–1.20 s
  linear gestures do not cover the full expert domain.
- Short gestures can move the board without a stable visible trace
  ([LINEAR-LENGTH](../experiments/LINEAR-LENGTH-20261003.md)). A visual target may
  be unobservable; additional architecture cannot restore missing information.
- Sequential XCTest requests add gaps, while bundled gestures can become joined
  ([CURVE-AUDIT](../experiments/CURVE-AUDIT-20261003.md)). HID command receipts do
  not independently measure app-received input ([HID-USB](../experiments/HID-USB-20261006.md)).
- The current BC [gesture token](../../src/trueskate_ai/model2/tokens.py) fits a
  contact to three waypoints/easing and omits spin. Direct labels must not be
  silently compressed into that representation as if the conversion were exact.
- The [expert decoder](../../scripts/data/extract_expert_frames.py) and
  [Model 2 dataset](../../src/trueskate_ai/model2/dataset.py) use nominal cadence.
  Variable-rate recordings need source timestamps carried through the pipeline.
- The current Model 1 [extractor defaults](../../scripts/collection/align_xctest_traces.py)
  select 32 frames across 0.5 s before plus 1.8 s after onset. A full default window
  has roughly 70–75 ms selected spacing, with native-PTS irregularity. These are
  configurable defaults, not a universal cadence. Raising raw recording FPS does
  not itself increase the 32-frame model's temporal resolution.
- Hold/heatmap/temporal variants already have negative results and calibration
  history. Merely sharpening a heatmap, ungating it or adding recurrence is not
  a new hypothesis. New work needs different information, labels or an explicit
  diagnosis, not an unexplained rerun ([STATUS](../STATUS.md), [ARCHIVE](../ARCHIVE.md)).

## Research option list

Priority is a project judgment, not a measured ranking. “First” means the next
research question to resolve; live work still needs a separately bounded workload.

| ID | Option | Relationship to Model 1 | Priority |
|---|---|---|---|
| R01 | Measured expert-input BC; then contact-aware chunks | Bypasses visual touch labelling for new demos | First |
| R02 | BCO/VPT temporal inverse dynamics | Variant within the existing Model 1 family | Model 1 refinement |
| R03 | Hierarchical/subgoal imitation | Reduces detailed touch supervision needed for long videos | Deprioritized for expert fidelity |
| R04 | Video representation pretraining plus measured-action BC | Reuses old videos without estimating their touches | Strong low-risk comparison |
| R05 | LAPO/LAPA latent-action pretraining | Defers exact action labels until grounding | Exploratory |
| R06 | DART/HG-DAgger recovery demonstrations | Improves policy-state coverage; bypasses labeller only with direct logging | After a useful BC baseline |
| R07 | Transition-distribution imitation, e.g. GAIfO | Avoids expert action reconstruction | Conditional reserve; interaction-heavy |
| R08 | Small paired expert gold dataset | Repairs/evaluates Model 1 and also enables R01 | First shared dataset question |
| R09 | Expert-matched, independently verified generated gestures | Improves inverse-model training coverage | After execution validation |
| R10 | Active/diverse selection plus human correction | Spends review/collection effort on informative errors | Early offline diagnostic |
| R11 | Native-rate/event-lifecycle supervision | Changes the reconstruction task and temporal evidence | Early diagnostic, then versioned experiment |
| R12 | Synthetic trace rendering and nuisance augmentation | Pretrains visual trace extraction | Secondary comparison |
| R13 | Replay-matching candidate relabelling | Finds behaviorally useful substitute gestures | After repeatability/grading gate |
| R14 | Gamepad-controlled confound experiments | Diagnoses visual false evidence; no expert finger labels | Optional bounded diagnostic |

### R01 — Direct measured-input BC, then a sequence policy

Train a visual policy directly from preceding gameplay observations and logged
expert touches. Ordinary BC already supports this supervision; robomimic's
systematic study motivates testing data quality and temporal context before
assuming a sophisticated architecture is necessary.
[Mandlekar et al., 2021](https://arxiv.org/abs/2108.03298).

Preserve full timed contact paths, down/held/up states and concurrent fingers.
Compare a simple recurrent BC baseline with deterministic short chunks. If
sequence coherence matters, ACT provides a precedent for predicting chunks from
teleoperated demonstrations and combining predictions over time.
[ACT / Zhao et al., 2023](https://arxiv.org/abs/2304.13705).
If several valid control sequences share similar observations, a multimodal
policy may avoid averaging them into an invalid motion. Compare a mixture model
or BeT before a more expensive diffusion controller.
[BeT, 2022](https://arxiv.org/abs/2206.11251),
[Diffusion Policy, 2023](https://arxiv.org/abs/2303.04137).

These policies do not repair absent labels. Chunking also does not guarantee
feedback within a fast flick; inference, video availability and execution latency
must be measured together. Combine coordinate predictions only when contact
identity and lifecycle are compatible. Averaging a lift with a press is not a
valid event. A categorical contact model plus continuous trajectories would be
a new project adaptation, not an off-the-shelf result from ACT or Diffusion Policy.

**First test:** verify capture and independently replay a frozen short contact
sequence before any policy comparison. Subsequently compare policies on the same
measured data and execution budget, including unwanted lifts, contact identity,
overlap, path fidelity and closed-loop outcomes. Old videos remain usable under
R02–R05; direct capture does not recover their missing original touches.

### R02 — Inverse dynamics and video pseudo-labelling: BCO / VPT

BCO learns an inverse model from the learner's own labelled interactions, estimates
missing expert actions, then trains BC. VPT demonstrates rich-video pseudo-labelling
with a temporal inverse model that uses past and future frames offline while the
deployed policy remains causal. Its best labeller used 1,962 labelled hours against
about 70,000 unlabelled hours; a “small” labelled set was relative.
[BCO / Torabi et al., 2018](https://arxiv.org/abs/1805.01954),
[VPT / Baker et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/9c7008aff45b5d8f0973b23e1a22ada0-Paper-Conference.pdf).

Our adaptation would infer timed gestures from board/environment motion and
temporal context, optionally using the orange trace too. Compare trail-masked,
trail-only and combined inputs on a representative paired dataset. This tests
whether the dynamics supply information missing from the rendered trail.

**First test:** an offline development ablation on retained labelled footage,
followed by a whole-session measured-expert check before expanding pseudo-labels.
Different touches may produce similar visible effects, so this may produce useful
effect-equivalent commands without recovering the original expert's finger path.
Random linear commands alone are unlikely to cover all expert behavior. This
approach relocates the inverse problem rather than eliminating it.

### R03 — Hierarchical and goal-conditioned imitation

Learn what skill or subgoal to pursue from expert video; learn the corresponding
low-level controller from a smaller set of action-labelled demonstrations. An
initial explicit vocabulary could include pushing, approaching, popping, flicking,
catching and recovering, with visually grounded preconditions. Goal-conditioned
BC and hierarchical IL provide precedents for separating task choice from control.
[Conditional IL / Codevilla et al., 2018](https://arxiv.org/abs/1710.02410),
[Hierarchical IL / Le et al., 2018](https://proceedings.mlr.press/v80/le18a.html).

MimicPlay uses different data sources for high-level plans and low-level motor
control. Its original planner is supervised by 3D hand trajectories tracked using
two calibrated cameras, so arbitrary game screen recordings are not turnkey input.
A True Skate version would need a different intermediate target, such as board
trajectories, obstacle-relative goals or annotated trick phases.
[MimicPlay, 2023](https://arxiv.org/html/2302.12422).

Play-LMP offers another precedent for learning goals/latent plans from unsegmented
play, but its play records include actions. “Unlabelled” refers to tasks, not an
absence of control data.
[Learning Latent Plans from Play, 2019](https://arxiv.org/abs/1903.01973).

**First test:** annotate coarse phases/subgoals on a small existing development
set, and assess whether they predict transitions across sessions. Pair a very small
skill repertoire with separately verified, state-conditioned motor demonstrations.
The retained [recipes](../../trick_libraries/README.md) are candidates, not
certified primitives. Fixed recipes can fail after changes in speed, heading or
position, and a hierarchy cannot compensate for an inexpressive low-level library.
CompILE-style unsupervised segmentation is a later comparison; it also requires
grounded motor data for executable skills.
[CompILE, 2019](https://proceedings.mlr.press/v97/kipf19a.html).

### R04 — Use archived videos for perception, not touch labels

Pretrain a visual encoder from video and train the control head only on measured
actions. R3M demonstrates human-video visual pretraining followed by downstream
policy learning; its original objectives include temporal, language and sparsity
terms. In-domain temporal/video pretraining would be an adaptation, not a claim
that our recordings contain language annotations or that robot-video weights
transfer well to game graphics.
[R3M, CoRL 2022 / proceedings 2023](https://proceedings.mlr.press/v205/nair23a.html).

**First test:** hold labelled demonstrations, policy head, inference budget and
session split fixed; compare scratch, generic-pretrained and in-domain-pretrained
perception. Track small/fast board cues as well as success. The central risk is
learning visually useful scene features while discarding the information needed
for precise timing. No pseudo motor labels are needed for the historical videos.

### R05 — Latent actions: LAPO / LAPA

Learn compressed transition codes from videos, then map them into executable
touches using a measured-action dataset. LAPO includes a fully offline decoding
route, but notes that delayed actions can become represented when their effects
appear; stochasticity can degrade the representation. Its stronger online decoder
results should not be represented as pure offline BC.
[Learning to Act without Actions / LAPO, ICLR 2024](https://arxiv.org/abs/2312.10812).

LAPA uses video pretraining, then replaces the latent-output head with a
real-action head and fine-tunes the policy on labelled actions. This differs from
LAPO's separate decoder attached to a frozen latent policy. Its reported
limitations include fine-grained motion and real-time latency. The
published large-model compute setup is not a proposed workload for this project.
[Latent Action Pretraining from Videos / LAPA, ICLR 2025](https://arxiv.org/html/2410.11758v2).

**First test:** a small transition-code probe in one development domain. Check
whether codes correspond to known control differences across sessions, not mainly
camera/park changes. Then compare a small supervised decoder with R04 under the
same labelled budget. The target is useful grounded control; latent IDs are not
physical finger identities and their effect timing is not original input timing.

### R06 — Recovery demonstrations: DART / HG-DAgger

Expert nominal play need not visit the states a learner reaches after mistakes.
DART injects controlled noise during demonstration to elicit recovery data.
HG-DAgger collects expert takeover intervals while DAgger addresses the learner's
state-distribution mismatch. These remain imitation-based data improvements,
but need correctly timed expert controls.
[DART, 2017](https://proceedings.mlr.press/v78/laskey17a.html),
[DAgger, 2011](https://proceedings.mlr.press/v15/ross11a.html),
[HG-DAgger, 2019](https://arxiv.org/abs/1810.02890).

**First test:** after a useful BC baseline, use a bounded one-skill recovery task
with explicit takeover markers and direct logging. Start between tricks or at
landings; do not assume a human can rescue a 50 ms flick in progress. Alternatively
collect expert responses to fixed modest variations in heading/speed. This is
DART-inspired unless the disturbance is fitted to measured learner error.
Do not backdate a delayed correction to an earlier trigger frame, or label the
perturbing controller's input as expert behavior.

### R07 — Imitation from transition distributions: conditional reserve

GAIfO learns from expert state transitions without expert action labels, using
learner interaction to match transition occupancy. The original policy optimizer
uses TRPO, so this is imitation learning but not ordinary offline BC.
[GAIfO / Torabi et al., 2018–2019](https://arxiv.org/abs/1807.06158).

This could pursue expert-like board behavior without recovering original touches.
It needs useful state features, repeated interaction and stable grading; current
reset/execution variation and throughput make it a poor first fit. There is no
recommendation to restore retired PPO/CMA-ES pipelines.

**First test:** assess an offline transition similarity/discriminator on preserved
good/bad/repeated clips. Distinguish whole motion from a trick-name label. Passing
that test would not establish a usable training reward or justify an online run.

### R08 — Paired expert gold data for Model 1 and direct BC

Use the same future measured recordings to label both actual contact activity
and visible trace state. Include fast curves, pauses, short lifts, overlapping
fingers and spin; preserve original sample times and identities. The key changed
hypothesis is that persistent rendering and active input are different targets.
This is not another ungating run.

**First test:** recording integrity on one isolated expert segment, followed by
a separately scoped dataset with whole held-out sessions. Compare Model 1's
known-command performance with its measured-expert performance. Count ambiguous
or missing measurements as unknown/rejected, not negative examples.
This dataset also permits direct BC, inverse-model grounding and a meaningful
test of whether an inverse model is worth keeping for new demos.

### R09 — Expert-distribution generated data, with verified delivery

Sample from measured expert timing, shapes, speed profiles, contact gaps and
overlap, while keeping a broad exploration component. Cover gameplay states as
well as positions and parks. A generated curve does not become a truthful label
merely because its command compiled or its MCU reported successful execution.

**First test:** a frozen small balanced diagnostic set around observed expert
duration/path families. Verify the relevant executor and app-visible lifecycle
before scaling. Preserve UI exclusion regions and existing admission guards.
Arbitrary generated controls can train an inverse model; they are not expert
policy demonstrations. Operator-accepted successful recipes have separate BC
admission requirements and limited state support.

### R10 — Active/diverse selection and human correction

Combine model disagreement with diversity across sessions, locations, speeds,
shapes and parks. Keep a random audit component to detect confident shared errors.
Deep ensembles and core-set selection motivate the selection strategy, but do
not validate its efficiency for this dataset.
[Deep ensembles, 2017](https://arxiv.org/abs/1612.01474),
[Core-set active learning, 2018](https://arxiv.org/abs/1708.00489).

**First test:** compare equal-sized uncertainty-selected and session-stratified
random review batches. Measure review time, correctable errors and unknowns;
bad calibration and unobservable contact are not necessarily learnable hard cases.
Human annotations can establish visible geometry, not hidden sensor centroids or
unseen lifts. Preserve uncertainty and immutable original annotations.

### R11 — Event lifecycle and temporal sampling as a new reconstruction task

Retain exact source PTS and evaluate native-rate or shorter windows before fixing
the model tensor to 32 evenly distributed images. Explicitly supervise contact
birth, motion, hold, lift and cancellation separately from trace fade. Keep raw
paths so later fitting does not erase corners, pauses or multiple velocity phases.

**First test:** offline sampling/representation diagnostics on retained development
recordings and synthetic event fixtures. Count how many samples span each short
gesture and measure the existing gesture fit's loss against measured paths once
available. Then propose a versioned native-rate/lifecycle comparison. Keep existing
checkpoints and schemas runnable; no silent migration or holdout-as-refactor-test.

### R12 — Synthetic trace renderer and nuisance augmentation

Render known timed paths over independent gameplay backgrounds, varying fade,
width, compression, missing frames and measured render delay. Domain randomization
is a precedent for synthetic visual training, not evidence that an invented True
Skate trail renderer reproduces the real input-to-pixel process.
[Tobin et al., 2017](https://arxiv.org/abs/1703.06907).

**First test:** validate appearance/timing against real paired examples, then
compare real-only training with synthetic pretraining using the same real data.
Evaluate only on untouched real sessions. Trace compositing may teach localization;
it does not produce physically valid gameplay transitions for policy imitation,
nor recover contacts that have no visible evidence in the real game.

### R13 — Replay-matching substitute labels

The existing [replay refinement proposal](model1_replay_finetuning.md) could
search small variations near an inferred gesture, retain reproducibly better
matches and behaviorally clone those candidates. This remains a project proposal,
not a validated learning algorithm. Better gameplay grades identify useful
substitutes, not the expert's original touches.

**First test:** first establish the repeatability floor of the reference and the
grader, controlling initial state as far as observable. Grade the whole gameplay
trajectory, not only a trick name or timing-warped video. A real-game scalar score
does not provide ordinary backpropagation. Do not start an unbounded optimizer.

### R14 — Gamepad as an experimental control only

Current publisher documentation establishes gamepad support. It does not expose
the controller-to-touch/physics mapping. The operator's inability to perform their
tricks on a controller rules out gamepad expert BC.
[True Skate publisher description](https://play.google.com/store/apps/details?id=com.trueaxis.trueskate).

Controller-driven board/background movement could test visual confounds, or
provide auxiliary perception footage. First inspect touchscreen events, rendered
trails and, if accessible, app/game input state: the game might create virtual
contacts. Do not automatically stamp controller-only clips with zero game-contact
labels. Apply false-positive tests to a detector/gate that represents inactivity;
the current admitted-linear regressor does not itself establish no-touch detection.
Controller repeatability does not isolate touchscreen delivery or intrinsic game
randomness. Controller action labels stay separate from touch labels.

## Alternative capture routes supporting these options

| Route | What it measures | Principal issue / first test |
|---|---|---|
| Android passive `getevent` | Driver contact samples | Compare against app logs and native video before trusting the map/clock. |
| App-boundary or developer logging | Delivered input; optionally game-consumed state | Obtain compatible access and measure overhead; no need for the whole source project. |
| An owned multitouch surface forwarding controls | Human commands we issue | May change expert motor habits; independently measure device receipt and timing. |
| External overhead plus side cameras | Estimated finger/contact geometry | Occlusion and brief lifts; validate against actual Android sensor labels first. |
| Android pointer overlay | Rendered coordinate/contact evidence | Useful for audit, frame-rate limited; keep target-revealing overlays out of policy inputs. |
| Replay/export inspection | Unknown until schema inspected | Replay support does not prove original contacts are stored. |

Official pointer APIs/overlays are useful building blocks, not validated expert
recorders. A stylus or ordinary mouse cannot supply arbitrary independent fingers.
[W3C Pointer Events](https://www.w3.org/TR/pointerevents3/),
[Android developer overlays](https://developer.android.com/studio/debug/dev-options).
External hand landmarks estimate anatomy, not the touchscreen contact centroid
or a confirmed down/up event.
[MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker).

Two tempting Android shortcuts were screened out as stock passive capture paths:
AccessibilityService selected motion sources suppress delivery to the rest of
the system, and TouchInteractionController stops reporting after delegation.
Full framework input tracing is conditional on enabled research builds, rather
than a stock-handset guarantee.
[AccessibilityService](https://developer.android.com/reference/android/accessibilityservice/AccessibilityService#onMotionEvent(android.view.MotionEvent)),
[TouchInteractionController](https://developer.android.com/reference/android/accessibilityservice/TouchInteractionController),
[AOSP input trace gate](https://android.googlesource.com/platform/frameworks/native/+/refs/heads/android16-release/services/inputflinger/dispatcher/InputDispatcher.cpp).

## Shared data, execution and evaluation gates

1. **Separate measurement layers.** Record driver sample, app-delivery, command
   submission and game-consumption times separately where available. A command
   is not independent proof of the delivered trajectory. No coordinate update
   does not mean finger-up.
2. **Establish input/video clocks.** Save original per-frame PTS and recorder
   origin, and validate their relationship to the input clock. scrcpy rebases
   recording PTS; retain that origin. Do not align input to a rendered trail
   consequence or to USB packet arrival time.
   [scrcpy recorder](https://github.com/Genymobile/scrcpy/blob/master/app/src/recorder.c).
3. **Validate execution separately.** Android input-device read access is not
   permission to write physical touchscreen events. scrcpy's touch messages have
   pointer identities but no requested execution timestamp; the server timestamps
   them on receipt. A low-jitter dense policy backend remains a separate question.
   [scrcpy injection](https://github.com/Genymobile/scrcpy/blob/master/server/src/main/java/com/genymobile/scrcpy/control/Controller.java).
4. **Keep causality explicit.** An offline inverse model may use future frames to
   infer labels. A deployed policy may use only information available before its
   command. Training-time plan encoders are different from the inference inputs;
   a test rollout's unknown future is never an available goal image.
5. **Preserve native data and schemas.** Keep raw events, complete lifecycles,
   mapping/clock uncertainty and exact frames immutable. Derived interpolation or
   fitted gestures are labelled as such. Introduce additive/versioned importers;
   preserve existing models, spin/overlap contracts and contamination exclusions.
6. **Split by whole sessions.** Also track parks, devices, app/physics/camera
   settings and temporal availability. Source/duplicate frames and derived clips
   stay in the same split. Keep selection on development/validation; lock final
   policy and touch-recovery evaluations before exposure.
7. **Report the relevant outcome.** Model 1 needs contact activity, short-gesture
   recall, identity, timing and full-path errors. A BC policy additionally needs
   closed-loop behavior, landing/trajectory quality and robustness to modest
   starting-state changes. Named trick success alone does not certify motion
   fidelity; reconstruction accuracy alone does not certify competent play.
8. **Use fair information and data budgets.** Compare methods using the same
   measured expert data, execution budget and observation availability. Retain
   random audit examples. A small feasibility test is not the >99.9% certification
   target, and published robot/game benchmarks are not True Skate validation.

## Suggested sequence of investigations

**First, resolve information and control access.** Check the available Android
handset without unlocking/replacing software automatically. Propose one bounded
calibration capture and one expert gameplay segment, each at most one minute,
to assess lifecycles, geometry, exact timestamps and whether normal expertise is
preserved. This only verifies a recorder; larger datasets require a later scope.

**Second, diagnose the current representation offline.** Audit the temporal
sampling and gesture-fit limits on development data; define the minimum event
and path representation the expert repertoire requires. Preserve ambiguous
footage as unknown rather than manufacturing labels. Gamepad confound tests are
optional and need their own bounded proposal.

**Third, compare simple direct BC and archived-video reuse on equal data.** Once
there are enough trustworthy demonstrations and a compatible executor, establish
simple causal BC, then compare R04 pretraining and R02 inverse labelling. Add ACT
or a hierarchical controller only when the corresponding failure is observed.

**Fourth, pursue latent actions or interaction-heavy imitation only if the earlier
comparisons justify them.** Keep raw-input fidelity and gameplay outcomes as
separate evidence. No paid cloud training, new tranche or retired optimizer is
authorized by this review.
