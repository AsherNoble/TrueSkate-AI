# Selected imitation-learning options — discussion, 2026-10-14

Research/design only. No capture, training or deployment was performed. This
expands the operator's selected options using the **conversation's numbering**.
The original [agenda](imitation_learning_options.md) uses stable R identifiers:
conversation 2 = R04, 3 = R02, 4 = R03, 10 = R11, 11 = R10; the other numbers match.

## Corrections and scope

Option 3 is part of the existing Model 1 → expert pseudo-labels → Model 2
approach, which is VPT-like. The orange trace is additional evidence for the
inverse model, not a reason to classify our architecture separately. Dynamics,
temporal context and trace ablations are refinements within that family.

The operator conjectures the coarse hierarchy in option 4 would not reproduce
their expert gameplay. Deprioritize it. Named phases and fixed primitives can
discard fine path/timing/correction detail. This is an operating research
preference and plausible concern, not a measured impossibility result for all
hierarchical models. Gamepad expert BC remains excluded.

## 1 — Direct measured-input behavioral cloning

Record native gameplay and complete expert contact streams, then train a causal
policy to output timed future contacts. Its input should include available video
history and the controller's ongoing contact state; its output preserves arbitrary
paths, down/held/up/cancel events and overlapping fingers, including spin.
Do not fit all expert paths to three waypoints before testing that approximation.

Separate a simple history-conditioned BC baseline, deterministic short gesture
chunks, and ACT-style chunk modelling. ACT is a literature precedent for learning
coordinated sequences from demonstrations; contact-aware output and lifecycle-safe
replanning are our adaptation. No averaging between press/lift states or unrelated
contact identities.
[ACT](https://arxiv.org/html/2304.13705v1).

Capture, replay and policy learning are three independent tests. First establish
logging accuracy; next replay a frozen human sequence to assess the executor;
only then attribute learned-policy failure to BC. A replay of one human sequence
is not a learned policy, and Android capture does not establish iOS transfer.

## 2 — Archived-video perception pretraining

Use available historical video to initialize perception, then train control from
measured expert inputs. R3M motivates the separation of video-based perception
learning from motor supervision. A small in-domain temporal/video objective would
be a project adaptation, not a reproduction of R3M's full objectives.
[R3M](https://proceedings.mlr.press/v205/nair23a.html).

The possible benefit is recognizing board pose, obstacles and trick context with
fewer measured demonstrations. Motion requires temporal information; a single
image encoder is not itself a velocity sensor. The key risk is that a convenient
representation discards tiny fast details essential for expert control.

Compare scratch, generic-pretrained and in-domain-pretrained perception with the
same labelled sessions, policy, input availability and inference budget. Check
fine gesture/timing and gameplay fidelity, not only broad visual recognition.
Hold final evaluation sessions out of pretraining too. This route does not repair
incorrect touch labels and cannot supply control supervision by itself.

## 5 — Latent control pretraining from video

This still learns an inverse representation, but replaces explicit finger labels
with a learned compressed description of visual transitions. An inverse encoder
observes context and a future frame; a forward decoder reconstructs that frame
from context and the restricted code. A separate causal policy learns to predict
the codes from observations available before control.

LAPO's offline grounding learns a decoder from code to real controls while keeping
the latent policy frozen. That decoder lacks observation context; the paper notes
the limitation. LAPA instead replaces its pretrained latent-output head with a
real-control head and fine-tunes using labelled demonstrations. These are distinct
grounding designs, and neither removes the need for real-control examples.
[LAPO](https://arxiv.org/html/2312.10812),
[LAPA](https://arxiv.org/html/2410.11758v2).

For True Skate the code need not mean a named trick or a physical finger. A useful
code must preserve control-relevant timing and fine motion; a code that mostly
describes camera changes is inadequate. LAPO explicitly flags visible-effect
delay; LAPA flags fine-motion and latency limitations. The orange trace can be
retained as evidence, but consuming code capacity with trail texture alone may
not help control.

First compare a small latent-pretraining probe with option 2 and direct BC using
the same measured data. Assess real contact boundaries, full paths and replayed
motion. Better reconstructed frames or tidy code clusters are insufficient.
Do not start by reproducing a large vision-language model.

## 8 — A small measured expert reference dataset

The shared foundation for 1, 2, 5 and most Model 1 diagnostics is paired natural
expert play and measured input. Start with a recorder-integrity segment, then a
separately scoped dataset with whole sessions reserved for development and final
evaluation. A one-minute feasibility recording is not a sufficient policy dataset.

Keep driver samples, app-delivered events and game-consumed state distinct.
Preserve original times, contact IDs, positions and boundaries alongside exact
video PTS, recorder origin, mapping uncertainty and game/device/settings provenance.
An unchanged position remains a held contact until a measured release.

Use the first accepted expert data to evaluate Model 1 before training on it:
onset/lift timing, identity, full path and active-contact errors, including when a
trail is missing or persists after lift. Keep a separate visible-trace annotation.
Fit clock mapping on calibration observations and assess it on unused observations;
two fitted anchors agreeing by construction is not independent timing validation.

## 9 — Expert-matched generated gestures

Use measured expert distributions of duration, path shape, reversal, speed change,
pause, short gap and overlap to propose inverse-model training examples. Sampling
can combine these properties in new ways while retaining broad spatial and scene
coverage; it need not reduce expert play to a library of named trick templates.

First freeze a small representative set and compare targets with independently
measured delivery. Keep requested path, encoded command and observed input
separate. Compiler success, WDA callback timing and MCU receipts alone do not
establish the realized contact path. Preserve protected controls and admission.

Compare equal-sized existing-distribution and expert-matched training cohorts on
untouched real expert sessions. Generated arbitrary controls are inverse-model
data, not automatically expert demonstrations for the policy.

## 10 — Temporal evidence and contact lifecycles

The default full Model 1 window selects 32 frames across about 2.3 seconds,
roughly 70–75 ms apart. This is a hypothesis about missing fine temporal evidence,
not proof that sampling caused the linear regressor's observed failures. Whole
gesture parameters may still be inferred from sparse persistent traces.

On retained development originals, compare current selection with native frames
and narrower/multiscale windows. Count evidence surviving around corners, speed
changes and short lifts. Changing the frame budget or window needs explicit
compatibility handling; recording faster alone does not alter model input.

Use measured labels to distinguish active input from visible trail. A joint model
could learn both, using history and age features. It must not equate trace
disappearance with lift. This is a changed-label/task hypothesis, not another
ungating or sharper-heatmap run. Offline labelling may use future frames; the
deployed policy's observation inputs remain causal.

## 11 — Active and diverse selection

Use disagreement plus session/park/speed/shape diversity to select review or
collection work, retaining a random audit component. Ensembles motivate an
uncertainty signal; they do not establish physical observability or truth.
[Deep ensembles](https://arxiv.org/abs/1612.01474).

Review equal-sized selected and random batches and record time, correctable errors
and unknowns. Separate incorrect visible geometry, calibration faults and missing
physical evidence. Route each to correction, recollection, exclusion or an explicit
unknown label. Do not ask reviewers to invent unseen finger coordinates.

The useful outcome is more verified information per unit effort. A disagreement
batch filled with invisible contacts is not a success; confidently wrong shared
failures are why random audit remains necessary.

## 12 — Synthetic trace rendering

Generate known paths/contact states and render their visible trails over varied
backgrounds. Randomize measured trail width, age/fade, saturation, compression,
occlusion, frame phase and rendering delay. Supervise visible trace and input
activity separately in the synthetic scene. Domain randomization provides a
general visual-learning precedent, not a guarantee for this renderer.
[Tobin et al.](https://arxiv.org/abs/1703.06907).

First fit appearance/timing on real development examples, then compare against
unused real paired clips. Only afterward compare real-only with synthetic-assisted
training using the same real-data budget. Synthetic truth belongs to the synthetic
renderer; if it draws a perfect live marker absent from the real game, it creates
an easier problem and misleading results. Composited trace/background clips can
train extraction, but do not establish physically valid policy trajectories.

## 13 — Replay-matching candidate labels

Start with a reference video and inferred gesture. Propose a small frozen
neighbourhood of changes, replay under matched observable conditions, and retain
only reproducibly better matches. Train on the accepted candidate with explicit
behavioral-substitute provenance while preserving original measured/command labels.
This is supervised candidate refinement; a real-game scalar score supplies no
ordinary backpropagation through the game.

The grader should preserve real tempo and compare full board motion and landing,
excluding cursor/trail shortcuts. Do not accept a matching trick name alone or
time-warp away timing errors. Establish repeated-reference variation and an
independent confirmation for selected winners. A single lucky match is not a
better label, and search cost grows rapidly with trajectory dimension.

First ask whether a grader distinguishes meaningful intentional changes from
ordinary repeat variation in preserved recordings. Begin live feasibility, if
separately authorized, with a known one-contact reference and matched starting
state. Arbitrary human videos may be harder because the initial physical state
cannot necessarily be recreated. Better replay does not identify original touches.
See the existing [discussion note](model1_replay_finetuning.md).

## Practical ordering

Use 8 to establish a common reference and capture feasibility for 1. Investigate
10 offline immediately, without attributing every existing failure to sampling.
Use 9 and 11 for targeted expansion once delivery is verified. Compare 2 as a
controlled initialization change and 12 as an extraction-only augmentation. Probe
5 on a small scale before substantial pretraining. Advance 13 after grading and
repeatability can distinguish improvement from noise. These options are compatible
parts of a program, not nine mutually exclusive replacements.
