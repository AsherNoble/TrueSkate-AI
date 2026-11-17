# Separate input timing from the trail response

Question: how long after input actually happens does its trail appear, separately from executor delivery time?
Result: operator clarified the objective; the Pico optical pilot measures an aggregate USB-completion-to-display response, not a universal game-only or finger-contact delay.
Decision: keep clock alignment, executor delivery, input processing and visible response separate; retain measured boundary names and allow an unresolved/zero delta.
Next step: prepare a directly observed physical-contact/visible-response check; no new device run is authorised by this record alone.
Link: actual-input-time Model 1 labels require independent input evidence before supplying causal expert actions to Model 2.

## The boundaries

`command issued → physical contact / virtual delivery → game receives input → trail rendered → displayed / recorded`

- Execution delay: command to the chosen delivered-input boundary; method-specific.
- Input-to-visible-trail delay: visible response minus that input boundary. It can
  include digitizer/OS handling, game processing, rendering and display; its exact
  contents depend on the reference. Measure it rather than assuming zero.
- Game-only delay: game input receipt to trail rendering. External images and a
  USB callback do not separately identify these internal events. Suitable input
  and render instrumentation would be needed to isolate this term.
- Clock mapping: how timestamps from different clocks correspond. A real response
  delay remains after clocks are synchronised; it must not be absorbed into an
  offset fitted to the same response and then declared absent.
- Recording/display timing is another boundary. Matching the same visible content
  links the two recordings but does not reveal the absolute iOS capture clock.

For a moving gesture, compare the same position's input time with the time its
head reaches that position, preserving reversals/holds and uncertainty. A first
faint pixel, brightest patch and geometric head point are distinct observables.
No one universal response delay across executors, speeds or devices is assumed.

## Existing evidence and labels

Pico's LED marks successful USB completion. WDA submission/return, a physical
finger contacting glass, and a robot command are different references. None is
silently renamed game input receipt. The current roughly 100 ms bright-patch
estimate includes the remaining downstream stages after USB completion.

Existing Pico alignment is fitted to visible onset/motion; it is not independent
proof that actual input time is aligned with the recording clock. Historical
labels and bundle contracts keep their original convention. The clarified goal
is to label when input actually happens; a correctly timed input label can lead
its later visible trail. Do not reinterpret existing artifacts or change offsets
until that boundary and the independent clock mapping are supported. The 2%
position cap remains; visual overlap alone does not establish input-time accuracy.

## Concrete proposed next measurement (not run)

First check whether a low oblique 240 fps shot clearly resolves both the physical
contact instant and the trail at that location. Finger occlusion must be marked
unobservable, never interpreted as delayed rendering. If contact/trace cannot both
be seen, stop that analysis and select a visible narrow conductive contact or an
independently timestamped contact sensor; do not invent contact time from commands.

If visibility works: ten isolated taps and eight sweeps (both directions/speeds),
under 45 seconds, same XR/Workshop and screen region as the Pico pilot. For each,
retain last-definitely-no-contact / first-definite-contact frames and corresponding
trail onset or same-position crossing intervals. Subtract intervals on the same
camera clock; report whether zero is excluded at that resolution. Physical-input
and Pico results remain separately named. No WDA/robot latency is inferred from them.

Preparation/analysis box: roughly 30–45 minutes plus operator setup, $0, one short
capture if the visibility check succeeds. This is a proposal, not an armed run;
operator approval/readiness is needed before new filming. No new gear, training,
collection restart, code/schema change or delay correction is included.
