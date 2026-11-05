# MODEL2-EXECUTION-CONTRACT-20261105

Question: what can progress before Ethernet parts arrive, without retuning the trick?
Result: current player loses source-frame identity, uses mutable predictions as history, and has insufficient ideal first-state time at its configured160ms compensation.
Decision: next proposed implementation is an offline execution/timing prototype; retain model checkpoints, fixed replay and held live changes.
Next:0.5–1 offline day,$0, fake-clock queue/ledger/adapter and fault checks, before a bounded hardware test.
Link: live observations → Model2 → timed executor → outcome; distinguish policy errors from scheduling/history errors.

Explore. Parent verified existing agent research against source at da45f1e7 and
recomputed retained live14/15 inference timings. No model inference/training,
holdout scoring, production edits, phone/rig actions, flashing or spend.

## Confirmed code behavior

`scripts/model2/play_chunk_live.py` obtains `(arrival,index,rgb)` from CaptureReader
but constructs policy input as `(next_tick,len(ticks),latest_rgb)`. The policy tick
and latest source frame are different clocks/events. Repeated images, source index
and callback age cannot be recovered from those substituted decision fields alone.
The reader has the real callback timestamp/index; this is a runner/trace issue,
not evidence that the original video carries phone render PTS. Do not merely swap
the tuple without specifying how observations are sampled on the trained60Hz grid.

`chunk_player.Player.decide` reads own-action history and the future prefix from
`Timeline.at`. `Timeline.plan` deletes the suffix from a supplied start and replaces
it. Sender independently reads `Timeline.at(now+delay)` and sends the chosen state.
There is no immutable per-send receipt ledger; a timeline forecast is not evidence
that its state reached USB, the phone or the game. Safety lifts also need honest
history/context handling rather than an unlogged difference from predictions.

Parent executed the unchanged Timeline class, extracted through Python AST, with
synthetic times: old state x=.3 selected by sender at1.023333 for effect1.183333;
new inference ends1.035 and replaces that same effect slot with x=.7. The later
timeline query returns.7 although sender had selected.3. This establishes a possible
code-level history disagreement, not an observed phone error or trick failure.

## Plan window and deadline, now pinned

Current lag10 prefix is future frames e+1..e+10. The first NEW state is e+11,
183.333ms after the last policy tick. Flow head computes32 future states then
`_flow_generate` slices the first12 returned states for live (chunk3×PLAN_AHEAD4).
Those12 are **after**, not inclusive of, the10-prefix frames: e+11..e+22.
Do not add another10-frame lead when designing the Pico adapter.

With configured sender compensation D=160ms, the ideal first-state selection time
is only183.333−160=23.333ms after that policy tick. Retained live14/15 logs contain
1,214 decisions; inference p95=35.149ms, max57.593ms, all exceed23.333ms even before
positive start/transport/scheduling costs. This is a necessary target-time mismatch,
not1,214 measured lost touches: sender phase can select the state later, a first
state can be up/unchanged, and previous plans already cover overlapping slots.
No retained immutable execution log permits reconstruction of actual received input.
D160 is the current configuration, not measured Pico USB latency. BLE81–91ms moving-
glow arrival is a different proxy, not a valid unqualified replacement constant.

## Proposed next work block

**Question:** can the host and executor agree on what is replaceable, what actually
submitted, and whether a new plan can still meet its target? **Link:** Model2→executor
and own-action feedback. **Box:**0.5–1 offline day,$0,no rig/training/flash; this is
a proposal, not implementation done by this audit. Earlier held live integration
and latency-constant changes remain held.

Build one transport-neutral queue/trace prototype rather than several video adapters:

- Keep source index/callback time, policy tick, decision start/end and intended effect
  slots distinct. Preserve checkpoint sampling and explicitly record repeats/age.
- Separate predicted, admitted future and submitted/completed action records. Use
  an explicit immutable prefix/replacement boundary; reject a late entire replacement
  rather than silently skipping its first press/lift or rewriting selected history.
- Keep ingress, cancellation and USB service bounded/nonblocking. A missed transition,
  queue expiry or receiver fault disarms future touches and requests explicit lifts
  at last submitted positions. USB acceptance/completion still does not prove game use.
- Exercise fragmented/delayed data, lost receipts, old packets, USB busy, underrun,
  replacement at a press/lift boundary and host stalls using fake clocks/backends.
- Reuse the successful unshifted trace as the healthy-path reference; compare its
  planned states/order/timing, not merely that a simulator exits without error.

If healthy commands stay identical and faults preserve truthful history/release,
propose≤30min bounded wired bench after UART wiring/parts are available. If not,
fix the offline discrepancy first. Do not train or add gesture offsets to compensate
for a scheduler problem. Exact wire schema, prefix reservation and baud are design
proposals in the preserved agent notes, not newly imposed project contracts.

In parallel, finish existing-footage pre-catch board/yaw comparison only if it can
distinguish a remaining geometry/catch hypothesis; avoid another glow-threshold sweep.
Receiver/capture implementation should follow one usable measured video source,
not precede it. Hardware parts alone do not repair the history/deadline contract.

Evidence under `SCENE-ROUTINE-20261102/model2-execution-contract/`: parent results,
agent committed-contract/probe, UART budget and pinned Pico scheduler research.
Source locations: `chunk_player.py` Timeline/Player/Sender; `plan_policy.py`
`_flow_generate`; `play_chunk_live.py` policy tick loop; `live_capture.py` reader.
