# Receipt-backed learned policy coordinator

Question: can actual Model2 outputs pass through one coordinator without rewriting committed touches, inventing own-history or moving late plans?
Result: six learned neutral replans pass the native receiver; extended run rejects its first nonneutral plan at the protected top edge; a160ms synthetic effect-delay profile stops on its first late inference.
Decision: retain transport-free coordinator/planner and stop behavior; keep actual phone deployment held for independent UART and video calibration.
Next: qualify owned Pi UART, then run this coordinator through measured transport/video bounds; do not clip unsafe learned output or lengthen the lag to hide a miss.
Link: recorded screen → learned Model2 → ACK-confirmed future queue → native Pico receipts → model own-history.

## What changed

`model2/pico_coordinator.py` owns one freshly ARMED HostSession and its immutable SessionTiming. It returns wire bytes/immutable model inputs; it opens no serial ports, performs no ARM and waits for no I/O. The caller must send returned CANCEL and keep receive/poll serviced while inference runs. Initial neutral proof supplies an initial FUTURE state only. Explicit bounded neutral warmup must produce real submission/completion evidence before model history is known.

Each decision reserves e+11 before inference. A full matching ACK must confirm session/sequence, acceptance, credit, revision and exclusive committed/stored frontiers. Three receipt-backed input states are looked up at the original frame ticks with a causal receipt cutoff. Ten committed-prefix rows come from the separate ACK-confirmed future mirror. Replacement changes that mirror only after its own full successful ACK, preserving every earlier knot. The mirror is pruned with a retained predecessor; no unbounded per-frame forecast log. Source identities, chunk continuity, cache/context bounds and calibration expiry are enforced. Unknown history, bad shape/region, expired source, late inference, malformed/missing replies and finite receipt overflow stop the coordinator and request cancellation. Polling and the independent device watchdog remain required.

`model2/pico_planner.py` feeds actual RGB frames/receipt states into the checkpoint's token encoder and incremental transformer, and supplies the ACK-confirmed prefix to generation. Lifted positions use the existing canonical zero training layout. Existing CPU preprocessing, outcome conditioning and shifted-noise continuation are preserved; no prediction Timeline supplies actual history. Cache/sampler belong to one coordinator context; a failed forward cannot retry the same input against a partially advanced cache. Existing BLE player/checkpoints remain unchanged.

HostSession now retains exactly one outstanding motion reply plus one distinct reserved CANCEL reply. Either arrival order drains without restoring authority; unrelated/duplicate replies remain faults and non-CANCEL device faults stay terminal. Previously CANCEL overwrote the original pending sequence. The host adapter now includes the firmware's4ms admission margin, separately from actual ingress time and source-age accounting. It previously could call a plan feasible with only2ms device headroom; the receiver would then refuse it. Default guard4ms matches current firmware; explicit alternate offline profiles must declare their own value.

## Saved-checkpoint rig check

Command: `scripts/model2/check_pico_offline.py` with explicit checkpoint, historical-live-smoke video, native receiver binary, evidence output and SYNTHETIC effect delay/uncertainty. Compile `tests/fixtures/pico_policy_loop.cpp` against the existing USB stubs and actual firmware Runtime/config/XR validator. No serial/phone endpoints exist in the script. Actual inference duration is charged to logical time while simulated receiver service/poll continues. One dummy CPU-kernel priming pass occurs before ARM, excluded from reported decision time.

Artifacts: plan-08-best.pt, epoch77, chunk3, lag10, flow32/relative, flow_steps10, trained max_chunks166. Input is retained live-15/episode-01.mp4 from SCENE-ROUTINE-20261102: decoded448×208 review video, originally resized from207-wide capture. No holdout selection, checkpoint selection, training or rescore. Source/arrival/effect clocks, transport delay and completion timing are synthetic. Recorded frames cannot react to generated touches. This tests integration compatibility and refusal paths, not landing quality, fresh-frame rate, physical calibration or simultaneous capture/inference performance.

| Run | Synthetic effect delay | Result |
|---|---:|---|
| learned-smoke-1 |80ms|6 neutral replans pass;23–49ms inference;472 receipt records; original100ms-ahead startup warmup |
| tight-budget-1 |160ms|Startup reservation rejected because100ms-ahead warmup froze past first model boundary; no inference. Retained setup failure |
| learned-smoke-2 |80ms|Warmup corrected to20ms ahead;6 neutral replans/72 knots pass;23.7–26.8ms inference;540 receipt records |
| tight-budget-2 |160ms|First inference26.032ms exceeds original first-slot budget; poll stops, cancellation drains;300 receipt records |
| learned-extended-1 |80ms|First6 neutral replacements admit; decision7 refuses whole suffix;590 receipt records |

The extended run was bounded at60 decisions and stopped at decision7 (observation index36). Its final predicted knot, tick58, requests finger0 Down at x0.946919/y0.019739, inside the protected top region. Eleven earlier neutral knots in that replacement are not partially installed. No output clipping, prefix trimming, resampling or model retuning was used to pass. This single open-loop refusal does not establish how often the model does this on a live phone. It shows that raw learned coordinates are not guaranteed admissible and that the new path stops when they are not. All completed runs finish host-cancelled with no host protocol fault.

## Checks and evidence

Tests exercise real native Runtime ACKs/receipts; six replans with moving/overlapping fingers and spin; prefix/history distinction; uncertain/missing history; unsafe final learned-shaped knot; late and stale inference; malformed/full-frontier ACKs; missing replies; crossed cancellation replies; ledger-full cancellation; wrong ARM binding; overlapping/skipped chunks and cross-boundary source conflicts. A real small planning network verifies frame layout, receipt-state tensor and committed-prefix tensor. 347 related Pico/execution-trace/planner tests pass. No data-loader/training contract changes.

Rig evidence: `PICO-COORDINATOR-20261106/INDEX.md` maps retained run results, decoded predictions, all native wire receipts and source snapshot. Failed setup and stopped runs remain alongside the neutral successes. Source snapshot is outside Git. No hardware flash, phone action, service restart, collection, installation, purchase or cloud spend. Saved physical Pico baseline remains restored from the preceding hardware block.

Recommendation: use the prepared Pi qualification next. After UART byte/clock/receipt checks pass, add a nonblocking real transport owner and measured video calibration around this same coordinator; keep inference separate from the I/O service loop. A physical full loop is still blocked on those measurements. Do not treat the synthetic80ms profile as a qualified replacement for the current160ms calibration.
