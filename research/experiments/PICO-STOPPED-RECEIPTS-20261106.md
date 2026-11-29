# Preserve release evidence after a device stop

Question: why did a legitimate reply after device Late become an unexpected-command host error?
Result: compiled Runtime reproduces DISARMED(Late) → pending STATUS → later release submission/completion; old HostSession rejects STATUS and stops reading before release evidence.
Decision: add a terminal stopped receipt-drain phase; retain only the matched pending reply, never restore command authority or invalid Model2 context.
Next: keep exact device faults in bench outcomes; independent link/phone checks remain separate. No rig, phone, model or firmware changes ran.
Link: Pico execution receipts → truthful own-action history → live Model2. This fixes evidence handling, not the underlying Late cause.

## Reproduction and change

Synthetic Python commands drive the real compiled Runtime. A down submits/completes at1,020,000us; USB is busy when the admitted lift is due1,038,000us. At1,038,501us the unchanged500us cap disarms Late. A previously issued reservation receives STATUS before USB becomes ready and submits/completes the safety lift. The test verifies this exact wire ordering. Before the fix it fails at STATUS with unexpected command reply; no later lift evidence can be consumed.

Device UncertainFailure/Disarmed sets armed=false and phase=stopped, except expected Cancelled1 during explicit cancelling/cancelled. A stopped session may drain its single matched pending ACK/STATUS. That reply clears pending only: advertised credit/revision cannot restore authority. Subsequent session/sequence/CRC checks stay mandatory; duplicate or unmatched replies remain failures. The exact original device reason/time remains in the append-only ledger.

Checked trailing release submissions/completions continue into the ledger, whose fault invalidation remains sticky. Even a confirmed lift cannot revive the old Model2 context. New commands and ARM fail; a new explicit session/handshake is required. A non-cancellation fault racing explicit CANCEL stays stopped regardless of ACK/event order, so a device Late cannot masquerade as normal cancelled completion.

Protocol corruption/gap/different-session/mismatched reply still latches failed and rejects subsequent input because continuity is untrusted. Emergency cancel_packet remains available; this patch does not provide receipt recovery after transport integrity is lost.

## Validation

63 targeted transport/execution-trace/policy-adapter tests pass. Added real-Runtime stop/reply/release reproduction; ACK/STATUS with misleading credit/revision; corrupt/wrong-session/wrong-sequence/event-gap cases; non-Cancelled fault racing Cancel ACK in either order. Existing handshake, cancellation, one-credit, model-history invalidation and partial-write bench tests pass.

Source/test evidence is committed code rather than a hardware capture. Runtime fixture adds only a ready operation to recover the fake USB backend after busy. No firmware or production live player change. Host failed remains reserved for integrity errors; stopped is terminal for motion but permits trustworthy receipt drain.


## Bench outcome check

The bench now validates unique report identities from the ledger, successful completions, neutral-only submissions and explicit cancellation, rather than equal raw wire counters alone. Missing pairs, down states, unsuccessful transfers, failed/stopped sessions, absent cancellation evidence or ANY non-Cancelled device fault cannot pass, including Late racing a valid Cancel ACK. Normal cancellation requires the device Fault1 evidence; a Cancel ACK alone is insufficient.

83 combined transport/execution-history/USB-binding/bench-outcome tests pass. Offline SSH revalidation of existing packet-deadline-rx-20261106 captures confirms smoke84/84 and3s1274/1274 plus1272/1272 still pass; every capture has only the expected device Fault1. This preserves those limited Mac results without treating the older pass logic as sufficient. Revalidation output is retained under rig hardware-adapter/host-stop-audit-20261106/INDEX.md; original captures untouched, no device ports opened.
