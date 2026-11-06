# Packet work crosses queued USB deadlines

Question: which receive-to-service gap causes the remaining Mac-only Late faults?
Result: two Late snapshots locate packet work crossing deadlines; deadline-aware RX then passes both3s loads with1,274/1,272 exact submission/completion pairs.
Decision: keep deadline-aware receive scheduling as a candidate; preserve action times and500us/10ms gates. Do not replace Pico for a demonstrated scheduling problem.
Next: qualify independent receipt transport (owned Pi when available) and later phone output/video coexistence; Mac-only all-UP passes do not establish those links.
Link: Model2 → command processing → on-time Pico USB → reliable executed-action history.

## Direct measurements

New Mac-only RAM observer records link decode, motion decode, admission and reply durations, last packet start/end, pre-fault queued deadline and previous executor-service time. CRC export happens after disarm. Normal hardware image remains88,864B flash/30,176B globals, identical sizes to preceding candidate; diagnostic91,208B/31,632B.223 related tests pass, including snapshot latching/reset and unchanged exports. No phone actions.

| Field | Run1 | Run2 |
|---|---:|---:|
| Queued action due(us) |4,714,000|7,554,000|
| Previous executor service |4,713,928|7,553,700|
| Packet start |4,714,266|7,553,973|
| Packet end |4,714,551|7,554,501|
| Fault service |4,714,567|7,554,515|
| Packet kind/encoded bytes |Reserve/27|Replace/188|
| Link decode(us) |27|88|
| Motion decode |40|171|
| Admission |156|210|
| Reply |57|54|

Run1 last service was72us BEFORE the deadline, but the packet only began266us AFTER it. Run2 starts decoding27us BEFORE deadline and ends501us AFTER. Both miss500us cap at the following service. Between-service gaps639/815us include UART per-byte work, instrumentation and IRQs, not only packet CPU. This directly supports a scheduling problem: no executor service during the receive slice and atomic packet processing. It does not isolate IRQ time or establish a phone-side CPU ceiling.

Short0.3s passes85/85; both longer runs stop Late, no watchdog reset. Saved image restored/verified/rebooted, normal ESP bridge unchanged and reservation released. Evidence: rig hardware-adapter/packet-detail-20261106/INDEX.md retains sources/binaries, full receipts, checked packet/timing/reset exports and restore logs.

## Deadline-aware receive candidate

Use a receive-work guard before each byte, based on the next queued action and an explicit measured-work allowance; retain incoming bytes while near that deadline. Keep output/mailbox/link/TX service running. No sleep, busy wait for a packet, timestamp shift, merged obligation, dropped receipt or fault-limit change. The first allowance is an exploratory scheduling budget, not a proven worst-case CPU bound. Cancellation delay, RX headroom under one-credit command+reserved CANCEL, and service behavior must be tested before target comparison.


The implemented allowance is750us, based on observed atomic feed peaks near600us including interrupts. Before EACH byte, the sketch checks the next queued action. Within750us before it, or while it is due, RX consumption pauses and executor/link/TX service keeps running. Bytes stay in the IRQ-fed256B ring; one credited189B command plus reserved20B CANCEL fits. After the obligation is serviced or faults, receive resumes. This is a measured exploratory allowance, not a proven worst-case bound or a new timing tolerance. Cancellation can also be deferred during that window; if output cannot complete, the unchanged500us cap still faults. No sleep/new buffer/receipt suppression.

## Matched comparison

Same source observer, UART bridge, native CDC receipt route,60Hz knots,20Hz reservations and500Hz local reports; only receive scheduling changes. All-UP Mac-only:

| Run | Result | Submitted/complete | Clock width | Plan/reserve ACK |
|---|---|---:|---:|---:|
|0.3s smoke|pass|84/84|3808us|6/6|
|3s1|pass|1274/1274|3767us|60/60|
|3s2|pass|1272/1272|3826us|60/60|

All end with explicit cancellation(fault1), no Late export and no watchdog reset. The2ms repeat setting is a minimum interval from actual submission, not a guarantee of500 completed reports/s. Service delays and explicit repeat omissions can reduce throughput; these runs average about425 completed reports/s, not1500 completions in3s. No raw maximum-rate telemetry qualification is inferred. No intended action was retimed/coalesced to pass. Atomic feed maxima581/593us, service345/348us and loop1369/1324us remain: the mechanism is avoiding receive work near actions, not demonstrating faster decoding. Two exploratory3s passes are not long-duration, arbitrary-load or phone qualification.

224 Pico/execution-trace tests pass. New real-sketch test retains209 pending bytes near deadline, submits the admitted action at the original4000us, resumes bounded32B RX afterward and still faults at10501us for a10000us obligation. Already present gate, corruption, byte-budget and1,342-report reference tests pass. Normal build88,968B/30,176B globals; diagnostic91,304B/31,632B.

Evidence: hardware-adapter/packet-deadline-rx-20261106 retains complete source/build/UF2, checked post-run frames, all receipts and restoration logs. Saved original Pico image restored/verified/rebooted; normal ESP UART bridge retained; no phone actions or other services changed; exclusive reservation released. Independent CH340 high-rate loss, Linux/Pi forwarding and actual phone/video behavior remain separate unqualified items.


## Offline arrival-phase check

The real sketch runs against a fake UART/USB clock with10us cost per received byte and an additional300us or600us at the packet delimiter. A valid189B packet arrives at40 phases spanning one2ms report interval. All80 guarded cases retain/consume all189B and complete the original4000us action under the unchanged500us cap. The test-only earlier byte-only service pattern fails for some600us-work phases, giving a meaningful negative control. This is a synthetic algorithm check, not a CPU/IRQ/power/USB worst-case measurement. No firmware or rig state changed for this follow-up.
