# Packet work crosses queued USB deadlines

Question: which receive-to-service gap causes the remaining Mac-only Late faults?
Result: two checked Late snapshots show packet handling across a queued action deadline; faults detect567us/515us late after639us/815us between executor services.
Decision: byte budgets alone do not bound packet CPU time; test deadline-aware receive admission while retaining action times and500us/10ms gates.
Next: defer RX near a queued action, keep executor/TX servicing, then matched0.3s/3s all-UP comparison and restore saved image.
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

## Candidate next change

Use a receive-work guard before each byte, based on the next queued action and an explicit measured-work allowance; retain incoming bytes while near that deadline. Keep output/mailbox/link/TX service running. No sleep, busy wait for a packet, timestamp shift, merged obligation, dropped receipt or fault-limit change. The first allowance is an exploratory scheduling budget, not a proven worst-case CPU bound. Cancellation delay, RX headroom under one-credit command+reserved CANCEL, and service behavior must be tested before target comparison.
