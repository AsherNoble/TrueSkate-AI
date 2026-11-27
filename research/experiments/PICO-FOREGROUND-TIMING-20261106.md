# Foreground timing of the Mac-only neutral-load failure

Question: what occupies the Pico foreground when the clean-receipt neutral test misses its500us action deadline?
Result: both observed Late cycles contain a1.317–1.319ms Runtime.feed call and a2.330–2.476ms loop; USB flush37us in both.
Decision: packet processing is a measured contributor; test faster identical CRC checks before changing hardware or the deadline.
Next: matched profiling image with a compile-time CRC table; preserve every integrity check, admission rule and wire byte.
Link: Model2 commands → executor service opportunities → timed USB output; Mac diagnostic, not a phone outcome.

Operator-authorized autonomous Mac-only all-UP test, GUI host context, no phone actions. Foreground observer stores maxima in RAM and latches the fault-cycle spans. Counters reset on every rising armed session; startup/unarmed activity is excluded. Only after neutral disarm can a native CDC `?` request export two215B ASCII/hex snapshots, each CRC32C-checked. No formatting/logging runs during execution. Normal UART profile compiles the observer out.

Same Arduino-Pico4.4.4/TinyUSB3.4.2 diagnostic route and gates as [CDC isolation](PICO-CDC-ISOLATION-20261106.md). Instrumented image89,120B flash,30,960B globals. Counter reads/copies add overhead, so timings describe the instrumented diagnostic rather than an unmodified phone profile.

| Fault-cycle measurement | Run1 | Run2 |
|---|---:|---:|
| Clock width |3.653ms|3.285ms|
| Foreground loop duration |2,476us|2,330us|
| Largest single Runtime.feed call in that loop |1,317us|1,319us|
| Largest Runtime.service call in that loop |357us|404us|
| CDC flush call |37us|37us|
| Previous loop-start gap |583us|750us|

Both terminate with Fault::Late(4), not CRC loss. Across each armed run, maximum feed call1,400/1,327us, service563/568us, loop2,553/2,582us. A feed duration includes interrupt preemption; this does not yet isolate CPU instructions from interrupts. Source inspection finds three whole-packet CRC checks on the valid motion path: link-codec rejection, command decode, then StreamReceiver decode. CRC currently uses eight bit steps per byte. Every check remains necessary until safely consolidated; optimizing the shared CRC implementation can test its cost without weakening validation.

181 targeted tests pass before the CRC optimization, including post-fault snapshot freezing, new-session reset, checked export, CDC backpressure, real Runtime/load and exact replay. Both full timing exports passed CRC. Original Pico candidate restored and verified; normal ESP bridge unchanged; locks released.

Evidence: rig `SCENE-ROUTINE-20261102/model2-execution-contract/hardware-adapter/cdc-isolation-20261106/timing-profile/INDEX.md`, `profile-neutral-{1,2}.json` and matching `.timing.json/.bin`; sources/build/UF2 and restore logs retained there.
