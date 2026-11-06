# Host plans must use the receiver's immutable time grid

Question: can the offline Model2 adapter advertise slots/feasibility that differ from the Pico receiver?
Result: two synthetic timing mismatches reproduced; shared receiver-exact mapping, immutable session timing and source-lease check fix them.30,000 plans/360,000 slots match compiled C++.
Decision: retain firmware timestamps and align host preparation to them; no2ms offset, policy-prefix trimming, model/checkpoint or live-player change.
Next: future coordinator must ARM using SessionTiming.origin_board_us, supply measured ingress/clock bounds and fresh calibration, then qualify physical transport/video.
Link: Model2 outputs → reserved/replaceable future plan → actual Pico action slots → truthful own-action history.

## Reproduced before changes

1. Epoch1,001,334,000ns, policy index2/tick1,034,667,333ns,80,000us calibrated delay and zero offset. The trace's nanosecond ceiling says first slot1,140,000us; StreamReceiver floors its60Hz offset to integer microseconds before the2ms grid ceiling and executes1,138,000us. prepare_plan rejects a legitimate plan with precision mismatch. This is a host bookkeeping error, not observed phone displacement.
2. Same session, initial epoch1,000,000,000ns; later index3 tick1,050,001,000ns implies a1us-new epoch. Adapter previously accepts a new origin920,001us while receiver keeps920,000us. Some suffix slots advertised2ms later than actually executed. A pure function deriving a fresh origin each call cannot enforce a session invariant without an explicit fixed context.
3. With zero delay, start1.001s/finish1.101s can precede the first future slot and look feasible, but its decision-start source is already100ms old. Receiver's source-age limit is75ms; first-slot feasibility alone is insufficient.

## Correction

SessionTiming is a frozen offline binding of session ID, policy epoch and complete Calibration identity/values. Prepare requires that explicit object and rejects epoch, session or calibration changes; a new handshake/session is required. Its origin_board_us is the value the future coordinator must use at ARM. This does not wire it into HostSession or production live play automatically.

Observation exposes the rational60Hz epoch implied by policy index/tick. decision_trace and prepare_plan share receiver_slot_us: integer-us session epoch plus integer-us60Hz tick offset, then the original2ms grid ceiling. All12 NEW states remain after lag10, e+11..e+22. Feasibility uses the actual first wire slot. Ideal nanosecond effect time remains separate; quantization_ns explicitly signed. Epoch/offset microsecond truncation can place a slot under2us before that ideal; forcing another nanosecond ceiling would spuriously move it by2ms. In reproduction1 the signed error is−666ns.

The source-age check includes inference elapsed time rounded conservatively to us plus the declared ingress guard, against an explicit profile default75,000us matching current firmware. An exact75ms source is allowed; adding1us ingress budget rejects it. The future coordinator must budget real link/reservation latency and clock-bound effects; a zero declared guard is not measured free ingress. Firmware source age, CRC, time grid, protected region, last-position lifts and whole-suffix rejection remain authoritative.

## Validation and limits

255 related Pico/execution-trace tests pass after the combined changes.

Tests cover all2,000 integer-us origin phases, epoch residues0/333/999ns and indices0/1/2/5/8. Each prepared12-state suffix is compared with actual compiled StreamReceiver::slot_us:30,000 plans and360,000 matching slots. Regression checks keep the real1,138,000us slot, reject an inference finishing between the formerly conflicting deadlines, reject sub-us/us epoch and calibration/session drift, and reject stale source independently of first-slot timing. Existing Python→C++→receipt-history test now binds SessionTiming explicitly.

This is offline prototype/API work. Repository search finds only test callers; no production runner, inference/checkpoint, holdout, firmware, rig service or device changed. The existing full-player observation/history integration remains held; physical clock/video calibration and transport qualification are still necessary.


Follow-up: [closed-loop integration/source clock check](PICO-MODEL2-LOOP-20261106.md) now requires explicit source-offset bounds in SessionTiming. A video timing point is not a source-clock interval; lower-bound stamping and full-width source-age budgeting prevent future-dated or already-expired decisions. Firmware/target slot mapping is unchanged.
