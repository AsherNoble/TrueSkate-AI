# Offline host→receiver→history loop before live integration

Question: can Model2-shaped replanning use actual receiver admissions/receipts without rewriting committed future or past history?
Result: compiled Runtime plus the production XR profile passes bounded neutral startup, six overlapping12-state replans, rejected-replacement/watchdog/release, and uncertainty cases using synthetic time/USB only.
Decision: retain separate ACK-confirmed admitted future and receipt-backed history. Expose matched reply payload/revision watermark; keep real source clocks separate from video-effect estimates.
Next: build the smallest coordinator around these contracts, then physical independent-link/calibration qualification. No learned policy or phone outcome claim.
Link: observations → Model2 plan → Reserve/Replace admission → Pico execution receipts → own-action history.

## Native closed loop

Test harness compiles the actual pico_stream.ino profile and Runtime, with synthetic time, byte delivery and USB completion. Protected bounds/spin checks,500us lateness,75ms source age and100ms source watchdog remain real production code. No serial ports, rig, checkpoint, dataset, training or phone operations.

ARM starts an empty receipt ledger even with confirmed neutral flags. The harness sends explicit bounded neutral seed plans with fresh20Hz sources and waits real compiled Submitted/Complete evidence before preparing receipt-backed model inputs. It does not fill earlier history with asserted neutral. A queued200ms suffix does not extend the100ms source watchdog.

Healthy test uses exact SYNTHETIC clock/effect ground truth, not an RTT midpoint or a physical zero-uncertainty claim. Six Model2-shaped decisions,50ms apart, each read six receipt-backed history states, reserve e+11 before inference and replace all12 NEW states. ACK-confirmed future knots preserve every t<F prefix. Actual nonrepeat submissions agree with the final admitted schedule through both fingers and held spin. At one decision the future predecessor is already Down while the currently reflected physical history is still Neutral: these are deliberately separate data sources.

Rejected-path case freezes a future held-left-edge touch, then deliberately supplies the wrong Neutral predecessor to the host adapter. The actual XR validator rejects the diagonal missing-corner crossing as whole-plan STATUS(flags1,credit1). Mirror remains unchanged and source lease is not renewed; watchdog stops future motion and retains safety-lift submission/completion evidence. A matched STATUS with credit is not successful admission.

With100us synthetic effect uncertainty at an actual transition, history remains unknown despite matching USB receipts. The old context is not repaired from a prediction or by discarding uncertainty. This is an integration constraint for the future coordinator; no new production fallback/checkpoint input schema was introduced.

## Host prerequisites implemented

HostSession.last_command_reply retains the immutable full matched ACK/STATUS: callers must match seq, kind, flags, phase and frontier/end, not only credit/revision. Device_us is low32 bits; it is not an absolute64-bit board clock without unwrapping. committed_until/stored_until are60Hz indexes, and stored_until<F can be legitimate when the queue is empty/short.

Active revision is the maximum known validated event/reply revision. A submitted action can advance it after a Replace ACK; stale Reserve is then rejected. Native test exposes that STATUS and allows a retry against the learned current revision. Older generated events draining after newer ACKs cannot regress revision; events never free a pending command credit. Stopped/cancelling sessions gain no new authority.

The current wire does not return Reservation.prefix/state. Live glue therefore needs an ACK-confirmed admitted-plan mirror, not mutable forecasts or an assumed query result. The harness implements a test-only mirror, not a deployed coordinator. Actual ARM origin, fresh-source≥armed_device_us, full reply validation, bounded retry of the ORIGINAL F, calibrated observation sampling, and cancellation/fault handling must be bound explicitly.

## Separate source clock correction

SessionTiming now requires explicit source-offset lower/upper bounds, valid throughout the declared calibration window including drift; even exact synthetic clocks state them. Video-effect uncertainty does not define those bounds. Prepared source uses decision-start plus lower bound; lease precheck adds the FULL interval width plus declared ingress. This avoids future-dating source at one endpoint and understating source age at the other. No midpoint, packet-arrival renewal, delayed target or source-age relaxation.

Native regression: clock interval[0,2000]us, nominal1000us, true offset0 and100us inference. Old point stamp is900us in the board future and receiver rejects it; new lower stamp is accepted. Opposite interval endpoint is checked in the source-age budget. Future live glue must use bounds backed by actual clock measurement/drift validity and must respect the ARM epoch; this does not manufacture a physical clock profile.


Validation:287 related Pico/execution-trace checks pass across the combined integration/history changes. New native loop tests use actual protected geometry/spin checks,500us lateness and100ms watchdog; source-interval acceptance/rejection is separately checked against compiled Runtime. Existing1,342-report reference and host corruption/one-credit/stop tests pass. All changes remain on the session branch; no live deployment or new rig experiment ran in this block.
