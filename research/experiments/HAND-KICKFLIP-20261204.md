# First physical-hand tests on XR2 (4 December 2026)

- **Question:** can the assembled hand play the landed Workshop kickflip on the phone?
- **Result:** both fingertips register and release on XR2, and one paired sequence completed cleanly. The board turned but no kickflip landed. Powered finger lift was too weak to move the fingertips.
- **Decision:** the hand is developed in its own repo; this record keeps what was measured on the phone.
- **Next step:** none here. Contact targets are in the [landed Workshop reference](../evidence/HAND-KICKFLIP-20261204/workshop-reference.json).
- **Tools:** `scripts/ops/ioscap/hand_demo.py` films the hand and records XR2's screen together; `read_trick_banner.py` finds trick banners in a take. See `scripts/ops/ioscap/README.md`.

The entries below were written on `codex/hand-control` at the time, newest first.

## 2026-12-04 — Powered index lift with the wrist held still (HAND-KICKFLIP-20261204)

- **Ran** drove the index MCP through the recovered ENC4 feedback path and logged XR2 pointer events at fixed wrist poses. Separately compared raised-only motor commands at 0.65 and 0.75 Vq.
- **Result** the center-tail touch stayed active through 33 counts of index travel (0.73° at the shaft). At the shallow wrist pose, 18 counts of index travel and a separate 29-count middle PIP movement also left the touch active. Off glass, 0.75 Vq moved the index 64 counts, about 1.4°, similar to the roughly 60 counts at 0.65 Vq. The controller withheld the 0.90 Vq stage.
- **Decision** the wrist-only approach first touched at (0.929, 0.719). At the new resting position the matched 0.10 Vq lift produced six encoder counts off glass with no stable hold, so the powered comparison stayed gated. Check whether the index tendon takes up and the pad moves.

## 2026-12-04 — Index MCP feedback on the assembled hand (HAND-KICKFLIP-20261204)

- **Ran** read A1 immediately after Teensy boot with motor enables off, using GPIO and hardware SPI at several rates, then cleared the encoder error register and reinitialized the bus.
- **Result** the A1 return followed the input pull resistor. Three neighboring encoders returned valid readings with either pull. Index splay retained 0.51° after its 1.21° excursion. The operator confirmed the index PIP spool is unfinished.
- **Decision** the powered-down ENC1/ENC4 plug swap isolated the fault to the ENC1 path. The index MCP read 13537–13540 on ENC4. The manual index lift went from raw 13540 through zero to about 650, peaked at 660, then returned to 13532. Increasing counts lift the MCP. Use ENC4 feedback and disable powered index splay while the plugs are swapped.

## 2026-12-04 — Single-pad placement and raised wrist speed (HAND-KICKFLIP-20261204)

- **Ran** filmed a centered physical wrist stroke in Workshop on XR2 and measured both wrist encoders during raised strokes requested at 120, 180 and 240 counts/s.
- **Result** the operator saw a grounded spin. The second pad stayed down to the right of the deck. With the original tracking cutoff retained, both wrists exceeded 144 counts/s together for 408 ms on the revised 180 profile. At a requested 240, each peaked at 160. Servo voltage stayed between 11.4 and 11.6 V.
- **Decision** the 180 Workshop replay kept a single pad on the tail. Wrist peaks were 172/160 counts/s. The stationary board stayed grounded while the lift timed out. A second, faster release cleared the index. Film showed first contact off-board at (0.772, 0.598), followed by a drag onto the deck. Reposition the hand for an on-deck touchdown.

## 2026-12-04 — Isolated middle MCP drive and screen contact (HAND-KICKFLIP-20261204)

- **Ran** tested signed A5 pulses and electrical phase offsets off glass, then recorded XR2 pointer IDs during bounded forward and reverse pulses at fixed wrist positions.
- **Result** the original phase at 0.90 V moved A5 59 counts, with rapid spring return. Near glass, A5 advanced 54 counts in 56 ms or held about 45 counts for over 50 ms. A reverse pulse moved nine counts. None changed the active touches. Wrist repositioning did release the upper pointer while the original tail pointer stayed down.
- **Decision** check spool and fingertip motion together to determine where the powered travel is absorbed. Keep the selective wrist release available for the demo.

## 2026-12-04 — Paired wrist sequence completed in Workshop (HAND-KICKFLIP-20261204)

- **Ran** used XR2 pointer IDs to identify a clear wrist pose, then programmed the pop, release, second stroke and final release as one Teensy command.
- **Result** both tips lifted within 276 ms of a fast release command. The paired calibration had an 808 ms contact-free gap. The Workshop replay completed all six movements in 4.416 s; both touch indicators cleared twice and the board turned twice, grip-side up.
- **Decision** use the completed compact Workshop take (4.216 s) as the baseline. A faster calibration gave 882 ms pop, 767 ms clear, 525 ms second contact and 29 XR points outward. Both pads released before the stage-five cutoff. The 70%-speed reference targets are 107/359/143 ms. Reduce the time on the glass and verify a longer pop before retrying the game.

## 2026-12-04 — Wrist placed a tip on the tail with XR2 fixed (HAND-KICKFLIP-20261204)

- **Ran** positioned the wrist from the XR2 touch coordinates and filmed separate lateral and lengthwise strokes in Workshop.
- **Result** the tail contact centered at (0.506, 0.694); the second tip landed right of the board. Calibration showed the lengthwise drag moved about 50 XR points down and 24 left. In Workshop the tail glow moved past the tail, the board pitched and turned, and the grip stayed up. The lift tripped its position/load guard and both wrist drives switched off.
- **Decision** keep XR2 fixed and use the centered wrist pose for the tail. Verify a clean release after the pop before adding the outward flick.

## 2026-12-04 — Both adjusted fingertips register together on XR2 (HAND-KICKFLIP-20261204)

- **Ran** approached the XR2 touch page using only the wrist, then tried a two-stroke Workshop sequence.
- **Result** XR2 registered two pointer IDs at the same device timestamp. Both released and reappeared on retreat. In Workshop the first wrist sweep completed, the lift timed out, and the sequence stopped before the flick. The board stayed flat.
- **Decision** check A5 electrical alignment under the current setup. Manual contact held at 15090 and cleared near 14767. Powered A5 moved from 14768 to 14816 before the stall cutoff, with zero XR2 touch events. The corrected wrist-only flick completed in 434 ms. The game showed contact at (0.819, 0.508), right of the flat board, and the lift timed out with both drives off.

## 2026-12-04 — Physical hand demo preparation (HAND-KICKFLIP-20261204)

- **Ran** mapped A3 middle splay, A4 index splay, A5 middle MCP and A6 index PIP, then tested wrist approach, release and a slow sideways Workshop stroke. The index PIP was unpowered.
- **Result** XR2 reported pointerdown at (0.918, 0.870) in browser viewport coordinates during the approach and pointerup during lift. Wrist counts at the approach stop were L2596/R2588. A later accelerating sweep visibly rotated the Workshop deck about 29° before it returned level. No kickflip was confirmed. Middle MCP reached 7.1° under load. On the replacement board, the rear-right touch appeared 3.16 s before command J and the deck steered. The wrist tracking guard ended the flick at 395 ms with torque off.
- **Decision** use independent finger lift to keep the tail clear between contacts. Two wrist approaches produced presses within 11 XR points of each other and two releases, followed by incidental recontact after torque-off. Compare with the [landed Workshop paths](../evidence/HAND-KICKFLIP-20261204/workshop-reference.json). With the wrist at L2714/R2605, an isolated middle MCP move travelled 1.69° before its stall guard disabled the motor. XR2 recorded no touch events during the move.
