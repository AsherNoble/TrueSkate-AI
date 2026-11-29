# EXEC-TRANSFER-20261013 — how the rendered trail affects gesture timing

**Question.** Can visible trail position reveal when a WDA contact led or lagged its command?
**Result.** Across 728 clear locations in 23 of the 100 reviewed clips, trail intensity fell to half about 92 ms after its local peak and crossed the detector threshold about 194 ms after that peak.
**Decision.** Keep the original curved-data review result of 83 meet, 16 fail and one unclear. The trail alone could not establish the sign of a small timing difference.
**Follow-up.** The team measured delivered touches in an independent XR1 helper and separately reviewed first visible contact in Macba. [XR1 measurement](PHYSICAL-TRANSFER-20261013.md)
**Evidence.** The laptop evidence folder `EXEC-TRANSFER-20261013/INDEX.md` indexes the retained analyses. Some original temporary movies and caches were lost before the historical study closed.

The tracker produced enough accepted frames for 59 of the 100 clips. Its
median apparent offset was −2.53 ms. Moving the assumed edge of the trail
by four native pixels in a sensitivity check changed that median to +1.19 ms.
On one path that nearly retraced itself, the tracker treated lingering glow
from the earlier pass as a new trail head. This invalidated its apparent
170 ms lead on that clip.

The position of a fading trail, the command submitted to iOS and the touch
delivered to an app each have their own timing. The October movies measured
the rendered trail relative to a calibrated command.
