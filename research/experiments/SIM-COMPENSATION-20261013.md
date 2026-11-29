# SIM-COMPENSATION-20261013 — adjusting curved commands in the simulator

**Question.** Can changing legal segment timings and intermediate points make a simulated WDA gesture follow the intended path more closely?
**Result.** Across 16 held-out paths, mean trajectory RMS error in normalized coordinates fell from 0.01944 to 0.01661, a 14.58% reduction. Two paths passed the full position, waypoint, hold and release criteria.
**Decision.** The candidate missed the predeclared 25% reduction and 16-of-16 joint pass criteria. The team kept the existing executor.
**Physical evidence.** A [separate XR1 study](PHYSICAL-TRANSFER-20261013.md) measured the unmodified executor on a phone.
**Evidence.** The laptop evidence folder `SIM-COMPENSATION-20261013/INDEX.md` indexes the frozen plan, commands, measurements and sensitivity analysis.

Four development paths and 16 held-out paths were selected in advance. The
simulator executed 160 measurements and two setup requests. No original path
passed all the criteria. After adjustment, two straight paths passed, lasting
463 ms and 739 ms. Accounting for gaps in the recorded samples reduced the
estimated RMS improvement to 13.82% and yielded the same two passes.
