# LEARN-REPLAY-PILOT-20261013 — XR1 curved-gesture training in Macba

**Question.** Could curved Model 1 reconstruct a single commanded gesture from a Macba gameplay clip?
**Result.** The checkpoint chosen on validation passed 20 of 80 test clips. It recovered 16 of 40 arcs and 4 of 40 random chains.
**Decision.** The operator skipped the planned replay on October 15. Only five of the 18 replay candidates with a reference clip passed the offline test.
**Next step at the time.** Measure performance on trick-speed gestures in Workshop.
**Evidence.** The laptop evidence folder `LEARN-REPLAY-PILOT-20261013/INDEX.md` indexes the capture, training manifest, checkpoints and original scores.

## What the model had to recover

XR1 ran True Skate in Macba. WDA commanded one curved contact lasting 300–1,200 ms
per clip. The label used the commanded path and the phone's WDA submission time,
aligned to the recording with visual markers. A passing prediction located both
touch-down and lift within two frames. It also predicted contact and a position
within 0.03 of the target in normalized screen coordinates on at least 95% of the
labelled contact frames. The score measures recovery of the commanded gesture.

## Capture and training

The pilot used all 600 candidate slots. Calibration failures cost 170 clips.
The 430 admitted clips comprised 320 for training, 30 for validation and 80 for
testing. Each recording belonged to one split. The single-seed run used one
Modal L4 for 40 epochs at an estimated cost of US$0.30.

Epoch 35 passed 8 of 30 validation clips. On the single test evaluation it passed
20 of 80. Of the 60 misses, 23 exceeded the two-frame timing allowance and the
other 37 met both boundary tolerances but missed the path requirement. Median
absolute onset and release errors were 8 and 19 ms respectively. The 90th
percentiles were 20 and 137 ms. The pilot ended before gameplay replay, so it
provides no landing rate.

The saved `training-manifest.json`, `seed0-20261015/validation-035.json` and
`seed0-20261015/test-once.json` in the evidence folder contain the original
split, validation score and per-clip test results.
