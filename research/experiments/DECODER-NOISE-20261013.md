# DECODER-NOISE-20261013 — refitting the points in a predicted gesture

**Question.** Does adjusting the coordinates at the decoder's chosen times improve recovery when its predictions are noisy?
**Result.** The original decoder recovered 15,992 of 43,200 synthetic cases within the scoring and safety limits. Refitting the coordinates recovered 17,127.
**Decision.** The original production decoder stayed in use. The refit gained 1,467 cases and lost 332 that had previously passed.
**Next step proposed at the time.** Measure these paired gains and losses on actual model predictions before adopting the change.
**Evidence.** The laptop evidence folder `DECODER-NOISE-20261013/INDEX.md` indexes the plan, paired results, summary and verification.

The study used 192 legal commands spanning eight shape and control-boundary
families. Both decoders received the same coordinate predictions and the same
touch-down and release predictions. On exact inputs the pass count rose from
184 to 189 of 192. Across all noise conditions, protected-control rejections
rose from 10,884 to 10,931. The challenge deliberately included paths close
to protected controls, so these rates describe the synthetic challenge.
