# Scene policy integration foundation

**Question:** Can the mixed-trick scene-to-gesture path run offline, and what is its inference latency on the execution computer?
**Result:** Repository suite: 919 passed, 2 skipped, 6 warnings, including the final WDA response-check test. The rig model-only latency fits under 250 ms, but the full freshness path has not been measured.
**Decision:** Keep strict guards and use the 64-width, one-layer option as the live latency fallback. No phone attempts, footage, training or landings were run.
**Next:** Import at least six overlapping-repertoire Workshop recordings, review the complete attempt episodes, then benchmark observation plus guard and start replay.
**Link:** [SYSTEM_MAP](../SYSTEM_MAP.md) · [scene policy workflow](../../docs/SCENE_POLICY.md)

## What ran

The full repository test suite passed 919 tests with two skipped and six warnings, including calibration-marker WDA status validation. The integration tests cover variable-length sequences, curved and held paths, quantization rejection, overlapping Model 1 windows, leakage prevention, recording-level splits, whole-sequence candidate consistency, checkpoint reload, scheduler deadlines, stale frames and no retry on execution errors.

The execution host is an x86 CPU with MPS unavailable. With four CPU threads and six synthetic 207×448 RGB frames, width 128/two Transformer layers measured 176.55 ms median and 195.75 ms p95 over 20 runs. Width 64/one layer measured 155.26 ms median and 185.83 ms p95. These timings cover model inference only. They exclude frame decode/resizing, disk writes and the foreground guard; therefore they do not establish the end-to-end 250 ms receive-age check. The runtime aborts when that limit is exceeded.

No footage was present. No Modal training spend, live phone attempt or trick outcome was recorded. The existing collection and rig protections remain active.
