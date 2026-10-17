# Scene policy integration foundation

**Question:** Can the mixed-trick scene-to-gesture path run offline, and what is its inference latency on the execution computer?
**Result:** Repository suite: 922 passed, 2 skipped, 6 warnings, including optional clip IDs and behavior tags. The rig model-only latency fits under 250 ms, but the full freshness path has not been measured.
**Decision:** Keep strict guards and use the 64-width, one-layer option as the live latency fallback. No phone attempts, footage, training or landings were run.
**Next:** Import at least six complete Workshop attempt clips, assign clip IDs, review action labels/outcomes, then benchmark observation plus guard and start replay.
**Link:** [SYSTEM_MAP](../SYSTEM_MAP.md) · [scene policy workflow](../../docs/SCENE_POLICY.md)

## What ran

The full repository test suite passed 922 tests with two skipped and six warnings, including calibration-marker WDA status validation. The integration tests cover variable-length sequences, curved and held paths, quantization rejection, overlapping Model 1 windows, leakage prevention, automatic clip IDs, optional behavior tags, clip-level splits, whole-sequence candidate consistency, checkpoint reload, scheduler deadlines, stale frames and no retry on execution errors.

The intake assigns an ID to each complete attempt clip; a parent-session ID is optional. Model 2's six recent pre-touch frames include the visible board state and momentum, which is the intended conditioning context across attempts. Behavior-name tags in training reviews are optional and never enter the policy.

The execution host is an x86 CPU with MPS unavailable. With four CPU threads and six synthetic 207×448 RGB frames, width 128/two Transformer layers measured 176.55 ms median and 195.75 ms p95 over 20 runs. Width 64/one layer measured 155.26 ms median and 185.83 ms p95. These timings cover model inference only. They exclude frame decode/resizing, disk writes and the foreground guard; therefore they do not establish the end-to-end 250 ms receive-age check. The runtime aborts when that limit is exceeded.

No footage was present. No Modal training spend, live phone attempt or trick outcome was recorded. The existing collection and rig protections remain active.

Branch bug review fixed browser drafts leaking between label runs with reused generated IDs, sidecar rows being applied by array order rather than episode ID, and malformed correction JSON silently exporting the previous correction. A JavaScript regression test exercises the shipped review page. Two-frame predicted contacts whose sub-frame endpoints coincide now keep their native observed span with explicit flags instead of crashing the import. No rig protections or model contracts changed.
