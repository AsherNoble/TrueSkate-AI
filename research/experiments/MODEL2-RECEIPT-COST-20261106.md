# Bound receipt-history CPU cost for Model2

Question: does receipt processing grow enough to consume Model2's50ms decision interval?
Result: local synthetic30s/500Hz ledger drops append3.463→0.079s total and six current-history lookups34.974→0.038ms after indexing; semantics match reference checks.
Decision: keep ordered indexes/current-evidence fast path; retain historical causal scan. No live-player or hardware performance guarantee.
Next: integrate the coordinator with finite ledger capacity and context invalidation; synthetic rig cost is checked below, live contention remains unmeasured.
Link: Pico receipts → timely own-action history → next Model2 inference.

## Measurement

Single rough before/after sample on laptop Darwin/arm64/Python3.11, synthetic interleaved Submission/Completion pairs, nominal500Hz, capacity100000, alternating neutral/down state blocks and six near-current completed-history queries. No checkpoint, corpus, holdout, phone, rig or training.

| Logical duration | Baseline append | Indexed append | Baseline six queries | Indexed six queries |
|---|---:|---:|---:|---:|
|6s/3000pairs|148.9ms|14.6ms|6.845ms|0.037ms|
|30s/15000pairs|3462.8ms|78.7ms|34.974ms|0.038ms|

In the30s baseline the first1000 pairs take19.7ms and last1000 take440.3ms; indexed4.8/5.1ms. This exposes growing algorithm cost, not an observed production player stall: the prototype ledger is not yet connected to live inference. Laptop speed does not establish Intel rig speed. Six queries per decision could otherwise consume much of its50ms cadence before inference.

## Change and semantics

Submission IDs and board times share validated nondecreasing order. Bisect insertion checks only immediate neighbors instead of scanning all prior reports; ordered arrival appends. Covered-attempt IDs and orphan completion IDs are indexed. Current-evidence queries bisect the latest definite/uncertain submissions, check exact covered-ID gaps, orphan completion, completion membership, gap validity and state uncertainty.

The fast path applies ONLY when all retained receipts are known at the requested cutoff. Arbitrary earlier known_at cutoffs use the previous full causal scan. Fault invalidation remains sticky but future faults do not contaminate earlier cutoffs. No event is removed, invented or relabeled; forecasts cannot enter receipt history.

Differential tests cover shuffled IDs/arrival, completion-before-submission, equal board times, identical/conflicting duplicates, NoSubmission coverage, missing tokens, orphan removal, uncertainty/state transitions, negative clock offsets, receipt gaps and historical/future-fault cutoffs. Neighbor-order rejection also compares against the original all-prior invariant. Arbitrary-order insertion/historical queries may still cost linear work; this is not a general worst-case bound.

HostSession default capacity16384 remains unchanged: at full500Hz with two receipts/report it intentionally stops after roughly16s. The30s synthetic benchmark explicitly uses a larger capacity, not a silently widened live limit. Evidence retains baseline/optimized source, benchmark script/results outside Git under MODEL2-RECEIPT-COST-20261106.


## Intel rig follow-up

Same retained baseline/indexed source and synthetic workload run on the actual Darwin/x86_64 rig (Python3.11). No device traffic, deployment/source changes, collection or inference was running as part of this probe. This is one sample, not latency under simultaneous capture/inference.

| Logical duration | Baseline append | Indexed append | Baseline six queries | Indexed six queries |
|---|---:|---:|---:|---:|
|6s/3000pairs|403.6ms|36.7ms|17.330ms|0.102ms|
|30s/15000pairs|10889.7ms|202.7ms|104.684ms|0.090ms|

At30s the original six-query work alone exceeds two50ms decision intervals on this host. Indexed current-history queries remain below0.11ms in these samples; baseline/indexed returned histories match exactly. Keep the optimization before integrating own-history into Model2. Capacity was explicitly100000; unchanged default16384 would stop earlier and remains a separate coordinator decision. Rig evidence `MODEL2-RECEIPT-COST-20261106/rig/INDEX.md` retains both source snapshots, runnable benchmark and results. No production stall or live deadline guarantee is inferred.
