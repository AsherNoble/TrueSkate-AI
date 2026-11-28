# First Workshop clips for recursive Model 1

**Question.** Can gameplay video recover when the index and middle touch, where they move through an overlap, and how long the spin control is held?

**Starting point.** The first calibrated Pico recording yielded three usable sequential-contact clips. The new teacher has only run a forward pass.

**Decision.** Collect 50 distinct Workshop clips for visual review. Use mixed lengths of 120, 300 and 600 native frames, approximately 2, 5 and 10 seconds. A contact, a replay sequence and a recording each count differently from a clip.

**Next.** Verify moving overlaps and spin in the XR2 receiver, capture Workshop play with the existing independent timing checks, then open the native-frame reviewer.

**Link.** Known inputs on the phone → timed gameplay clips → Model 1 → proposed paths from expert videos → measured replays for the next Model 1.

## Training design

The first model includes two board fingers and the spin control. In later rounds each trained model labels more of the operator's original footage. Keep the source movie, teacher version, performer assignments where available, and whether each replay was procedural or human-derived. Train on the contacts actually delivered when the Pico replays a proposed path. An incorrect proposal can still produce a measured replay, while the question of whether it reproduces the human action remains open. Check transfer on held-out human originals and on unchanged in-game replays. Keep related versions of each original in the same split.

The target mix is about 50% random and 50% human-derived sequences. Report the resulting mix in clips and contacts as well, since one sequence can contain several contacts. The operator will specify the park counts and deck list. Cover the park and deck combinations once these are supplied.

The first five parks are The Workshop, Skateboard GB 2024, SLS 2016 Super Crown, SLS 2016 Newark and SLS 2013 Super Crown. The three SLS parks were drawn without replacement from the 11 arenas in `scripts/collection/collect_sls_xctest.py` using Python's `Random(20261129).sample`. The first 50 clips use the current Workshop deck. Its identity requires a matching reference before it can be counted against a named deck.

The laptop and rig evidence folder `M1-RECURSIVE-PILOT-20261129/` contains the separate full three-contact and two-contact schedules. Each includes five random and five human-derived sequences per recording. The two-contact plans include board-finger overlaps and board-finger-plus-spin overlaps. Only intervals supported by measured contacts and displayed frame times count toward the 50.

## Storage at the previous yield

The last sequential Workshop movie produced three usable clips. Its native movie, timing evidence and other files occupied about 266 MB, plus 344 MB of decoded training frames. At that yield 50 clips take roughly 10 GB with the training frames. Ten thousand clips take roughly 0.89 TB for originals and evidence, or 2.03 TB including the decoded frames. Actual yield, scene detail and clip length affect these numbers.

The training Mac had 153 GB available on November 29. Eight Modal volumes measured 48.35 GiB in total. Its largest volume measured 360.6 GiB in the October audit and had the same top-level entries in November, putting the estimate of storage remaining under the free allowance at 615 GiB. For larger collections, archive and verify native movies, receipts, clocks and admission labels together. Decoded training frames can be rebuilt. A 293.6 GiB historical PNG session is the largest identified candidate for cold storage. Its original needs a verified independent copy before removal. [October inventory](../history/MODAL_STORAGE_20261001.md)
