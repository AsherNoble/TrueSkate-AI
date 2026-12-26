# How V3 was trained and V4 training was prepared (9-12 December 2026)

- **Question:** how should the timed IDM grow from V2 to V3 and V4?
- **Result:** V3 trained from a widened V2; paths are read from the held-position head; the V4 training code is ready and has not been run.
- **Decision:** V4 starts from the widened V3 epoch-15 checkpoint and requires the finger file.
- **Next step:** settle labels for fast gestures before paying for V4 training ([V4-REVIEW-20261226](V4-REVIEW-20261226.md)).
- **Current state:** [SYSTEM_MAP](../SYSTEM_MAP.md). These are the journal entries written at the time; the branch merged after the journal had moved past them.

## 2026-12-12 — V4 timed teacher preparation (IDM-TIMED-V4-PREP-20261212)

- **Ran:** grew the validation-selected V3 epoch-15 teacher, implemented rotating unique training windows, shared CPU/GPU reservations and exact-bundle assembly.
- **Result:** 788,063 → 1,564,043 parameters; largest output difference 0.000379 on the fixed input check with the existing symmetry-breaking growth recipe. Synthetic CPU resume reproduced uninterrupted parameters.
- **Decision:** retain the V3 corpus, add verified V4 tranches and run one reviewed training job capped at US$25 gross.

## 2026-12-11 — Direct rig handoff completes v3 upload (IDM-TIMED-V3-RIG-HANDOFF-20261211)

- **Ran** stop mobile laptop upload at 654/677 files; reconstruct the seven missing compact recordings from their admitted native movies on the rig and compare each file hash to the final bundle.
- **Result** all hashes matched, first 624 MB uploaded in 61 s, all 677 files committed. V3 launched at 17:44 AEDT (60 epochs, patience 10, US$11 cap); same 5,455 clips and warm start.
- **Decision** use direct rig/Drive-to-Modal bulk transfers going forward; leave laptop as control/review. No collection resumed.

## 2026-12-10 — Why the timed IDM drew no finger paths (IDM-PATH-DECODE-20261210)

- **Ran** offline on v2: compared the move head with its training targets, then re-scored all validation clips and relabelled 151 s of operator footage with paths read from the held-position head instead.
- **Result** a target bug: every Pico sample's clock window (~3.3 ms) spans more than one 2 ms bin, so the move head never saw a single "moved here" example (0 identified; max probability 0.002 at true moves). The held-position head was trained on every touching bin. Decoding from it: validation track-1 contacts with the whole path within 5%: 4% → 18.5% (median worst error 0.129 → 0.089); event F1 unchanged (0.376). Footage contacts with a path: 0 → 304/374. The ×10 on/off weight is not the cause (v1 at ×1 had a worse held head).
- **Decision** `decode` reads paths from the held head (new default; tests). v3 trains unchanged; its validation now scores real paths. Paths are still coarse (median per-bin error 0.066), so position accuracy is the next model target after v3.

## 2026-12-09 — Net2Net growth step for the timed IDM (IDM-TIMED-V3-PREP)

- **Ran** built `timed_growth.py` + `scripts/idm/grow_checkpoint.py`: widen by duplicating units (outgoing weights split, group-norm statistics weighted by 1/copies), deepen with identity temporal blocks, 1% zero-mean noise to break symmetry; `--init` now takes the architecture from the checkpoint. Grew v2 offline: width 24 → 31, +1 block, 382k → 788k parameters (×2.06).
- **Result** exact without noise (≤1e-5 in tests); with noise, max logit change 2e-3 on 8 real validation windows and 0 of 91,910 on/off decisions flip. CPU train step ×1.26; estimated ~520–600 s/epoch on L4 at ~2× clips, ~US$4–8.5 for one patience-10 run.
- **Decision** v3 = one warm-started run from `v3-init.pt` once its data is packed. [Evidence](/Users/ashernoble/TrueSkate-evidence/IDM-TIMED-V3-PREP/INDEX.md)
