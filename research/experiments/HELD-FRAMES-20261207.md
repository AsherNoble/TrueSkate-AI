# Why some round-1 timing proofs were refused (HELD-FRAMES-20261207)

- **Question:** why did about one in four round-1 recordings fail their timing proof?
- **Result:** mostly because the phone's screen held a frame that the recording shows as new. A filter for those holds rescued 4 of 18; it stayed off and was never deployed.
- **Decision:** don't merge the filter. Its companion check, that both marker bookends agree with the display match, is worth reusing: it covers the first item in [V4-REVIEW-20261226](V4-REVIEW-20261226.md).
- **Next step:** if V4 collection restarts, port `check_bookend_agreement` from the archived branch. The timing code has changed since, so it can't be applied as is.
- **Code:** tag `archive/unmerged-20261226/research/held-frames` (ARCH-023). Evidence: `/Users/ashernoble/TrueSkate-evidence/HELD-FRAMES-20261207/`.

## 2026-12-07 — Bookend gate and corroborated hold filter, shadow only (HELD-FRAMES-20261207)

- **Ran** red-team found the first hold filter let 10007 through one refresh (~16.7 ms) off its own marker bookends. Added a bookend-agreement gate on every absolute path and kept the filter only where the movie corroborates (a native frame inside the held interval, no native gap there); reran all 63 round-1 proofs three ways on copies.
- **Result** all 45 admitted unchanged with the gate and with gate+filter (bookend deviation at most 1.19 ms); 05047, 05289, 05307, 10129 rescued with bound 1.26–1.57 ms; 10007 and 10144 now refused by bookends; the other 12 stay withheld. Round-1 withheld 18/63 to 14/63.
- **Decision** filter stays off (`TRUESKATE_COMPOSITOR_HOLD_FILTER`); shadow it on round-2 takes with `scripts/ops/shadow_compositor_hold_filter.py` and deploy only after review of those disagreements.

## 2026-12-07 — Why ~1 in 4 timing proofs withheld round-1 takes (HELD-FRAMES-20261207)

- **Ran** offline rerun of the rig's display-phase proof on copies of 18 withheld and controls, plus the display log's compositor events and the 11 pre-motion capture failures.
- **Result** 12/18 withheld takes contain a "double-composite" hold: the panel repeated a frame, but the compositor (which the native recorder captures) still produced two game frames. The movie shows fresh motion there, so the proof misses that anchor or "contradicts" the true phase (only 1/45 admitted has one). Counting only compositor-visible holds rescues 05047, 05289, 05307, 10129, 10007 (1.3–2.6 ms bound, same 5 ms/2% gates); admitted controls 05123/10018/10039 are unchanged. The rest: phone-side 5 s periodic stutter (fixed phase in phone uptime; Nov 30 boot), no hold at all (10020), marker-fit glitches (4).
- **Decision** propose the compositor-aware hold filter for review before deploying; capture failures: 4 were rig CPU contention (fixed 2026-12-07), 3 were menu-check false alarms, 2 board-settle/push. Evidence `/Users/ashernoble/TrueSkate-evidence/HELD-FRAMES-20261207/`.
