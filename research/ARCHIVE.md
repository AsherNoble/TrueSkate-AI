# Permanent research archive directory

Append only. Never rewrite existing bytes or reorder entries. Append corrections referencing the original ID. Tags are readable names; full commit-pinned links identify exact source.

To restore a whole historical environment without modifying the active checkout: `git fetch origin --tags`, then `git worktree add --detach /absolute/new/recovery-directory <full-commit-sha>`. Old dependency/tool versions may need reconstruction; preserved source is not a promise that external services still run.

## ARCH-001 — Historical research journals and handovers

- Description: Original journals, experiment queue, interim plans and analyses. Current status and protocols have moved into maintained research documents.
- Commit: `946639a737884b74fc1602d1ec5365730e5cae36`
- Tag: `archive/research-pre-cleanup`
- Paths: [experiments](https://github.com/AsherNoble/TrueSkate-AI/tree/946639a737884b74fc1602d1ec5365730e5cae36/experiments/); follow the repository tree at this SHA for related paths.
- Recovery: `git worktree add --detach /absolute/new/arch-001 946639a737884b74fc1602d1ec5365730e5cae36`
- Artifacts: Historical logs and checkpoint locations are recorded in the original journals; ignored/cloud artifacts are not contained in this tag.

## ARCH-002 — Retired PPO and CMA-ES systems

- Description: Optimisers, reward evaluation and orchestration. Related curricula/, configs/overnight/, deploy/ and original training scripts are in the same tree. Shared gestures/device code was extracted into sim; useful recipe outputs remain in trick_libraries/.
- Commit: `946639a737884b74fc1602d1ec5365730e5cae36`
- Tag: `archive/research-pre-cleanup`
- Paths: [src/trueskate_ai/rl](https://github.com/AsherNoble/TrueSkate-AI/tree/946639a737884b74fc1602d1ec5365730e5cae36/src/trueskate_ai/rl/); follow the repository tree at this SHA for related paths.
- Recovery: `git worktree add --detach /absolute/new/arch-002 946639a737884b74fc1602d1ec5365730e5cae36`
- Artifacts: Tracked logs/runs and trick_libraries are in this snapshot. Untracked training outputs remain on their original machines.

## ARCH-003 — Retired DAL capture and exploratory notebook artifacts

- Description: Historical notebook artefacts, demo images and outputs. Dead DAL implementation is src/trueskate_ai/vision/dal_capture.py, with scripts/data/collect_sls_traces.py, scripts/view_device.py and tools/enable_dal.c in this same snapshot.
- Commit: `946639a737884b74fc1602d1ec5365730e5cae36`
- Tag: `archive/research-pre-cleanup`
- Paths: [notebooks](https://github.com/AsherNoble/TrueSkate-AI/tree/946639a737884b74fc1602d1ec5365730e5cae36/notebooks/); follow the repository tree at this SHA for related paths.
- Recovery: `git worktree add --detach /absolute/new/arch-003 946639a737884b74fc1602d1ec5365730e5cae36`
- Artifacts: Ignored notebooks/models checkpoints remain external; retained spin reference images stay in the active tree.

## ARCH-004 — Training-server source and deployed configuration

- Description: Full rig committed history plus copied modified/untracked source, historical backups and installed user launchd files. scripts/rig_collect.sh and all rig source are in this same tree. See RIG_RECONCILIATION.md for dispositions.
- Commit: `567d0929155494a4905e27f741b2972daf983ec7`
- Tag: `archive/rig-working-20260908`
- Paths: [preservation/deployed-launchagents](https://github.com/AsherNoble/TrueSkate-AI/tree/567d0929155494a4905e27f741b2972daf983ec7/preservation/deployed-launchagents/); follow the repository tree at this SHA for related paths.
- Recovery: `git worktree add --detach /absolute/new/arch-004 567d0929155494a4905e27f741b2972daf983ec7`
- Artifacts: Rig data/, logs/, .env and root daemon remain on training-server. .env and runtime artifacts were intentionally excluded. Cloud volume existence/backups not verified.

## ARCH-005 — Main before behavioural cloning promotion

- Description: Previous authoritative development line, preserved before the normal BC merge.
- Commit: `cb491fc6405c5022700274f5852837aa41106b97`
- Tag: `pre-bc-main`
- Paths: [src](https://github.com/AsherNoble/TrueSkate-AI/tree/cb491fc6405c5022700274f5852837aa41106b97/src/); follow the repository tree at this SHA for related paths.
- Recovery: `git worktree add --detach /absolute/new/arch-005 cb491fc6405c5022700274f5852837aa41106b97`
- Artifacts: Only committed artifacts are preserved; machine-local datasets/checkpoints are independent.

## ARCH-006 — Retired autonomous collection fixer

- Description: Laptop watchdog that launched a Claude recovery agent when collection appeared stale, its agent prompt, and its launchd template. Retired at the operator's request; stopped collection is intentional, not an incident to repair automatically.
- Commit: `8ff3720a1bfc9873b501459ad97c26dce243cf22`
- Tag: `archive/autofixer-20260909`
- Paths: [scripts/ops/xr_watchdog_spawn_claude.sh](https://github.com/AsherNoble/TrueSkate-AI/blob/8ff3720a1bfc9873b501459ad97c26dce243cf22/scripts/ops/xr_watchdog_spawn_claude.sh), `scripts/ops/xr_fix_agent_prompt.md`, `scripts/ops/com.trueskate.xrwatchdog.plist` in the same tree.
- Recovery: `git worktree add --detach /absolute/new/arch-006 8ff3720a1bfc9873b501459ad97c26dce243cf22`; do not reinstall or enable the fixer without new explicit authorization.
- Artifacts: Existing logs remain at `/Users/ashernoble/.claude/xr_watchdog.log`; the exact installed plist was moved to the laptop repository's ignored `tmp/com.trueskate.xrwatchdog.retired-20260909.plist`. Neither is a corpus backup.

## ARCH-007 — Research journal entries before 2026-09-12

- Description: The complete research journal (32 dated entries) before it was trimmed to its 30-entry cap. The removed entries are 2026-09-04 (Model 1 evaluation and scaling protocol), 2026-09-08 (BC reconciliation and repository reorganisation) and 2026-09-09 (unintended collection autostart retired).
- Commit: `2cf396f19d7f35560bac8768bb09b0c9efe3a2f5`
- Tag: `archive/journal-20261001`
- Paths: [research/JOURNAL.md](https://github.com/AsherNoble/TrueSkate-AI/blob/2cf396f19d7f35560bac8768bb09b0c9efe3a2f5/research/JOURNAL.md)
- Recovery: `git show 2cf396f19d7f35560bac8768bb09b0c9efe3a2f5esearch/JOURNAL.md`
- Artifacts: None beyond the journal text; the entries link to experiment records that remain in the active tree.


## ARCH-008 — Complete journal before the linear duration audit entry

- Description: The complete 30-entry journal before adding the 2026-10-03 blinded linear duration × length audit. The removed 2026-09-12 human onset timing audit entry remains preserved here and in its experiment record.
- Commit: `ac74a7fe887bb98a791af6fb2d95b488f31f44f9`
- Tag: `archive/journal-before-linear-audit-20261003` (remote tag verified before trimming).
- Paths: [research/JOURNAL.md](https://github.com/AsherNoble/TrueSkate-AI/blob/ac74a7fe887bb98a791af6fb2d95b488f31f44f9/research/JOURNAL.md)
- Recovery: `git show ac74a7fe887bb98a791af6fb2d95b488f31f44f9:research/JOURNAL.md`
- Artifacts: The tag preserves journal text, not ignored recordings. The removed entry's evidence remains in `research/experiments/M1-TIMING-20260912.md` and `research/evidence/M1-TIMING-20260912/`.

## ARCH-009 — Correction to ARCH-007 recovery command

- Description: ARCH-007 remains byte-for-byte unchanged. Its recovery command omitted the colon and the first character of research; use the corrected command below. The curved audit original ARCH-009 independently records the same correction.
- Commit: `2cf396f19d7f35560bac8768bb09b0c9efe3a2f5`
- Tag: `archive/journal-20261001`
- Paths: [journal](https://github.com/AsherNoble/TrueSkate-AI/blob/2cf396f19d7f35560bac8768bb09b0c9efe3a2f5/research/JOURNAL.md)
- Recovery: `git show 2cf396f19d7f35560bac8768bb09b0c9efe3a2f5:research/JOURNAL.md`
- Artifacts: Journal text only.

## ARCH-010 — Integration index for docs/linear-length-audit-journal

- Description: Original feature tip preserved and GitHub-verified before consolidation; original worktree: /private/tmp/trueskate-audit-journal. Original archive IDs remain unchanged under this tag.
- Commit: `781afa22beaf3007a4302d8d951b8375ab80f301`
- Tag: `archive/worktree-20261005/docs/linear-length-audit-journal`
- Paths: [original archive](https://github.com/AsherNoble/TrueSkate-AI/blob/781afa22beaf3007a4302d8d951b8375ab80f301/research/ARCHIVE.md), [source tree](https://github.com/AsherNoble/TrueSkate-AI/tree/781afa22beaf3007a4302d8d951b8375ab80f301/research/) 
- Recovery: `git worktree add --detach /absolute/new/arch-10 781afa22beaf3007a4302d8d951b8375ab80f301`
- Artifacts: 0 ignored regular files (0 bytes) verified under `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/trueskate-audit-journal`. Full original paths, sizes, SHA-256 and symlink targets: `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/manifest.json`. Caches and environments excluded; root `.venv` retained. External/rig artifacts retain original locations in experiment records and are not backed up by Git.

## ARCH-011 — Integration index for research/curved-execution-audit

- Description: Original feature tip preserved and GitHub-verified before consolidation; original worktree: /private/tmp/trueskate-curved-audit. Original ARCH-008 means the conjoined-gesture journal, and ARCH-009 is its ARCH-007 recovery correction; these are qualified by this tag and are distinct from main IDs.
- Commit: `ecac1ddccf328f8efcdf9cce8147693ac0f67870`
- Tag: `archive/worktree-20261005/research/curved-execution-audit`
- Paths: [original archive](https://github.com/AsherNoble/TrueSkate-AI/blob/ecac1ddccf328f8efcdf9cce8147693ac0f67870/research/ARCHIVE.md), [source tree](https://github.com/AsherNoble/TrueSkate-AI/tree/ecac1ddccf328f8efcdf9cce8147693ac0f67870/research/) 
- Recovery: `git worktree add --detach /absolute/new/arch-11 ecac1ddccf328f8efcdf9cce8147693ac0f67870`
- Artifacts: 9 ignored regular files (12717392 bytes) verified under `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/trueskate-curved-audit`. Full original paths, sizes, SHA-256 and symlink targets: `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/manifest.json`. Caches and environments excluded; root `.venv` retained. External/rig artifacts retain original locations in experiment records and are not backed up by Git.

## ARCH-012 — Integration index for research/curved-gestures

- Description: Original feature tip preserved and GitHub-verified before consolidation; original worktree: /Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/curved-gestures-worktree. Original ARCH-008 means the pre-curve journal, distinct from main ARCH-008.
- Commit: `3f6709ebeeee42d3acbae0a732b87eec1580382e`
- Tag: `archive/worktree-20261005/research/curved-gestures`
- Paths: [original archive](https://github.com/AsherNoble/TrueSkate-AI/blob/3f6709ebeeee42d3acbae0a732b87eec1580382e/research/ARCHIVE.md), [source tree](https://github.com/AsherNoble/TrueSkate-AI/tree/3f6709ebeeee42d3acbae0a732b87eec1580382e/research/) 
- Recovery: `git worktree add --detach /absolute/new/arch-12 3f6709ebeeee42d3acbae0a732b87eec1580382e`
- Artifacts: 12657 ignored regular files (4438079324 bytes) verified under `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/curved-gestures-worktree`. Full original paths, sizes, SHA-256 and symlink targets: `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/manifest.json`. Caches and environments excluded; root `.venv` retained. External/rig artifacts retain original locations in experiment records and are not backed up by Git.

## ARCH-013 — Integration index for research/hid-pointer

- Description: Original feature tip preserved and GitHub-verified before consolidation; original worktree: /Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/hid-pointer-worktree. Original archive IDs remain unchanged under this tag.
- Commit: `dd27a22cef9135f3458f58a5fc841c2e1dd48e4e`
- Tag: `archive/worktree-20261005/research/hid-pointer`
- Paths: [original archive](https://github.com/AsherNoble/TrueSkate-AI/blob/dd27a22cef9135f3458f58a5fc841c2e1dd48e4e/research/ARCHIVE.md), [source tree](https://github.com/AsherNoble/TrueSkate-AI/tree/dd27a22cef9135f3458f58a5fc841c2e1dd48e4e/research/) 
- Recovery: `git worktree add --detach /absolute/new/arch-13 dd27a22cef9135f3458f58a5fc841c2e1dd48e4e`
- Artifacts: 0 ignored regular files (0 bytes) verified under `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/hid-pointer-worktree`. Full original paths, sizes, SHA-256 and symlink targets: `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/manifest.json`. Caches and environments excluded; root `.venv` retained. External/rig artifacts retain original locations in experiment records and are not backed up by Git.

## ARCH-014 — Integration index for research/hid-review-20261004

- Description: Original feature tip preserved and GitHub-verified before consolidation; original worktree: /Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/hid-review-worktree. Original archive IDs remain unchanged under this tag.
- Commit: `3ccf8bd028320fe60aa30d1f924520734eccb816`
- Tag: `archive/worktree-20261005/research/hid-review-20261004`
- Paths: [original archive](https://github.com/AsherNoble/TrueSkate-AI/blob/3ccf8bd028320fe60aa30d1f924520734eccb816/research/ARCHIVE.md), [source tree](https://github.com/AsherNoble/TrueSkate-AI/tree/3ccf8bd028320fe60aa30d1f924520734eccb816/research/) 
- Recovery: `git worktree add --detach /absolute/new/arch-14 3ccf8bd028320fe60aa30d1f924520734eccb816`
- Artifacts: 0 ignored regular files (0 bytes) verified under `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/hid-review-worktree`. Full original paths, sizes, SHA-256 and symlink targets: `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/manifest.json`. Caches and environments excluded; root `.venv` retained. External/rig artifacts retain original locations in experiment records and are not backed up by Git.

## ARCH-015 — Integration index for research/linear-drag-speed-sweep

- Description: Original feature tip preserved and GitHub-verified before consolidation; original worktree: No active worktree. Original ARCH-008 means the pre-curve journal, distinct from main ARCH-008.
- Commit: `c5720aefcc7ad21e7a1f23fb42637781f18fca4c`
- Tag: `archive/worktree-20261005/research/linear-drag-speed-sweep`
- Paths: [original archive](https://github.com/AsherNoble/TrueSkate-AI/blob/c5720aefcc7ad21e7a1f23fb42637781f18fca4c/research/ARCHIVE.md), [source tree](https://github.com/AsherNoble/TrueSkate-AI/tree/c5720aefcc7ad21e7a1f23fb42637781f18fca4c/research/) 
- Recovery: `git worktree add --detach /absolute/new/arch-15 c5720aefcc7ad21e7a1f23fb42637781f18fca4c`
- Artifacts: 0 ignored regular files (0 bytes) verified under `Inherited artifacts retained with linear-speed-worktree`. Full original paths, sizes, SHA-256 and symlink targets: `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/manifest.json`. Caches and environments excluded; root `.venv` retained. External/rig artifacts retain original locations in experiment records and are not backed up by Git.

## ARCH-016 — Integration index for research/linear-length-blind-sweep

- Description: Original feature tip preserved and GitHub-verified before consolidation; original worktree: /Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/linear-speed-worktree. Original ARCH-008 means the pre-curve journal, distinct from main ARCH-008.
- Commit: `f90a75fe63f0f13f9eb3ea868dcc808a8c11835d`
- Tag: `archive/worktree-20261005/research/linear-length-blind-sweep`
- Paths: [original archive](https://github.com/AsherNoble/TrueSkate-AI/blob/f90a75fe63f0f13f9eb3ea868dcc808a8c11835d/research/ARCHIVE.md), [source tree](https://github.com/AsherNoble/TrueSkate-AI/tree/f90a75fe63f0f13f9eb3ea868dcc808a8c11835d/research/) 
- Recovery: `git worktree add --detach /absolute/new/arch-16 f90a75fe63f0f13f9eb3ea868dcc808a8c11835d`
- Artifacts: 51 ignored regular files (254236065 bytes) verified under `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/linear-speed-worktree`. Full original paths, sizes, SHA-256 and symlink targets: `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/manifest.json`. Caches and environments excluded; root `.venv` retained. External/rig artifacts retain original locations in experiment records and are not backed up by Git.

## ARCH-017 — Integration index for research/xr-jailbreak-20261004

- Description: Original feature tip preserved and GitHub-verified before consolidation; original worktree: /Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/xr-jailbreak-worktree. Original archive IDs remain unchanged under this tag.
- Commit: `3ccf8bd028320fe60aa30d1f924520734eccb816`
- Tag: `archive/worktree-20261005/research/xr-jailbreak-20261004`
- Paths: [original archive](https://github.com/AsherNoble/TrueSkate-AI/blob/3ccf8bd028320fe60aa30d1f924520734eccb816/research/ARCHIVE.md), [source tree](https://github.com/AsherNoble/TrueSkate-AI/tree/3ccf8bd028320fe60aa30d1f924520734eccb816/research/) 
- Recovery: `git worktree add --detach /absolute/new/arch-17 3ccf8bd028320fe60aa30d1f924520734eccb816`
- Artifacts: 0 ignored regular files (0 bytes) verified under `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/xr-jailbreak-worktree`. Full original paths, sizes, SHA-256 and symlink targets: `/Users/ashernoble/Projects/Robotics & hardware/TrueSkate-AI/tmp/worktree-retention-20261005/manifest.json`. Caches and environments excluded; root `.venv` retained. External/rig artifacts retain original locations in experiment records and are not backed up by Git.

## ARCH-018 — Complete combined journal before consolidation trimming

- Description: Deduplicated complete 33-entry journal from all original branches and main, corrected RT-12 wording included, before the 30-entry cap. Removed dated entries: 2026-09-17, 2026-09-13 and 2026-09-12; their experiment records remain preserved.
- Commit: `b5aeca352e8000eb15899937cb63f521c9723f60`
- Tag: `archive/journal-combined-20261005` (peeled GitHub ref verified before trimming).
- Paths: [complete journal](https://github.com/AsherNoble/TrueSkate-AI/blob/b5aeca352e8000eb15899937cb63f521c9723f60/research/JOURNAL.md)
- Recovery: `git show b5aeca352e8000eb15899937cb63f521c9723f60:research/JOURNAL.md`
- Artifacts: Journal text only; ignored retention and external research artifacts are indexed separately in ARCH-010 through ARCH-017.

## ARCH-019 — Complete journal before the M1-COLAB-20261006 entry

- Description: Complete 30-entry journal before adding the 2026-10-13 M1-COLAB-20261006 entry under the 30-entry cap. Removed dated entry: 2026-09-18 (replacement linear corpus started on XR2).
- Commit: `5ff12564d6fc50d92686d553867bef85924197af`
- Tag: `archive/journal-20261013` (peeled GitHub ref verified before trimming).
- Paths: [complete journal](https://github.com/AsherNoble/TrueSkate-AI/blob/5ff12564d6fc50d92686d553867bef85924197af/research/JOURNAL.md)
- Recovery: `git show 5ff12564d6fc50d92686d553867bef85924197af:research/JOURNAL.md`
- Artifacts: Journal text only.

## ARCH-020 — Correction to ARCH-004, ARCH-006 and ARCH-010 to ARCH-017 locations

- Description: Those entries remain byte-for-byte unchanged. On 2026-10-14 the laptop `tmp/` tidy moved the ignored artifacts they cite, unchanged, into the evidence folder `/Users/ashernoble/TrueSkate-evidence/from-tmp-20261014/`: `tmp/worktree-retention-20261005/` (ARCH-010 to ARCH-017; its `manifest.json` still matches the SHA-256 recorded in `worktree-integration-20261005.json`) and `tmp/com.trueskate.xrwatchdog.retired-20260909.plist` (ARCH-006). `/Users/ashernoble/TrueSkate-evidence/INDEX.md` maps each old path to its new one. ARCH-004's `RIG_RECONCILIATION.md` and the other one-off rig, storage and integration notes moved from `research/` to `research/history/`.
- Commit: `c905d19b57f5e1d4b010db128aaed12c2dbdf0a3`
- Tag: None; the commit is on `main`, which is never rewritten.
- Paths: [RIG_RECONCILIATION.md before the move](https://github.com/AsherNoble/TrueSkate-AI/blob/c905d19b57f5e1d4b010db128aaed12c2dbdf0a3/research/RIG_RECONCILIATION.md), [integration note before the move](https://github.com/AsherNoble/TrueSkate-AI/blob/c905d19b57f5e1d4b010db128aaed12c2dbdf0a3/research/RESEARCH_INTEGRATION_20261005.md)
- Recovery: Notes: `research/history/` on `main`, or `git show c905d19b57f5e1d4b010db128aaed12c2dbdf0a3:research/RIG_RECONCILIATION.md`. Artifacts: read in place at the new paths.
- Artifacts: `/Users/ashernoble/TrueSkate-evidence/from-tmp-20261014/worktree-retention-20261005/` (4.4 GB) and `/Users/ashernoble/TrueSkate-evidence/from-tmp-20261014/com.trueskate.xrwatchdog.retired-20260909.plist`, laptop only. Neither is a corpus backup.

## ARCH-021 — Retired one-off experiment scripts

- Description: 47 one-off analysis, probe and viewer scripts from `scripts/inspect/` and the 9 tests that covered only them. They served finished experiments whose results are recorded: multi-touch and die-five calibration probes (M1-MULTITAP*, M1-DIE5-*, M1-MULTIANCHOR, M1-SETTLE), onset and timing validation (M1-TIMING, M1-ONSET-VALIDATION, M1-SCREEN-DRAFT, M1-TIMING-GATE), corpus-audit selection and scoring (M1-CORPUS-AUDIT), Model 1 failure analysis (M1-DIAG), control-contamination and hitbox probes, the WDA preparation probe (CURVE-AUDIT) and pre-BC tools (spin checks, OCR wrappers, the CMA-ES heartbeat, the SLS corpus browser). Nothing on `main`, the open branches, WORKFLOWS, DEPLOYMENT or an installed launchd job used them. Record links to them now point at this commit.
- Commit: `c905d19b57f5e1d4b010db128aaed12c2dbdf0a3`
- Tag: `archive/retired-oneoffs-20261015`
- Paths: [scripts/inspect](https://github.com/AsherNoble/TrueSkate-AI/tree/c905d19b57f5e1d4b010db128aaed12c2dbdf0a3/scripts/inspect/) and [tests](https://github.com/AsherNoble/TrueSkate-AI/tree/c905d19b57f5e1d4b010db128aaed12c2dbdf0a3/tests/) at this commit. Retired from `scripts/inspect/`: analyze_die_five_candidates.py, analyze_die_five_compare.py, analyze_die_five_feasibility.py, analyze_five_touch_probe.py, analyze_validation_failures.py, build_die_five_label_viewer.py, build_end_miss_viewer.py, build_linear_corpus_audit_viewer.py, build_linear_onset_validation_viewer.py, calibrate_spin_button.py, calibration_clip_screen.py, calibration_fit_prevalence.py, compare_timing_anchors.py, compare_trace_onset_detectors.py, diagnose_linear_orange_trace.py, die_five_label_viewer.html, die_five_post_reset_motion.py, die_five_taps_viewer.html, map_control_hitboxes.py, probe_control_contamination.py, probe_eight_simultaneous_taps.py, probe_five_simultaneous_taps.py, probe_four_simultaneous_taps.py, probe_grid_simultaneous_taps.py, probe_simultaneous_taps.py, probe_wda_preparation.py, render_linear_failures.py, review_modal_corpus.py, run_trick_info_reader.py, score_corpus_audit.py, score_die_five_compare.py, score_midband_onset_validation.py, score_multianchor_against_labels.py, select_corpus_audit.py, select_midband_onset_validation.py, settle_threshold_calibration.py, simultaneous_eight_taps_viewer.html, simultaneous_four_taps_viewer.html, simultaneous_grid_taps_viewer.html, simultaneous_taps_viewer.html, test_trick_info_reader_on_random_frames.py, test_trick_info_reader_on_single_frame.py, timing_gate_corpus_check.py, trace_onset_detector.py, verify_spin_on_device.py, vision_heartbeat.py, watch_ocr.py. Retired from `tests/`: test_control_contamination_probe.py, test_probe_simultaneous_taps.py, test_score_corpus_audit.py, test_score_die_five_compare.py, test_score_midband_onset_validation.py, test_score_multianchor_against_labels.py, test_timing_anchor_comparison.py, test_timing_gate_corpus_check.py, test_trace_onset_detector.py.
- Recovery: `git show archive/retired-oneoffs-20261015:scripts/inspect/<name>`, or `git worktree add --detach /absolute/new/arch-021 c905d19b57f5e1d4b010db128aaed12c2dbdf0a3`
- Artifacts: None; each experiment's outputs remain where its record says.

## ARCH-022 — Correction to ARCH-003: spin reference images deleted

- Description: ARCH-003 remains byte-for-byte unchanged, but its note that the retained spin reference images stay in the active tree is no longer true. The six operator reference frames (`Spin Active 1-3.jpg`, `Spin Inactive 1-3.jpg`) in `notebooks/reference/spin_activation_reference_frames/` were deleted at the operator's request, and the whole `notebooks/` directory is now gitignored. No code, test or document on `main` or the open branches used them.
- Commit: `47c21977ded13740fd5a92467ac48226086ca3ce`
- Tag: None; the commit is on `main`, which is never rewritten.
- Paths: [spin reference frames](https://github.com/AsherNoble/TrueSkate-AI/tree/47c21977ded13740fd5a92467ac48226086ca3ce/notebooks/reference/spin_activation_reference_frames/)
- Recovery: `git checkout 47c21977ded13740fd5a92467ac48226086ca3ce -- notebooks/reference/spin_activation_reference_frames`
- Artifacts: None; the images exist only in Git history.

## ARCH-023 — Held-frame filter for display timing proofs

- Description: Unmerged branch `research/held-frames` (2026-12-07): a filter that ignores screen holds the recorder saw as new frames, a check that both marker bookends agree with the display match, tests and a shadow comparison script. The filter stayed off and was never deployed. Results and what to reuse: [HELD-FRAMES-20261207](experiments/HELD-FRAMES-20261207.md).
- Commit: `d02f8500e6b2b0de8d07d7fada83a5a7b5e3d036`
- Tag: `archive/unmerged-20261226/research/held-frames`
- Paths: [branch files](https://github.com/AsherNoble/TrueSkate-AI/tree/d02f8500e6b2b0de8d07d7fada83a5a7b5e3d036/): `scripts/ops/shadow_compositor_hold_filter.py`, `scripts/ops/xr2_timed_paths/frame_witness/cadence.py`, `tests/test_xr2_game_cadence.py`
- Recovery: `git worktree add --detach /absolute/new/arch-023 d02f8500e6b2b0de8d07d7fada83a5a7b5e3d036`
- Artifacts: `/Users/ashernoble/TrueSkate-evidence/HELD-FRAMES-20261207/`, laptop only.

## ARCH-024 — Open Skate Workshop transfer pilot

- Description: Unmerged branch `research/open-skate-xr2-transfer-20261014` (14-15 October 2026): an exporter, attempt converter, bounded XR2 runner and synthetic pretraining for testing whether Open Skate simulation helps the old linear Model 1. It targets the linear model and the `model1` layout, both since replaced, so it was not ported. The aligned-clip exporter did reach `main` (#66). The tag holds the branch as one commit, including edits that had never been saved to Git. Its provisional manifest is left out because it exceeds the 2,000-line limit.
- Commit: `10ffbb058abc1b4316e66da61174f1f96b0bf849`
- Tag: `archive/unmerged-20261226/research/open-skate-xr2-transfer-20261014`
- Paths: [branch files](https://github.com/AsherNoble/TrueSkate-AI/tree/10ffbb058abc1b4316e66da61174f1f96b0bf849/): `docs/OPEN_SKATE_TRANSFER.md`, `docs/WORKSHOP_CONFIRMATORY_EXPORT.md`, `scripts/collection/run_workshop_transfer_pilot.py`, `scripts/model1/`, `src/trueskate_ai/data/workshop_*.py`, `src/trueskate_ai/research/workshop_transfer_*.py` and their tests
- Recovery: `git worktree add --detach /absolute/new/arch-024 10ffbb058abc1b4316e66da61174f1f96b0bf849`
- Artifacts: `/Users/ashernoble/TrueSkate-evidence/branch-archive-20261226/` holds the nine original commits as a Git bundle and the provisional manifest, laptop only.
