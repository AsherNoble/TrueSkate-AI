# Supported and experimental workflows

Run commands from the repository root with `.venv` active. Pass data/checkpoint
paths explicitly. Do not run training against historical held-out sets merely
to test a refactor. `--help` on each entrypoint describes its existing flags.

| Workflow | Status | Entrypoint |
|---|---|---|
| XCTest mixed/hold/linear collection | Supported; linear is current | `scripts/collection/collect_sls_xctest.py` |
| Offline segment alignment | Supported | `scripts/collection/align_xctest_traces.py` |
| MJPEG self-labelled capture | Experimental | `scripts/collection/collect_self_labeled_traces.py` |
| Linear training | Current | `scripts/idm/train_basic_linear_regressor.py` |
| Curved collection, qualification and training | Implemented; live qualification pending | `scripts/collection/curved_idm.py`, `scripts/idm/train_curved_idm.py` ([operations](CURVED_IDM.md)) |
| Hold training | Experimental | `scripts/idm/train_basic_hold_regressor.py` |
| Per-frame heatmap training | Experimental | `scripts/idm/train_trace_extractor.py` |
| Recurrent temporal training | Experimental | `scripts/idm/train_temporal_trace_extractor.py` |
| Expert clip labelling | Experimental | `scripts/policy/build_bc_clips.py` |
| Sequence-policy training | Unfinished research | `scripts/policy/train_sequence_model.py` |
| Device policy replay | Experimental; controls phone | `scripts/policy/run_sequence_policy.py` |
| Private XR menu control | Standalone; session discovery required | `scripts/control/serve.py` ([guide](XR_CONTROL.md)) |
| Kickflip repeatability | Bounded diagnostic; operator review before 20 repeats | `scripts/collection/probe_kickflip_repeatability.py` ([procedure](../research/experiments/KICKFLIP-REPEATABILITY-20261009.md)) |
| Kickflip position tolerance | Explore diagnostic; 40 jittered attempts on XR1, operator verdicts | `scripts/collection/probe_kickflip_tolerance.py` (`prepare`, `run` on the rig, then `admit`, `review`, `verdicts`, `report` on the laptop) |
| Trick-speed batch (XR1, Workshop) | Explore; each rig run needs operator authorization | `scripts/collection/trick_speed_batch.py` ([protocol](../research/protocols/trick_speed_batch.md)) |
| Admitted timed-episode spot check (native frames, OK/Fault/Unsure) | Laptop; copy capture folders first (`admitted-bundle/frames.npy` optional) | `python -m trueskate_ai.idm.timed_review <captures…> --out <run> --count 50 [--seed N]` (`--seed` picks uniformly across all captures given) |
| Trick IDM MVP v0 (1–4 fast gestures per clip) | Explore; each Modal run needs an approved budget | `scripts/idm/train_trick_modal.py` (freeze, pack, upload, train, test once) |
| Corpus preview/progress | Supported | `scripts/train_dashboard.py` |
| Pi/Pico UART inventory | Read-only preparation; no port opens/settings changes | `scripts/ops/pico_pi_preflight.py` ([bench guide](PI_PICO_BENCH.md)) |

## Archive completed synthetic IDM recordings to Google Drive

Drive is the long-term synthetic corpus, the rig holds a bounded working set,
and Modal holds the current training bundle. Expert demos are a separate
repository on the laptop and are **never** eligible for this offloader. Do not
mount Drive over the capture directory. Do not run `rclone sync`, `move`,
`delete` or `purge` against the archive.

Use `rclone` v1.76.1 or compatible with the dedicated `drive.file` OAuth remote
`trueskate-drive-personal:`. Its Personal-mode client is account-only and
avoids the seven-day External Testing expiry; the prior `trueskate-drive:`
pilot is separate and disposable. Keep the config private (mode 0600) and
outside Git; no account-wide OAuth grants, public sharing, or refresh token
in Modal. Reconnect the same dedicated client if authorization fails (do not
create a new client over the existing archive). The CLI defaults to
`trueskate-drive-personal:TrueSkate-AI-Archive/synthetic-idm`; set
`TRUESKATE_ARCHIVE_REMOTE` to another compatible rclone remote only if it
exposes SHA-256 in its listings. The operator accepts single-copy synthetic
storage; OAuth scoping and transport hashes do not protect against provider-
wide deletion or loss. Expert originals remain on the laptop.

Run from a session worktree with the main checkout's Python and
`PYTHONPATH=src:scripts/ops`. Define `EVIDENCE_ROOT`, `ROUND`, `RID`, `PYTHON`
and, on the rig, the exact own booking/busy-marker text `LEASE_OWNER`. A rig
transfer/restore/deep verification needs its own exclusive booking; the CLI
refuses another owner's busy marker and stops a running copy if the lease is
lost. Do not upload during active capture, decode or a competing training
upload. No collection scheduling, recorder changes or service deployment are
implicit in these commands.

```bash
# One explicitly closed, independently admitted recording. No data deleted.
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_archive.py \
  --rig-lease-owner "$LEASE_OWNER" archive-recording --root "$EVIDENCE_ROOT" \
  --campaign-manifest "$ROUND/manifest-03.json" --campaign-root "$ROUND/captures" \
  --recording-id "$RID" --closed-campaign
```

Omit the lease argument on the laptop. The remote key is
`recordings/<round-name>/<recording-id>`. The index lists each relative path,
size and SHA-256, including the complete capture folder, its exact admitted
bundle, closed ledger, source plan, and external receiver, qualification and
linked deferred raw proof inputs. A failed or interrupted upload has **no
commit marker**. Re-run the same command to resume without overwriting any
differing archive content. Shared diagnostic dependencies are copied with the
recording for portable full restore; they are not evicted from their original
local shared locations. Their raw files may be deduplicated in a later version.

For a bounded batch use `archive-campaign` with the same root/manifest/campaign
arguments, `--closed-campaign --limit N --max-seconds SEC` (no recording id).
`--plan` lists the admitted recording ids without transfer; `--start-after RID`
continues after the last successful printed receipt. Save the receipts
(archive key and `index_sha256`) in the laptop's private evidence directory,
outside Drive: they are tiny and serve as independent integrity references
even if the cloud index is changed. Always pass that recorded index digest
when restoring or planning eviction. This is copy-only: no implicit eviction.
The source ledger must be settled with no pending exports.

Add `--lossless-packs` to `archive-recording` to group original files into
standard ZIPs. Each file of at least 8 MiB has its own pack. Smaller media and
metadata go in separate packs, so a label audit can skip the movies and frame
arrays. Videos retain their original encoding. The uploader reads back every
decompressed member and compares its SHA-256 with the source, checks each
uploaded pack against Drive's SHA-256, then publishes the index. The receipt
reports original bytes and stored pack bytes separately. A retry of an already
committed recording retains its original layout.

Use the same `inspect`, `restore` and `verify-recording` commands for either
layout. Restore downloads only the packs needed for the selected members,
checks their hashes and extracts only the requested paths. For a packed
recording, use these commands in place of constructing a direct `files/` URL.
Assembled timed bundles keep their existing layout for direct Modal staging.

The optional `--pack-receipts` directory lets the worker copy one identical
large ZIP from an earlier recording inside Drive while uploading the new
packs. It checks the saved index against its independent receipt before reuse
and checks the destination ZIPs against the newly built local packs. Each
recording remains self-contained. A missing reference can be uploaded from
the rig. Count repeated proof separately when measuring new source content.

The bulk rig worker can upload up to four closed recordings at once under one
rig booking. It first establishes the shared campaign folder with a verified
recording. Each concurrent upload has its own destination, source checks,
Drive SHA-256 comparison, index and receipt. The coordinator in
`scripts/ops/drive_queue.py` stops starting copies after an error and waits for
active children before releasing the rig. The deployed worker retries unfinished
recordings individually and switches to one at a time after a transfer error.
A rig pause also stops active copies and leaves originals in place.
For packed uploads the worker limits each recording to four transfers with
16 MiB chunks. An OS memory warning interrupts the larger group and caps
later groups at two. The independent index readback still uses the ordinary
Drive path when the uploader uses a verified folder ID to shorten lookups.

For ongoing collection, use a separate closed campaign for each storage
handoff. The collector finishes the native/label workers, settles the ledger
with no pending exports, and releases its booking. Supply the exact admitted
IDs and a unique tranche name. Do not add more recordings to this manifest or
edit its ledger after enqueue. The storage queue freezes both file digests and
refuses a changed source, incomplete ID list or conflicting handoff.

```bash
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_tranche_queue.py \
  --queue "$PRIVATE_QUEUE_DIR" enqueue --root "$EVIDENCE_ROOT" \
  --campaign-manifest "$MANIFEST" --campaign-root "$CAPTURES" \
  --tranche "$TRANCHE" --closed-campaign \
  --bundle-root "$COMPACT" --bundle-digest "$BUNDLE_SHA" \
  --recording-id "$FIRST_ADMITTED_ID" --recording-id "$SECOND_ADMITTED_ID"
# After acquiring the separate archive booking:
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_tranche_queue.py \
  --queue "$PRIVATE_QUEUE_DIR" drain --rig-lease-owner "$LEASE_OWNER" \
  --limit 12 --max-seconds 1800 --width 2
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_tranche_queue.py \
  --queue "$PRIVATE_QUEUE_DIR" status
```

Repeat `--recording-id` for all admitted takes. For a training tranche, pass
the immutable recut or compact training bundle and its ordinary `load_bundle`
digest. The queue matches each included row's label and native-video identity
to its admitted take. Each tranche has its own
private queue directory and Drive destination. Drain always uses lossless
packs and commits a local `.index` followed by a `.json` receipt for each
verified take. The next drain continues only pending takes; an interrupted
copy can be retried with the same key. Once the recordings are committed,
drain publishes the exact training bundle at `bundles/<bundle_digest>` in the
flat layout used by direct Modal staging, and saves `training-bundle.index`
and `training-bundle-receipt.json`. `complete: true` confirms that every
admitted ID and the supplied training bundle have verified receipts. Copy the
small queue/receipts to the laptop for independent restoration references.

#### Optional V4 admission check during bundle upload

The storage supervisor can overlap the CPU portion of one deep restore
with the final bundle upload. The ordinary CLI stays serial. Use this only
with a positive collector postflight, a verified release containing the
collector's `v4_handback` and storage modules, and the exclusive storage
booking. A review, hold, missing stop field or outstanding export blocks it.
Keep the rig on the collector's `round4` profile. Do not start a collector,
another transfer, packing or cleanup during this step.

1. Under the queue lock call `drive_tranche_queue.drain` with
   `defer_bundle=True` for each bounded group. Wait for every worker to
   finish. Check for zero errors and no pending recordings. Save the sample
   index SHA-256 independently. Keep independent hashes of the exact
   collector result and the validated `STORAGE-RELEASE.json` too.
2. Release the queue lock while retaining the storage booking. Use a fresh
   window if needed. Budget for the sample download plus the slower of
   admission and bundle publication, including all checks. Pass a private
   scratch parent outside the queue and evidence tree. Reserve 50 GiB,
   the full unpacked sample, all downloaded packs and at least 256 MiB extra.
3. Call the following supervisor function with the guarded Drive client.
   It takes the queue lock itself. The supervisor's guard continues to
   enforce pause requests, expiry and competing bookings.

```python
from drive_tranche_verify import finish

sample_proof = finish(
    queue_dir, store, private_scratch, owner=lease_owner, max_seconds=seconds_left,
    result_path=collector_result, result_sha256=result_sha,
    release_sha256=storage_release_sha, sample=recording_id, index_sha256=sample_index_sha,
)
```

By default every scheduled reservation blocks this operation. For the
October task confined to runtime scratch, the supervisor can also supply
`reviewed_board=(scheduled_sha, free_note_sha)` to `finish`. Use the two
independently reviewed hashes from the private storage record. Never
generate clearance from the current board. The exact scheduled entry must
still be nonexclusive and yield to the busy lock, and the legacy note must
still say free. Recheck the board, active processes, dependencies and
physical marker before using this option. A conflict or change requires
fresh review. Leave both entries untouched.

This option requires the closed V4 queue and verifier under their matching
evidence folder, plus the private result copy and scratch under
`trueskate-ai-releases`. It holds the campaign and label-worker locks
throughout verification. It grants no cleanup permission. Plan on about
53 GiB free for an A–D sized sample and calculate the actual requirement
from the new index before downloading.

The full download and hash checks finish before the isolated verifier
starts. The training bundle receipt waits for the original admission digest
and a fresh source check. Save the returned proof alongside the queue.
Independently check the recording and bundle listings from the laptop as
usual. Only a complete set of receipts and a positive deep proof may go
forward to separately approved cleanup and actual booking release.

On interruption, recheck the booking and closure before retrying. An
already published remote bundle is matched against the source again. If a
local receipt survived without the deep proof, perform the normal serial
restore and admission. A remote index or queue completion flag alone never
authorizes handback.

For a training tranche, use the queue's separate eviction operation only
after the collector confirms the inactive pixel files are free to leave:

```bash
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_tranche_queue.py \
  --queue "$PRIVATE_QUEUE_DIR" evict --rig-lease-owner "$LEASE_OWNER" \
  --limit 12 --max-seconds 1800
```

This is a dry run; an explicitly authorized eviction adds `--apply
--durable-auth-confirmed`. It rechecks the published training bundle's exact
Drive payload before calling the recording eviction verifier. Takes omitted
from the recut bundle stay on the rig for review. Compact training bundle files
are a separate local dependency and are not removed by this operation. Release
the archive booking before allowing another collection batch. The queue runs
only on explicitly enqueued closed tranches and does not discover live takes.

For throughput, divide the sum of newly verified payload bytes by the time
from the start of a group to its last receipt. Include idle time and retries.
Previously committed takes and previously uploaded partial payloads do not
qualify for a fresh-upload benchmark. This rate counts the bytes in each
self-contained archive, including any shared proof files.

```bash
# Use a separate laptop cache per tranche. Basic native movie, labels, times and proof.
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_archive.py restore \
  --key "$KEY" --target "$AUDIT_CACHE" --profile audit --expected-index "$INDEX_SHA"
# For the native clip reviewer and re-cut lists, use this profile instead.
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_archive.py restore \
  --key "$KEY" --target "$AUDIT_CACHE" --profile clip-audit --expected-index "$INDEX_SHA"
# Full restore for admission/assembly: preserves the original evidence-root topology.
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_archive.py restore \
  --key "$KEY" --target "$RESTORE_ROOT" --expected-index "$INDEX_SHA"
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_archive.py verify-recording \
  --key "$KEY" --target "$RESTORE_ROOT" --deep
```

For `clip-audit`, use the recording receipt's key and index SHA-256. The cache
contains the original native movie, admission, labels, native PTS, clock
evidence, plan, receipts and the admitted bundle's manifest, row labels, row
PTS and skateboard catalogue when present. It omits the training RGB arrays.
Pass the restored take directory under `$AUDIT_CACHE` to the timed clip
reviewer with the collector's matching final episode list. The list is a
separate collector input. Use a reviewer supporting frame-free review and
re-cut overrides. Keep the original admission and episode lists unchanged.

On the rig pass the own `--rig-lease-owner` before these subcommands. Restore
can reuse files that exactly match and refuses to overwrite differing local
bytes. `--profile training` fetches just the unchanged per-recording admitted
bundle; `--member PATH` selects exact paths from `inspect`. The ordinary
assembler still independently re-verifies native/receiver evidence; restore
full takes into the original evidence root before asking it to reassemble.
A restored standalone tree preserves relative source paths; deep verification
passes the relocated source-plan path to the ordinary registration checker
without changing the archived original manifest. On the rig use the same
dependencies as the capture release: append the existing release's
`vendor` directory to `PYTHONPATH` if the runtime venv lacks PyAV (no install
or deployment switch required). The training-only profile is not an
alternative admission route.

Only after a real restore passes the ordinary checks and the operator
explicitly approves local deletion, inspect the eviction plan:

```bash
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_archive.py \
  --rig-lease-owner "$LEASE_OWNER" evict --root "$EVIDENCE_ROOT" \
  --key "$KEY" --expected-index "$INDEX_SHA" --closed-campaign
```

This defaults to dry-run and checks the complete cloud archive plus the exact
local ledger and source paths. An operator-approved `--apply --durable-auth-confirmed`
removes *only* the matching native
movie and admitted RGB frames (keeps labels, PTS, receipts, small metadata and
shared qualification evidence). A changed or unverified cloud/local member
blocks deletion. Never evict an active campaign or a recording needed by a
concurrent repack. Nothing removes a remote object. Rehydrate evicted bulk
pixels before local reassembly/registration; preserve the retained small ledger
and source plan. The authorized initial offload used this verifier for a bounded one-time
eviction. Collection-time automatic eviction is **not enabled**.

### Prove recovery of inactive V4 compact and withheld data

After a settled collector handoff, use the existing verified queue, the actual
collector release and its park profile. Acquire the exclusive archive booking.
Keep the campaign paused. Confirm with the collector which synthetic IDs are
clear of audit, staging, training and recovery dependencies. Record these in a
private JSON review file with the following fields.

| Fields | Source |
| --- | --- |
| `tranche`, `manifest_sha256`, `ledger_sha256`, `bundle_digest` | Closed collector handoff and queue |
| `bundle_index_sha256` | Independently checked training bundle receipt |
| `inactive_compact_ids`, `inactive_withheld_ids` | Explicit lists of cleared IDs, either may be empty |
| `protected_ids` | List of IDs on hold. Omitted IDs stay outside the candidate list. |
| `dependencies_cleared` | Set to `true` only after the dependency review |

For withheld movies also include the evidence hashes generated by the
[withheld-only review](#review-withheld-movies-separately). Do not repurpose
an old ID list as a new clearance. Verify compact frames separately so a
movie restore never requires another compact bundle download.

```bash
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_retention.py \
  --queue "$PRIVATE_QUEUE_DIR" --review "$REVIEW_JSON" --scratch "$SCRATCH" \
  --rig-lease-owner "$LEASE_OWNER" --max-seconds 1800
```

The proof uses the existing Drive training bundle. It checks both hard-link
names for frames, PTS and labels, then archives per-recording manifests, catalogues,
and each selected withheld movie with its export, native timeline and timing
or fault proof. Scratch must fit all selected supplemental files plus the full
training bundle when any compact ID is selected. The rig reserves 50 GiB plus
256 MiB for overhead. Separate compact and withheld reviews can bound scratch.

Keep `retention/<review SHA-256>/` from the queue on the laptop. The supplemental
receipt commits the upload. Only `restore-proof.json` records a fresh round trip,
including the ordinary loader digest when compact data was selected. Candidate
bytes count each frame pair once plus each withheld movie. This command leaves
all originals and sidecars in place. The collector still requires its normal
storage handback after release. For later recovery to an empty directory, use
the saved `supplemental-receipt.json` with the same release and park profile.

```bash
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_retention.py \
  --restore-receipt "$SUPPLEMENTAL_RECEIPT" --scratch "$EMPTY_RESTORE_DIR" \
  --rig-lease-owner "$LEASE_OWNER" --max-seconds 1800
```

### Fit retention work into a closed V4 handoff

Finish the recording and training uploads under the exclusive storage booking.
Check the independent Drive receipts, complete the ordinary deep sample restore
and stop the transfer workers before any approved recording cleanup. Recheck
actual space. A retention proof needs a fresh full download of the compact
bundle, even for one selected ID. Use one compact-only review for the whole
cleared set. Keep the prior approval and proof requirements for every batch.

The sample download covers one original recording. During its admission
check the verifier uploads the compact training bundle and reads back its
index. That sample cannot prove recovery of the compact bundle. Even where
labels match, recutting and packing can change both the frame and timestamp
arrays. Check the distinct archive and member hashes for each proof.
The sample verifier holds the active queue lock. Finish that verification
before starting the compact supervisor, which requires both queues.

When the bundle fits the time budget, the one-shot proof above is simplest.
Otherwise use the staged command below with the **independently saved**
training index hash. Have the storage supervisor own an empty private
temporary directory outside both the evidence tree and the queue. Keep it
through the bounded steps for this review. Reserve the whole bundle plus
supplemental bytes, 256 MiB of overhead and the 50 GiB floor. Count any other
working files separately. Splitting a download saves time on a retry but
still needs space for the full bundle at finish.

```bash
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_retention_stage.py \
  --queue "$PRIVATE_QUEUE_DIR" --review "$COMPACT_REVIEW_JSON" --scratch "$STAGE" \
  --expected-bundle-index-sha256 "$BUNDLE_INDEX_SHA256" \
  --rig-lease-owner "$LEASE_OWNER" --max-seconds "$SECONDS_LEFT" \
  --download-bytes "$BYTE_BUDGET"
```

Each download covers whole files in index order. Save the returned
`stage_sha256` independently. Repeat with `--previous-stage-sha256` set to
that last digest. Check the lease, floor, available time and dependencies on
each invocation. If a step leaves unreceipted files, stop and use clean
scratch. Only completed steps are reusable. A stage hash cannot approve removal.

Once `complete` is true, replace `--download-bytes "$BYTE_BUDGET"` with
`--finish`, keeping the last stage hash. Finish checks every remote and local
member, restores the supplemental archive, reconstructs exact per-recording links
and runs the ordinary loader. Only the resulting `restore-proof.json` goes
to the laptop for the separate review below. Release supervisor-owned scratch
after proof and remeasure free space. Any unfinished stage still occupies disk.
Use the pinned proof and exact plan to resume bounded removals without
downloading the bundle again. Never start storage work while collection owns
the rig. A lease deadline still ends the current window.

### Review withheld movies separately

Under a normal exclusive storage booking and queue lock, call
`drive_withheld_review.draft(directory, pins, decisions, guard=guard)`.
Supply the five independent closure and bundle fields in the table as
`pins`. Use only explicitly nominated IDs from the collector. Each decision
requires `inactive_synthetic` true and `active`, `human`, `audit`, `protected`,
`overlength` and `uncertain` all explicitly false. The supervisor checks
current ownership, holds and active dependencies throughout.

The draft protects every other reserved ID. It checks the exact export,
recording identity, cleanup, plan duration limit, rational presentation
timestamps and terminal evidence. Missing data, unresolved links or
conflicting evidence stop the group. The returned draft has
`dependencies_cleared` false. Save it on the laptop. Only after checking
the exact IDs, hashes and dependencies can a separate approved copy set
that field to true. Keep the `withheld_evidence` map intact.

Use the one-shot proof above for small groups. It rechecks each reviewed
hash, archives and restores all selected movie bytes, timeline and supporting
evidence, and leaves the sources intact. Retain the receipt and independently
pin the restored proof before any separate dry run. Only the matching
single-link native movie can go into a subsequent removal plan. Keep all
metadata locally. Any uncertainty leaves that recording on the rig.

### E storage window for earlier compact pairs

The ordinary retention CLI still requires an unambiguous exclusive booking.
The supervisor function `drive_compact_window.step` binds each storage
window separately. E accepts only the four reviewed A–D compact lists.
G has separate result and scope checks described below. Both windows bind
the complete review, protected IDs, exact original loader module and two
previously saved board fingerprints. Neither accepts a movie for removal.
The scheduled scratch task must still be deferred and yield to the marker.
The old current note must still report free. Leave both untouched.

First finish E's own archive and independent checks. The supervisor must
hold the physical lease, check actual running processes and open readers,
and confirm E's deep proof and fresh Drive listings. Keep the live guard
active through every action. Stage the pinned loader and E handback checker
under E's verification folder. Use a private scratch and review directory
under `trueskate-ai-releases`. Supply the independently saved E result hash,
board fingerprints, active lease owner and at most 1,800 seconds.

The function locks both queues and both campaigns. Its `check_live(tranche,
ids)` callback must return true only while those independent checks and
dependency clearance hold. Run `prove` or bounded `download` and `finish`
actions before `plan`. Save each proof and inspect the actual plan on the
laptop. The separate `apply` action needs the independent proof digest,
approved live plan digest and durable access confirmation. It can process
at most one frame pair. Check free space after each group. A changed note,
hold, active reader or missing check stops the operation. Preserve all
uncleared data and complete the ordinary E handback when safe.

### G storage window for earlier compact pairs

The G guard additionally pins the exact closed G result and its lease owner.
It accepts only the separately reviewed E or F compact scope under that
window. The E window's earlier A–D scopes cannot be used in G. Each guard
still requires a fresh dependency check and separate live plan review.
A scope match alone grants no permission to remove files.

The completed G window needed F only. All 17 F compact files and 13
supplemental files restored. Rebuilding the five frame, five timestamp and
five label links reproduced the original loader digest. The laptop matched
both cloud listings and independently derived the dry plan. After review,
one pair was released at a time until the 75 GiB target was reached on the
fifth pair. All timestamps and labels remained linked. See the G evidence
folder's `retention/f` for the exact proof, plan and per-name intent and
completion receipts. Later windows need their own release and review.

### Measure compact metadata reads

The scoped supervisor defaults to serial checks. For an independently
reviewed compact window, `drive_compact_window.step` accepts
`measure_reads=True` on `plan` and `apply`. Preserve the returned
`cloud_checks` with the step log. Each entry records elapsed wall time
and one recursive listing time per archive. At preflight it also records
the combined root listing and canonical index download time per archive.
These measurements include the client and guard overhead. They stay out
of the plan and restore proof.

The offline-tested option `paired_reads=True` includes those measurements.
It runs up to two independent read-only checks together for the compact
and supplemental archives while serializing calls to the supervisor guard.
Both must finish and match before the next local check. Never reuse a
listing for another path. A complete two-name step still makes ten reads,
including two fresh recursive listings before each unlink. There is no
parallel apply, change to the single-pair limit or movie support in this
option. Keep existing release pins, worker caps and physical exclusions.
Compare serial and paired dry runs before considering a live change.

### Review inactive V4 pixels before freeing rig space

Keep the independently saved laptop copy of `restore-proof.json` and compute
its SHA-256 there. Use the same private review file, queue and collector
release. Reconfirm the cleared IDs, protected IDs and any new dependencies
with the collector. The command below checks the entire selection and saves
`eviction-plan.json` alongside the proof. It leaves every pixel in place.

```bash
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_retention_evict.py \
  --queue "$PRIVATE_QUEUE_DIR" --review "$REVIEW_JSON" \
  --expected-proof-sha256 "$SAVED_PROOF_SHA256" \
  --rig-lease-owner "$LEASE_OWNER" --max-seconds 1800
```

Both review and apply require the current exclusive board booking and matching
physical marker. Keep the campaign closed with its `captures/PAUSE` intact.
Either `PAUSE-drive-bulk` or the tranche flag (for example `PAUSE-drive-round4c`)
in the runtime's `tmp` directory stops removal.

Inspect the exact names, hashes and group IDs in the plan. Only after approval
of that scope and confirmation of durable Drive access, repeat the command with
`--apply`, `--approved-plan-sha256` set to the reviewed plan hash, and
`--durable-auth-confirmed`. The default `--limit 1` processes one frame pair
or one withheld movie. Each invocation reads the full canonical Drive indexes.
Before each removal, one fresh recursive listing per archive rechecks the
index and every payload size and SHA-256, including missing or duplicate
objects. Local bytes, link count, review and lease are rechecked too. Keep PTS, labels,
manifests, proofs and all other files. Human, active and review assets must
stay outside the cleared IDs.

Retain the per-name intent and completion receipts with the plan. After an
interruption, recheck the dependencies, reacquire the exclusive lease and
resume the same plan. Stop for review on any unexplained absence or change.
Record actual free disk before the usual storage handback.

### Direct Drive-to-Modal staging

After the existing `assemble`/`compact` workflow validates a timed IDM bundle,
archive it once (on the rig rather than the laptop if possible):

```bash
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/drive_archive.py \
  --rig-lease-owner "$LEASE_OWNER" archive-bundle --bundle-root "$COMPACT"
```

The archive key is `bundles/<bundle_sha256>`. On the laptop invoke the
separate CPU-only staging CLI; it runs in the **same existing data volume**
that `train_trick_modal.py` consumes, not a new dataset or training job:

```bash
PYTHONPATH=src "$PYTHON" scripts/idm/stage_drive_bundle.py \
  --bundle-hash "$BUNDLE_SHA" --volume "$TRUESKATE_IDM_DATA_VOLUME" \
  --expected-index "$BUNDLE_INDEX_SHA" \
  --max-seconds 1200 --approved-budget-usd 0.50 --plan
# Remove --plan and add --allow-scoped-access-token only on explicit approval.
```

The plan checks every Drive member and shows the CPU reservation without
refreshing or transmitting a credential or launching a function. Each
explicitly approved run mints a short-lived token locally and gives only that
token to Modal as an inline secret. The CPU worker downloads directly, checks
all bytes and reconstructs the existing timed bundle digest, commits
`/data/<bundle_sha256>`, and prints the same `bundle_hash` as the old upload
command. It can resume verified files in `.drive-staging/`; do not run two
jobs for the same bundle concurrently. The ordinary trainer then reads that
hash and runs its original loader/validation checks. No GPU is launched by the
staging command; any actual training still requires its separate budget.

### Free rig space: move old media to Drive

`scripts/ops/drive_media.py` deletes rig media files (`.mp4 .mov .npy .npz .png
.jpg .jpeg`) that Drive verifiably holds. It uploads any it lacks first. It
covers old failed recordings, one-off tests, screenshots and datasets that the
campaign archive tools do not. Small files (labels, timestamps, display timing logs, other logs and
receipts) always stay. Book the rig first; every action except `scan` needs
`--rig-lease-owner`.

```bash
DM=(--work "$W/state" --catalog "$OLD_CATALOG" --run-name rig-media-YYYYMMDD
    --rig-lease-owner "$LEASE_OWNER")
python scripts/ops/drive_media.py "${DM[@]}" scan --tree trueskate-evidence/X \
  --keep-file keep.txt              # paths the collector or a pending test still needs,
                                    # including the heal's reviewed menu screenshots (docs/V4_CAMPAIGN.md)
python scripts/ops/drive_media.py "${DM[@]}" upload   # only contents no catalogue holds
python scripts/ops/drive_media.py "${DM[@]}" cloud --pin-listing "$REMOTE=$LISTING"
python scripts/ops/drive_media.py "${DM[@]}" evict    # dry run: totals per folder
python scripts/ops/drive_media.py "${DM[@]}" evict --apply
python scripts/ops/drive_media.py "${DM[@]}" sample --n 6
python scripts/ops/drive_media.py "${DM[@]}" publish  # restore catalogue to Drive
```

`scan` skips files changed within six hours, symlinks, software folders and the
keep list. A keep line may be a file or a folder; `scan` stops if one matches
nothing. `cloud` relists Drive and checks every object a file depends on: its
SHA-256, a content-addressed tar's name, or a pinned hash from a saved listing
for older ZIP packs. `evict` refuses a Drive check over six hours old. It
deletes a file only if its object passed and its inode, size and modification
time are unchanged. It records the path before deleting. `publish` uploads
`source-files/<run>/catalogs/<sha256>.sqlite`. That file maps every deleted path
to its SHA-256 and to the Drive file or archive member that holds it. To restore
a path, download that object and check the SHA-256. Copy the catalogue to the
laptop evidence folder too. The 15 December 2026 run is recorded in
`RIG-MEDIA-OFFLOAD-20261215/INDEX.md`.

## Train the recursive timed IDM

Run from the session worktree with the main checkout's virtual environment,
with `PYTHONPATH=src:scripts/ops`. Use a newly assembled admitted bundle, not
the historical IDM corpus. Keep the original bundle and raw rig evidence
for review. The compact training copy retains only exact admitted frame slices
and native PTS, with original frame indices, labels and parent digest preserved.

```bash
"$PYTHON" scripts/idm/timed_teacher.py check "$bundle/bundle.json" --width 12 --require-trainable
"$PYTHON" scripts/idm/timed_teacher.py compact "$bundle/bundle.json" --out "$compact"
"$PYTHON" scripts/idm/timed_teacher.py check "$compact/bundle.json" --width 12 --require-trainable
"$PYTHON" scripts/idm/train_trick_modal.py upload --timed-bundle "$compact"
```

Set `bundle_hash` to the compact copy's returned hash. Each run is launched only
on explicit budget approval. The three-track teacher uses width 12 (97,723
parameters), AdamW (learning rate 0.001, weight decay 0.01), one 120-frame
window per batch, and 2 ms contact queries. Checkpoints are chosen by validation
strict F1, then event F1. V4 runs (`--unique-windows`) also vary each window's
colours and position; add `--augment` for the same on other timed runs. Each
epoch's `training` score, on a fixed sample of up to 100 training regions, sits
beside `validation` in `validation.json`. A wide gap means the teacher is
memorising. Read `replay` first in either score: it counts touches copied well
enough to replay, with limits from `src/trueskate_ai/idm/speed_scale.py`. Each completed epoch commits `best.pt`, `latest.pt`
and `validation.json` to the existing models volume.

```bash
"$PYTHON" scripts/idm/train_trick_modal.py train --timed \
    --bundle-hash "$bundle_hash" --run "$run" --base-channels 12 --epochs 2 \
    --approved-budget-usd 19.99 --max-seconds 4500 \
    --budget-ledger "$ledger" --job-file "$job"
"$MODAL" volume get trueskate-models "pico-timed-model1/$run" "$fetched"
"$PYTHON" scripts/idm/train_trick_modal.py summary --run-dir "$fetched"
```

The benchmark's 4,500-second cap reserves $1.90 under the current L4 + four CPU
+ 16 GiB rate of $1.115712/h, including $0.50 launch allowance. For the
24-hour/$20 campaign, 36,000 seconds of main training reserves $11.66 and
14,400 seconds of subsequent refinement reserves $4.97: $18.53 combined,
leaving $1.46 in the shared $19.99 ledger. Reduce caps when measured epoch
throughput or the credit deadline requires it. The benchmark should stop
after two epochs; use the measured seconds/epoch to choose the main target.
Launch each distinct reservation with a new job file, but the same ledger.
Resume only the same run, width and exact bundle: specify `--resume` and the
new total `--epochs`. For a larger corpus or recursive v2, use a new run name
and bundle hash. Repeating the same job file returns its original launch ID.

The video attention network (`idm/video_model.py`) trains on the
same bundle, skipping any excluded recordings in it. It reports two unnamed
board fingers and spin, so it takes no finger file, and it always varies the
images. Resume a video run with exactly the same options, including `--epochs`
and `--patience`: a benchmark cannot be extended. `--init <run>/best.pt`
carries on from an earlier video run's weights instead of starting from
scratch. A bundle row's `frames` may name an `.mkv` written by
`idm/packed_frames.py`: the same pixels, losslessly, at about a sixth of the
size.

```bash
TRUESKATE_IDM_DATA_VOLUME="$volume" "$PYTHON" scripts/idm/train_trick_modal.py train --timed --video \
    --bundle-hash "$bundle_hash" --run "$run" --epochs 30 --patience 10 \
    --approved-budget-usd "$budget" --max-seconds "$seconds" \
    --budget-ledger "$ledger" --job-file "$job"
```

Its scores ignore which finger was used. Score an older checkpoint with
`timed_teacher.py validate --ignore-fingers` before comparing the two.

For the authorized 600-clip recursive campaign, the rig-local handoff can
wait on the exact admission quotas without making any Modal calls. It assembles
with `--full`, checks the original and compact bundles, uploads once, then
runs the bounded two-epoch benchmark and feasible additional epochs on the
same validation-selected run. Supply the approved shared ledger and an absolute
UTC deadline. The output directory holds logs, job IDs, verified checkpoints
and `handoff.json`; use the identical command to reconcile after restart.
A missing receipt after an interrupted launch is ambiguous and stops rather
than risking another paid job. A fresh run name is required.

```bash
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/train_recursive_after_capture.py \
  --campaign "$CAMPAIGN_MANIFEST" "$CAMPAIGN_OUT" \
  --out "$HANDOFF_OUT" --run "$RUN_NAME" --ledger "$SHARED_BUDGET_LEDGER" \
  --budget 19.99 --deadline "$APPROVED_UTC_DEADLINE" --wait
```

Only score the chosen checkpoint on the untouched test split once. Fetch
`best.pt` and run locally with the compact bundle (never test the original copy
as a second score). If a pilot has no held-out test split, use validation only.

```bash
"$PYTHON" scripts/idm/timed_teacher.py test-once "$compact/bundle.json" \
    --checkpoint "$fetched/best.pt" --device cpu
```

## Replay a timed IDM prediction from human footage

Export the validation-selected timed checkpoint over the human recording manifest.
Use that same manifest and its original source split for the replay. Source times
are integer microseconds on the original video's native presentation clock.

```bash
python scripts/idm/timed_teacher.py export --recordings "$recordings" --checkpoint "$best" --out "$predictions"
jq -r '.sequences[] | select(.source_class=="varied_play") | .sequence_id' "$plan"
jq '.contacts | to_entries[] | [.key,.value.track,.value.down_us,.value.up_us]' "$predictions/$recording.timed-contacts.json"
args=(--plan "$plan" --recordings "$recordings" --export "$predictions/raw.json"
      --sequence "$slot" --source "$recording" --from-us "$first_us" --to-us "$end_us")
python scripts/ops/plan_timed_teacher_replay.py "${args[@]}" --write-review "$review"
```

Watch the selected contacts in the original video. Enter `index` or `middle` in
each board contact's `role` if known. Spin has its own fixed coordinate and
track. Set `geometry_status` to `as_proposed` only for contacts whose paths and
boundaries you accept. A reviewed-only plan requires these checks and known
board finger assignments. For an exploratory plan, omitting `--review` keeps
the two predicted board slots distinct and their anatomy unknown.

```bash
python scripts/ops/plan_timed_teacher_replay.py "${args[@]}" --review "$review" --variation exact --out "$new_plan"
```

The command replaces one varied human sequence. The other human and procedural
sequences, calibration bands and collection duration retain their original
schedule. `--variation mild` and `--variation broad` use the existing human
perturbations. The planner checks the compacted path against the held prediction
at every 2 ms USB report time and records the maximum normalized Euclidean error
and press/lift rounding per contact. The default position bound is 0.002 and can
be tightened with `--max-xy-error`. Inputs outside the protected geometry,
contact-profile, packet-capacity or fidelity limits fail planning.

Point the appropriate finite campaign row at the new plan. Predicted contacts
provide the proposed motion. Training labels come from successful USB completions
with the usual independent native-video alignment and admission checks.


### Batch recursive round on additional original human movies

First extract the used-source identities from the *admitted* v1 corpus, not
from all planned captures. If training used the compact copy, supply its
actual training bundle so predictions bind to that checkpoint's data identity.
This portable report can be moved from the rig to the laptop.

```bash
python scripts/ops/recursive_teacher_replay.py used \
    --coverage "$v1/coverage.json" --training-bundle "$compact/bundle.json" --out "$used"
python scripts/ops/recursive_teacher_replay.py prepare \
    --evidence-root "$evidence" --used "$used" --out "$human" --train 18 --validation 6
python scripts/idm/timed_teacher.py export \
    --recordings "$human" --checkpoint "$best" --out "$predictions"
python scripts/ops/build_recursive_pico_plans.py --evidence-root "$evidence" --roles "$roles" \
    --out "$fresh" --start-seed 10000 --pilot-counts 12 3 0 --bulk-counts 0 0 0
python scripts/ops/recursive_teacher_replay.py propose \
    --recordings "$human" --export "$predictions/raw.json" \
    --templates "$fresh/index.json" --out "$v2plans"
```

Choose the starting seed outside all previous physical attempts. The additional
movie manifest excludes previously admitted human source families and video
digests, preserves original splits, prefers varied footage, and never uses
test footage for adaptation. The batch proposer retains the 50:50 origin mix
and replaces up to three varied human sequences per template with complete
native-video prediction excerpts. It rejects infeasible geometry, overlapping
third contacts, unsupported intervals, capacity or compact-plan failures. A
prediction's board tracks are execution channels, not verified anatomical
roles. Accordingly the proposal does not assert `reviewed_only` for the new
contacts; untouched original sequences retain their verified role provenance.
The output index and summary describe successful *proposals*, not admitted
clips. A candidate still needs the ordinary fresh physical capture, independent
clock evidence and measured USB labels. If all proposals fail, keep the report
and improve the teacher or select more originals; do not substitute predictions
as training labels.

### Two- and three-minute recording rounds (round 3 onwards)

Rounds from round 3 use 95 s continuous plans in two-minute native recordings
(`continuous-95s-stock-v1`, the builder default). The 100 s profile left under
1 s of the 4 s reserve after the campaign's 13–14 s setup. From round 3b
(operator, 2026-12-09) three-minute recordings are allowed with 155 s plans
(`--profile continuous-155s-stock-v1`, 38 sequences, four parents, the same
19.5 s setup allowance); the 160 s smoke profile stays experimental. Each long
plan joins whole sequences from consecutive 52 s originals of one split. Every
long plan is half procedural and half human-derived (22 sequences at 95 s);
any predicted replays are always kept.

```bash
python scripts/ops/build_long_recording_plans.py procedural --evidence-root "$evidence" \
    --roles "$roles" --start-seed "$seed" --counts 240 60 60 --out "$round/plans-2m"
python scripts/ops/build_long_recording_plans.py convert \
    --proposals "$v2plans/index.json" --out "$round/human/plans-2m"
python scripts/ops/build_recursive_round_manifest.py --index "$round/plans-2m/index.json" \
    --park-inputs "$round/park-inputs.json" --clips-per-cell "$clips" --rows-per-cell "$rows" \
    --plans-dir "$rig_round/plans-2m" --name "$name" --out "$round/manifest-01.json"
python scripts/ops/extend_round_manifest.py ...   # human-derived rows, --interleave
```

The campaign's clip caps are stated per 42 s of recording. A long plan scales
them: for 95 s, a dense cap of 12 becomes 27 and the overlap cap of 20 becomes
45; for 155 s they become 44 and 73.
`run_timed_pico_campaign.py` does this automatically. Do not start a take
with less than its recording length plus 5 s left. Size wrapper batches with
`scripts/ops/round_batch_timing.py`: two-minute takes give 2 per 900 s tunnel
batch and 6 per 1800 s; three-minute takes give 2 and 4. To move a bound round's
untouched rows to another plan length, pause it and run
`scripts/ops/replan_round_rows.py` (retires untouched rows, keeps every touched
row and ledger disposition, records the migration and an audit folder).

## Offline verification

```bash
python -m pytest -q
python scripts/idm/train_trace_extractor.py --smoke
python scripts/policy/train_sequence_model.py --help
python scripts/ops/check_archive.py --base origin/main
python scripts/ops/check_public_safety.py --base origin/main
```

For real training, use the relevant trainer's `--help` and provide the existing
corpus and output path. Cloud wrappers (`train_basic_hold_modal.py`,
`train_basic_linear_modal.py`, `train_trace_extractor_modal.py`) now live beside
the IDM trainers; they retain their Modal app/volume names. Running Modal
jobs is a separate paid action, not an installation or smoke requirement.

## Current collection

On the rig, the bounded linear wrapper remains
`bash scripts/ops/mvp_collect_linear.sh iPhone_XR /absolute/output/path 1`.
Set `BASIC_LINEAR_PARK` to the actual loaded park; the label does not navigate.
It uses one-minute recordings, an exact centre-screen control at the start and
end, instrumented WDA `submitted_to_ios` timestamps, a two-anchor video-time
fit, a reset before recording, and strict aligned video. Set
`BASIC_LINEAR_WDA_TIMING_REVISION` only when deliberately deploying a compatible
instrumented WDA build. For an operator-confirmed gameplay scene with the neutral
bottom row visible, set `BASIC_LINEAR_ALLOW_IDLE_NAVIGATION=1`; replay and editor
guards remain enabled. No reset is sent while recording. The two controls stay in
the raw manifest but the aligner emits no training clips for them. Use separate
outputs for validation.

`BASIC_LINEAR_BATCH_DIRECT_VIDEO=1` opts into decoding each one-minute recording
once for its exact-PTS clips. The existing per-clip extractor remains the default
and is retried automatically if a batch fails validation. See the
[offline comparison](../research/experiments/M1-BATCH-EXTRACT-20260923.md)
before changing a running collection release.

For mixed/hold collection, inspect the collector's `--help`; preserve its
guards and metadata. Label `--park-label` honestly. Keep all trainable samples
separate from calibration controls and exclude contamination markers.

## Corpus and scaling tools

`scripts/data` contains corpus audit/filtering, cohort manifest, shard and
trick-library tools. [The scaling protocol](../research/protocols/model1_scaling.md)
contains the exact frozen experimental procedure. [Trick-library provenance](../trick_libraries/README.md)
explains the retained CMA-ES outputs and their BC use.

## Prediction overlays

Run `python scripts/inspect/render_prediction_overlay.py --corpus /absolute/corpus
--checkpoint /absolute/checkpoint.pth --manifest /absolute/manifest.json
--out /absolute/output --partition train --count 5 --require-miss 1 --no-open`
as one command. FFmpeg/ffprobe are required; decoding defaults to FFmpeg.
The output compares raw frames, the commanded gesture, and the model prediction.
Both animations assume the stored t=0; neither measures onset. The shared
training decoder is unchanged. Images and metadata times retain the historical
independent resampling convention, so a full decode alone does not establish
synchronization. `--require-miss` is an exact quota; this selection is not an
accuracy estimate. The JSON sidecar records every screened sample, including
those not rendered. Test-split inspection must be treated as holdout exposure.

## Original-recording onset annotation

Use `python scripts/inspect/build_onset_viewer.py --video /absolute/original.mov
--out /absolute/empty-output --recording-id session/original.mov
--title "Session name" --export-name timing-labels-session.json` as one command.
Requires FFmpeg/ffprobe. The output includes every original-resolution decoded
frame and its actual presentation timestamp; extraction never changes frame rate.
Open `index.html` in a browser. Arrow keys step one frame, Shift+arrows step 30,
M marks onset, and Download saves labels for comparison with the command manifest.
The browser stores annotations by recording identity. Export labels before
clearing browser data. Output must be empty to protect existing annotations.
Neither this tool nor the overlay contacts the rig or updates training labels.
See [timing findings](../research/experiments/M1-TIMING-20260912.md), including
the human-confirmed training exclusion that must be enforced before the next run.

For last-visible trail frames, run `python scripts/inspect/build_trace_end_viewer.py
--viewer-dir /absolute/existing-viewer --starts /absolute/human-onsets.json` as one
command. This adds `trace-ends.html` beside the original viewer, reuses its frames,
and embeds the original starts unchanged. Select a gesture, mark its last visible
frame with M, then use Next unmarked gesture. End labels are paired by start frame
and exported separately. Ambiguous or recording-truncated endings can be marked
uncertain. Browser storage is separate from onset labels. This measures visible
trail lifetime, not the actual gesture duration or lift.

## Cubic execution fidelity diagnostic

See [CURVE-EXEC-20261002](../research/experiments/CURVE-EXEC-20261002.md) for the
frozen protocol, evidence and exact commands. `sim/cubic_curve.py` and
`touch_labels.cubic_command_label` share rounded cumulative timing and quantized
coordinates; legacy gesture timing is unchanged. `prepare_curve_exec.py` freezes
commands and checks offline approximation. `probe_cubic_curves.py` runs one bounded
recording on training-server. `measure_curve_exec.py`, `build_curve_audit.py` and
`report_curve_exec.py` provide source-PTS extraction, blinded annotation and
fail-closed stage decisions. Use explicit `PYTHONPATH=src` in an isolated worktree
with the existing `.venv`; never install another virtual environment.

The initial Inbound pilot is inconclusive (0/8 automatically evaluable); no main
or confirmation run is authorized by its stop gate. Do not rerun/replace failed
attempts or route these artifacts into training corpora. The executed manifest
and corrected implementation manifest are separate, preserved versions.

## Linear gesture speed diagnostic

`scripts/collection/probe_linear_speed.py --freeze --manifest /absolute/new.json`
freezes the XR1/Inbound duration-only sweep. Execution on training-server takes
`--manifest`, `--wda-revision` and a new isolated `--out` directory, with the
existing `.venv` and isolated source path. It attempts at most two recordings,
gates the second on the first's admission and never replaces a failure.
The authorized attempt aborted before any touch; this command reference does
not authorize another attempt. See [LINEAR-SPEED-20261002](../research/experiments/LINEAR-SPEED-20261002.md).

`scripts/inspect/build_linear_speed_viewer.py --manifest /absolute/frozen.json
--recordings /absolute/recordings --out /absolute/existing-viewer/new-child`
adds duration buttons, slow motion, exact source-frame stepping and separate
visible-feedback/gameplay-response assessments. Unexecuted requests remain
disabled. Source decode counts and remux PTS must match before publishing.

The operator-authorized redo completed the sixteen-clip comparison. `--repeat 1`
or `--repeat 2` runs one separately authorized diagnostic recording with its own
admission result; it is not an admission override or a standing retry policy.
`scripts/inspect/check_linear_speed_recording.py /absolute/recording-directory`
preserves a separate start/end and held-out middle timing diagnostic and the
first gameplay-flag frame, leaving the original admission untouched. Existing
diagnostic output must be preserved. The viewer plays decoded native frames,
supports source-frame stepping, and pairs duration buttons across both repeats.

### Blinded duration × length diagnostic

The frozen [LINEAR-LENGTH-20261003](../research/experiments/LINEAR-LENGTH-20261003.md)
workload contains 135 gestures, not an open-ended collector. Freeze with
`probe_linear_speed.py --profile length --freeze --manifest PATH`. On the rig,
run its verified manifest with `--human-gameplay-review`, isolated `--out` and
`--wda-revision`; optional `--repeat N` selects one of fifteen recordings.
Run `check_linear_speed_recording.py RECORDING_DIR --timing-only` locally for
calibration and full native decode, then `build_linear_length_audit.py` with
`--manifest`, `--recordings` and fresh `--out`. Keep the private key, source map
and raw recordings outside the viewer web root. The public labels are
`flicker` / `hold` / `trace`, a board-movement toggle defaulting True, and comments.


## Content-bound research reviews (source revision 2026-10-05)

New curve, speed and length builders produce version 2 reviews. Their identities
bind the frozen manifest, complete ordered command specifications and payloads,
successful host/WDA execution receipts, source video hashes and displayed JPEG bytes.
New recordings carry `research-execution-v2` receipts; an ID-only or incomplete
historical execution log cannot become a strengthened review through the new builder.
Private maps remain outside the blinded web root. Browsers hash bytes before display
and refuse marks/export when footage changes; saved marks are scoped by bundle hash.

Curve measurement now also requires `--manifest /absolute/frozen/manifest.json`.
Import a new curve review with `build_curve_audit.py --private-map … --export …
--media-root /absolute/review --out …`. Import a new length review with
`report_linear_length_audit.py --export … --evidence … --bundle-map
/absolute/recordings/audit-private-source-map-v2.json --media-root /absolute/review
--out …`. Supply absolute paths for each placeholder and use new output directories.

Historical v1 files stay unchanged. Reading a v1 curve or length export requires
`--allow-legacy`; the reader warns and reports that execution content and displayed
frame bytes are not bound. This option does not upgrade historical evidence.
These commands inspect isolated research artifacts and do not authorize collection.

## Bounded curved execution audit and demo replay

These are isolated diagnostics; running them requires separate bounded authorization.
Freeze an explicit schedule, for example
`python scripts/collection/run_curved_audit.py --freeze --schedule v3 --manifest /absolute/new/manifest.json`.
Execution uses that frozen schedule; an explicitly supplied `--schedule` must match.
On the rig, provide the manifest, new `--out`, pinned `--wda-revision` and optionally
`--segments 10` for an explicitly authorized replacement. v1 is the historical
no-reset schedule; v2/v3 reset before the markers, with v3 adding sample slack.
All retain one-minute recordings, strict foreground guards, native decode checks,
five-point consensus and the independent middle check. Stop failures are recorded
without a second stop RPC; use the documented recovery process before another run.

New builds use full successful v2 execution receipts, not historical v1 logs:
`python scripts/inspect/build_curved_audit.py --manifest /absolute/manifest.json --recordings /absolute/recordings --out /absolute/new/viewer`.
An authorized replacement uses `--replacement /absolute/replacement-manifest.json
/absolute/replacement-recordings 10`. Its complete sample conditions and payloads
must match; schedule slack and calibration resets may differ. Serve only the viewer.
Import with `python scripts/inspect/report_curved_audit.py --mapping
/absolute/recordings/audit-private-source-map-v2.json --assessments
/absolute/export.json --media-root /absolute/viewer --out /absolute/new/results.json`.
The importer verifies JPEG bytes. Historical v1 imports require `--allow-legacy`
and report weaker provenance. Only explicitly saved ratings count; device and park
remain confounded. Shut the temporary viewer server down after the report is returned.

`replay_demo_clip.py` defaults to `--mode scheduled --schedule-mode paths`:
a single indexed-path record. Choose `--mode scheduled --schedule-mode records`
explicitly for separate on-device records, or `--mode separate` for serial HTTP
requests. `--anchor X,Y` requires scheduled paths. These modes retain the negative
replay findings in CURVE-AUDIT-20261003; none certifies curved/spin collection.
Scheduled path starts are intended device offsets, not measured physical delivery.
Every post-start exit attempts one retrieval, saving partial video, request/response
and failure details before disconnecting. No recorder-start or stop retries occur.

## Scene-driven Workshop policy

The new versioned integration lives under `policy/scene`; the September fixed-token
commands above remain legacy paths. See [the scene-policy workflow](SCENE_POLICY.md)
for recording import, IDM windows, native-frame review, raw/assisted datasets,
whole-sequence training, bounded Modal spend and one manually armed XR1 attempt.
Run `python scripts/policy/scene_policy.py --help` for the command inventory.

## Corrected Pico labels and training bundles

Rebuild and training remain blocked on the timing recovery measurement/admission
discrepancy; the same-ten human review is complete (10/10 OK)
([status](../research/experiments/PICO-TIMING-RECOVERY-20261117.md)). The commands below
document the workflow; they do not authorize a new run.

Work on copies of the collector roots in local evidence storage. The normal label
entrypoint now writes a **new output directory**, rather than changing labels beside
source videos:

```sh
PYTHONPATH=src <main-venv-python> scripts/ops/label_pico_recordings.py /absolute/copied/soak-1 --out /absolute/new-candidate --jobs 4 --drift-ppm -23.2 --independent-edges-root /absolute/native-edge-evidence
PYTHONPATH=src <main-venv-python> scripts/idm/build_pico_bundle.py /absolute/new-candidate/labels/soak-1 --out /absolute/new-bundle --jobs 4
```

Use the existing pooled drift. The automatic fitter prefers one region; at most two
are supported, with four independent anchor gestures per region and 40% held-out
prediction improvement. A single region retains the eight-anchor minimum. Failed
reconstructions/fits write diagnostics and no labels. At least 80% of eligible
tracks and all recording thirds must remain supported. No per-gesture shifts.
Single-frame observations cannot qualify as tracks. Source contacts exclude clips
with hidden second-finger touches or unsampled first-finger gestures.

Bundle version 4 retains board-time source knots, region mappings, exclusion intervals
and frame-validity masks. Unsupported frames cannot enter training windows. Admission
combines regional empirical timing errors, source speed and independently measured
spatial error within 2%. Missing evidence excludes the clip. Checked provenance, exact
decoded frame counts and label/frame content hashes are required. Loading, expansion, upload and
checkpoint resume verify that identity. Old labels and bundles remain ordinary
readable JSON/NumPy files for inspection; corrected training rejects them. This
workflow performs no collection, phone actions, upload or paid training.

`scripts/idm/pico_review_clips.py` reads the corrected label roots, checks source
video identity and uses the same contact-aware admission and unrounded frame times
as training. `--legacy-inspection` explicitly permits old labels for review only.
Review exports remain separate from the versioned Pico training bundle.

Independent native-edge evidence lives at `<root>/<soak>/<segment>.json`. The aligner
also accepts one file with `align_pico_motion.py --independent-edges <file>`. Its schema
has `method: independent-native-edge-v1`, `source_video_identity` (video SHA-256), and
`measurements`: `gesture`, `frame`, `video_s`, `region` (zero-based),
`spatial_error_normalized`, `timing_error_s`, and `speed_normalized_s`. All measured
gestures are withheld from fitting; evidence must cover at least two gestures and
three native measurements per region. The loader checks the source/frame identity,
independence and finite errors. Without evidence, output is inspection-only: no
clips pass admission. Keep the native measurements and their extraction method in
the run evidence folder. Empirical errors are not a guarantee for unseen motion.

## Time a Workshop Pico recording from the phone’s display timing log

XR2 hosts the Pico through the USB port on its Lightning adapter. Charger power enters the adapter’s Lightning socket. The training Mac connects by USB to the Raspberry Pi Debug Probe. Its UART leads carry commands and clock replies between the Mac and the Pico, and its SWD leads provide board diagnostics. The Pico sends touch reports to XR2 over the adapter. The Mac records XR2 over paired Wi-Fi. Seeing the Debug Probe on the Mac confirms only the first USB link. A disarmed clock reply confirms that the Pico itself is answering.

The camera-free route runs the ordinary signed marker helper, native recording and a bounded Apple Instruments recording of display events. In the first admitted Pico run it connected 2,694 actual game presentations to the native movie and qualified three disjoint training episodes. Keep a complete rolling WDA control on the collection Mac for the preflight. Each Pico recording supplies its own display timing and touch anchors. [Physical measurements](../research/experiments/XR2-FRAME-GENERATIONS-20261128.md)

For one bounded smoke, add these arguments to the existing timed campaign command.

```bash
--max-captures 1 --touch-anchors --marker-helper "$HELPER_BUNDLE" \
--display-cadence-qualification "$ROLLING_WORKSHOP_DIAGNOSTIC"
```

To reproduce a rolling control's measured frame range and error from its original files, run the diagnostic offline.

```bash
PYTHONPATH=src:scripts/ops python scripts/ops/probe_xr2_frame_witness.py \
  --analyze-only --method rolling-reentry --out "$ROLLING_WORKSHOP_DIAGNOSTIC"
```

The collector records a single WDA push in the prelude. When the rolling game resumes, distinctive pauses in its display refreshes can identify exactly which native images were on screen. The 42-second plan preserves the five human-derived sequences, five random sequences and their finger assignments. Only Pico reports from the planned training intervals supply labels. The export checks each recording's own game images, display events, same-boot UIKit anchors and USB receipts. Campaign registration requires separate 120-, 300- and 600-frame episodes from the first admitted recording.

The park diagnostic fixes the brightness conversion before the new recording starts.
Only a park qualified with the tagged BT.709 diagnostic uses
`stock-absolute-held-swap-phase-v3-bt709-full`. It compares the brightness of
the tagged sRGB dispatch screenshot with the native full-range BT.709 luma
plane on the same grid in the same request interval. Missing or conflicting
tags fail the check. The four-level brightness limit, physical clock checks,
bookends and 5 ms budget are unchanged. Replay the original profile recorded
in each witness. Never try another conversion after a rejection.

Start the bounded transaction with a fresh instance of the GUI launcher in the training Mac’s existing desktop session. This gave the sender enough time to replenish the Pico queue before its 100 ms watchdog expired. [Rig launcher](../scripts/ops/gui_run/README.md)

The timed player needs the tested Pico firmware. After installing it, wait for XR2 to identify the Pico USB accessory and check eight advancing board-clock replies on the same boot before the neutral-report test. Finish the booking by restoring and verifying the saved firmware. The campaign command itself operates the recorder and player.

The native decoder remains software H.264 with strict original PTS and pixel
checks. For an isolated CPU-contention benchmark, opt into
`TRUESKATE_SWSCALE_THREADS=4` in the capture/admission/packing environment.
This caps the conversion workers, not the physical report cadence. The
automatic scaler remains the default; verify the exact proof and packed
pixels on the rig before enabling it. On the laptop the bounded profile
reproduced the actual proof and label bytes while using less process CPU,
but did not improve single-recording wall time. VideoToolbox was slower
after exact format normalization and is not enabled.

Without a cache, each recording is decoded four times: ffprobe's strict
check, the stock witness in publish, the witness again in `verify_export`
during pack, and the RGB pass. Set `TRUESKATE_NATIVE_DECODE_CACHE` to an
dedicated owner-only directory in the label worker's and campaign's environment
and publish's single PyAV decode also records each frame's PTS, marker code,
layout image, screenshot grid and `pyav-area-rgb24-128x288-v1` RGB. Pack's
`verify_export` then reruns the whole witness and label reconstruction on
those values, and pack copies the same RGB rows. No frame is decoded again,
and every check still runs. Each entry, about 650 MB, is bound to the
movie's SHA-256, the producing code and library versions, and per-array
digests. Any mismatch is an ordinary miss, which decodes as before. Entries
are dropped after registration or a withheld proof, and at most four are
kept. ffprobe remains the one strict pre-cleanup decode: plain PyAV accepted
three of five byte-flipped HEVC files that `-err_detect explode` refused.
With lazy scope grids (`TRUESKATE_LAZY_SCOPE_GRIDS=1`, the rig default) the
entry holds no screenshot grids: publish still decodes only the selected-grid
prefix after its single full pass, `verify_export` reuses the recorded PTS,
marker codes and layout images and rebuilds only those selected grids, and
pack copies the recorded RGB rows (read sequentially, not memory-mapped). The
legacy RGB transform is unchanged and always decodes.

The standard physical cadence is 2 ms. An offline-only fallback for a USB host
stall is a distinct timed firmware build with
`-DPICO_STREAM_REPORT_STEP_US=5000`. This requires its own receiver
qualifications and same-boot anchors; do not use the existing 2 ms receiver
references. To make a separate, explicitly tagged plan without changing
authored paths, sequence identities or source splits:

```bash
PYTHONPATH=src:scripts/ops python scripts/ops/retime_physical_plan.py \
  --plan "$ORIGINAL_PLAN" --out "$NEW_PLAN" --report-step-us 5000
```

Plans that cannot fit the 5 ms physical grid or packet window are rejected,
not thinned. The IDM query period remains 2 ms; labels use completed USB
report coordinates and estimated phone sample times. Until this profile
passes fresh receiver and stock-game measurements, use 2 ms.

### Qualify the optional 5 ms phone build (only if the 2 ms booking fails)

Prepare separately from every admitted 2 ms run. The preflight tool preserves
original plan bytes and source splits, rejects incompatible plans rather than
coalescing vertices, and generates the approved 17-contact, 15-second moving
pairs receiver plus an optional reviewed-motion helper and four-tap anchor:

```bash
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/prepare_pico_5ms_qualification.py prepare \
  --stock-directory "$FRESH_COMPACT_2MS_PLANS" --out "$FALLBACK_PREP"
```

Use the same verified RP2350/Pico 2 target, Arduino-Pico 4.4.4 and TinyUSB
settings as the working 2 ms phone image. The board is **not** the older
RP2040 Pico target used in the historical Mac-only bench. Confirm the prior
build's FQBN and core on the collection Mac before selecting its existing
`rp2040:rp2040:rpipico2:usbstack=tinyusb` target. Build in a new directory:

```bash
FLAGS='-DPICO_STREAM_CDC_TELEMETRY=0 -DPICO_STREAM_ADMISSION_BENCH=0 -DPICO_STREAM_UART_BAUD=1000000 -DPICO_STREAM_OPTICAL_MARKER=1 -DPICO_STREAM_DISTINCT_INACTIVE_IDS=1 -DPICO_STREAM_OMIT_NEUTRAL_REPEATS=1 -DPICO_STREAM_REPORT_STEP_US=5000'
arduino-cli compile --fqbn 'rp2040:rp2040:rpipico2:usbstack=tinyusb' \
  --build-property "compiler.cpp.extra_flags=$FLAGS" \
  --output-dir "$FRESH_BUILD" hardware/pico_stream
```

Do not enable Mac-only CDC or admission-bench telemetry on the phone. Preserve
the 500 µs physical lateness cap, source freshness, watchdog and all receipt
checks. Keep the previously verified **full 4 MiB original flash image** and
its digest; if the 2 ms candidate remains active, also retain its exact full
readback. Use the same exclusive rig reservation, verified RP2350 SWD target,
OpenOCD binary and configuration from the last successful physical transaction
(no Debug Probe update). Confirm disarmed clock/phone accessory and idle
recorder before installing or restoring. For the approved target only, the
existing OpenOCD command prefix is the CMSIS-DAP interface, RP2350 target and
1,000 kHz adapter speed. Its commands are:

```text
init; reset halt; flash read_bank 0 {FULL_READBACK.bin} 0 0x400000; reset run; shutdown
program {FRESH_BUILD/pico_stream.ino.bin} 0x10000000 verify reset exit
program {ORIGINAL_FULL_4MIB.bin} 0x10000000 verify reset exit
```

The first is a read-only-flash backup (with a target reset); the second
installs the explicitly authorized candidate; the last is rollback. Do not
execute them as a contiguous command: qualify between installation and
rollback. Before either write, verify the saved original is exactly 4,194,304 bytes
and matches its previously measured SHA-256. Before installation, confirm the
current full readback matches its own expected image (which can be the 2 ms
candidate, not the original). After rollback,
independently read all 4 MiB again and compare byte-for-byte with the original;
then confirm both the phone accessory and eight advancing disarmed clock
replies. Always restore using the saved full original, not just a candidate
binary's prefix. If the target/port/backup identity changes, stop.

After the candidate boots, verify the phone accessory and eight advancing
1 Mbaud disarmed clock exchanges. Run three bounded all-up 10-second trials
through the existing GUI launcher with separate output paths:

```bash
"$PYTHON" scripts/ops/play_pico_kickflip.py --trajectory timed --report-step-us 5000 \
  --neutral-seconds 10 --port "$PORT" --baud 1000000 --evidence-output "$NEUTRAL_RECEIPTS"
```

Each must pass, with all reports submitted/completed, no down reports or raw
lifts and exact timed receipt verification. Use another disarmed clock check
after each. Next run the fresh signed native helper (one bounded reservation):

```bash
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/xr2_touch_timeline/run_helper_pilot.py \
  --out "$FRESH_RECEIVER" --plan "$FALLBACK_PREP/receiver-moving-pairs-5ms.json" \
  --run "$UNIQUE_RUN" --path-mode timed --qualification --helper "$HELPER_BUNDLE" \
  --port "$PORT" --phone-ip "$PHONE_IP" --rsd "$RSD_HOST" "$RSD_PORT" \
  --tunnel-python "$TUNNEL_PYTHON" --cleanup-python "$CLEANUP_PYTHON" \
  --scene-ops "$PWD/scripts/ops" --attachment-directory "$ATTACHMENTS" --pause-file "$PAUSE_FILE"
PYTHONPATH=src:scripts/ops "$PYTHON" scripts/ops/prepare_pico_5ms_qualification.py check-receiver "$FRESH_RECEIVER"
```

This must independently establish actual USB changes and lifts, all matched
UIKit samples, normalized geometry and direct-clock movement bounds for all
six permitted one- or two-active-contact layouts. Do not test triples, which
have not been qualified on XR2. A passing helper is not yet accepted game
data. Start only a fresh, bounded native stock smoke with one retimed 5 ms
plan, the normal display-witness qualification and touch anchors enabled.
The collector creates both own-boot four-tap anchor plans at 5 ms. Export
with **only fresh 5 ms receiver evidence**, the usual 5 ms/2% admission
bounds and all native-frame and source-split checks. Retain the actual USB
completion timestamps, not the authored sample grid: IDM's output
query spacing remains 2 ms. Require the normal smoke and clip admission
before bulk fallback. A new 5 ms camera/game setup cannot retroactively
qualify an existing 2 ms recording; preserve previous campaign IDs, raw
files and receiver references separately rather than relabelling them.



After capture, set `CAMPAIGN_OUT` to the original campaign directory, `CAMPAIGN_MANIFEST` to its input manifest and `EVIDENCE_ROOT` to the directory containing the four signed-helper receiver runs. Rebuild the timed labels from the first recording and register its episodes offline.

```bash
export PYTHONPATH=src:scripts/ops
python -m xr2_timed_paths.export_game_labels "$CAMPAIGN_OUT/reviewed-train-044" \
  --receiver "$EVIDENCE_ROOT/receiver-01" --receiver "$EVIDENCE_ROOT/receiver-02" \
  --receiver "$EVIDENCE_ROOT/receiver-order-01" --receiver "$EVIDENCE_ROOT/receiver-reviewed-motion-02" &&
python scripts/ops/run_timed_pico_campaign.py --manifest "$CAMPAIGN_MANIFEST" \
  --out "$CAMPAIGN_OUT" --admission-only
```

A successful registration writes `reviewed-train-044/admission.json` with the three episode ranges. Its IDM loader input is `reviewed-train-044/admitted-bundle/bundle.json`. Copy the complete admitted bundle to use the same bytes on another machine. To reproduce admission from raw evidence on that machine, run both commands there. On the first Pico recording, the laptop and training Mac recovered identical training targets, frame times and episodes. Rounding in the clock fit and differences in the decoded RGB arrays gave the two bundles different digests.

## Time a stock Pico recording with ReplayKit

First run the separate moving Workshop diagnostic with the same signed extension and a simultaneous native recording. Keep the diagnostic folder on the collection Mac with its raw packets, original movie, marker log and acknowledged push. The normal collector replays those original observations before starting. Each new stock recording then supplies its own evidence. [Diagnostic setup](../scripts/ops/xr2_timed_paths/replaykit/README.md)

For a single timed capture or bounded campaign, add the following options to the existing command.

```bash
--touch-anchors --marker-helper "$HELPER_BUNDLE" \
--replaykit-config "$STAGE/Witness/WitnessConfig.plist" \
--replaykit-qualification "$MOVING_DIAGNOSTIC" --in-app-picker
```

After the opening touch anchors and disarmed Pico clock check, the collector opens the system picker. With the verified XR2 sheet saved locally, pass `--start-broadcast "$VERIFIED_SHEET_PNG"` to tap **Start Broadcast** and verify the extension’s reply. Manual start is available at `waiting-for-operator-broadcast`. The default consent wait is 90 seconds. Omit `--in-app-picker` to use Control Center. The one-minute source limit starts at actual broadcast launch. The 52-second gesture plan and closing marker must fit within both recording budgets. On the board’s confirmed disarm, the collector captures the closing marker and requests the native stop before serializing USB receipts.

If the recording clocks leave too little time for the default 52-second plan, prepare an optional 42-second copy offline. The input must be an existing 50:50 plan with five complete sequences in each training block.

```bash
PYTHONPATH=src python scripts/ops/compact_timed_pico_plan.py --plan "$original_plan" --out "$new_plan"
```

Use the new plan path in a separate finite campaign row. The converter moves whole sequences on the 2 ms Pico report grid, keeps the 18 calibration sweeps and checks for disjoint nominal windows of 600, 300 and 120 frames. Physical admission still depends on the recorded clocks, frames and receipts.

If strict physical timing holes prevent the first 600-frame smoke clip, an
explicit asymmetric profile gives the first training interval 14.0 seconds
and the second 7.9 seconds while retaining exactly the same 42-second total,
18 calibration paths, five human-derived and five procedural sequences, and
all within-sequence gestures. It tries a finite deterministic partition of
complete chronological sequences, then requires the existing mixed-length
nominal check. The ordinary symmetric compact profile remains the default.

```bash
PYTHONPATH=src:scripts/ops python scripts/ops/compact_timed_pico_plan.py \
  --plan "$original_plan" --out "$asymmetric_plan" --profile compact-42s-asymmetric-smoke
```

Select the new path only for a new, unattempted campaign row. Never replace an
attempted row's original plan or identity; if authorized to make a 5 ms plan,
compact the original 2 ms plan first and use the separate retiming command
above on the compact output. A larger nominal window is not a guarantee of
physical admission and changes no timing, contact, frame or episode gate. An explicit continuous stock
profile instead uses one 40.6-second training interval in the same 42-second
capture. It omits the 18 old in-game optical calibration sweeps only because
the stock exporter now independently proves the display clock and phone touch
time from each recording’s own marker bookends, signed helper taps, board/phone
exchanges and actual USB receipts. It requires that exact stock route and
same-run touch anchors; legacy or missing evidence is refused.

```bash
PYTHONPATH=src:scripts/ops python scripts/ops/compact_timed_pico_plan.py \
  --plan "$original_plan" --out "$continuous_plan" --profile compact-42s-continuous-stock-v1
```

The converter preserves every complete reviewed/procedural training sequence,
all within-sequence timing and geometry, and the 50:50 mix. Retiming for the
qualified 5 ms physical receiver is a separate explicit step. Use only new
unattempted recording IDs; existing campaign receipts and labels stay intact.

Run the ordinary `xr2_timed_paths.export_game_labels` command with the calibrated receiver folders. It rechecks the source and native marker fits and matches uniquely identifiable adjacent game frames. It reports each clock difference, observed frame rates and supported native spans. An observed disagreement above the timing limit rejects the recording. A missing packet or missed refresh removes the affected span. Packing repeats the calculations from each stock recording’s original files. The existing contact, timing and path limits still apply. Physical ReplayKit/native coexistence and admission on a complete 52-second XR2 stock run require measurement.

## IDM command recovery campaign (Explore)

Current bounds and measured results are in
[the campaign record](../research/experiments/M1-COMMAND-RECOVERY-20261027.md).
Use the main checkout's `.venv` Python from the session worktree. All `RUN` paths
below must be absolute evidence paths. Existing corpora, splits and teachers stay
unchanged; this campaign indexes new clips and initializes from the existing MVP.

- Diagnostics on the rig: `scripts/collection/short_delivery.py video|helper|retrieve`
  with a new `--root`, operator `--ready-note` for Inbound, and the verified helper
  receipt for helper/retrieval. It uses temporary loopback Appium transports and
  existing WDA. Never rebuild a healthy WDA to run it.
- Before capture: `scripts/idm/command_corpus.py plan --total 2600
  --settings-note 'operator-confirmed settings' --out RUN/assignment.json`.
  This refuses to overwrite session assignments. `size --help` quotes measured
  throughput, RAM, compute and remaining per-phone allowance.
- Each confirmed park: `scripts/collection/command_recovery_coordinator.py
  --evidence RUN --park 'Skatepark: Inbound' --ready-note 'operator confirmed'
  --stage /absolute/staged/source --source-commit REV --max-batches 12`.
  It closes owned phone sessions, admits on the laptop, verifies returned clips,
  and bounds the unverified backlog. Original videos stay on the rig.
- Index only completed equal quotas: `scripts/idm/command_corpus.py freeze
  --corpus RUN/corpus --assignment RUN/assignment.json --out RUN/manifest.json`.
  A shortfall writes a quota report and refuses the training index; surplus and
  rejections remain outside the selected rows.
- Stream selected frames: `scripts/idm/stream_command_bundle.py --corpus
  RUN/corpus --assignment RUN/assignment.json --out RUN/bundle-staging`.
  Repeat after more completed sessions. Finalize with `--manifest RUN/manifest.json
  --ledger RUN/costs.json`; only uploaded disposable arrays are removed locally.
- `scripts/idm/train_command_recovery_modal.py --help` requires the aggregate
  ledger, both delivery checks, complete calibrated game review, an explicit runtime
  cap and the initialization checkpoint's models-volume path. It selects on new
  validation and consumes only the selected model's new test split once. A diagnosed
  resume uses `--resume` and a new charged attempt ID with the identical source/recipe.
- `scripts/policy/compare_command_teachers.py --legacy OLD --endpoint-teacher NEW
  --sources EXPERT.mp4 --out RUN/relabel-comparison` explicitly loads the validated
  new teacher. `--diagnostic-candidate` permits comparison of an unadopted candidate
  without approving it for the policy. Both modes preserve existing labels/reviews.

The epoch-46 loader remains the policy's default. Never infer new rig/cloud authority
from these commands; use the session's approved campaign budget and finite bounds.

### Recursive IDM skateboard and park provenance

`config/skateboards.json` contains the seven immutable XR2 equipment slots; the operator disabled slot 5 owing to
a suspected iPhone 11–XR sync issue.
New timed campaign rows use integer `skateboard` and canonical `park` names,
plus a settled-view `park_reference`. The selector generates a fresh per-recording
skateboard reference immediately after confirming the equipped slot, so natural
wear does not require another catalogue entry.
The campaign has a top-level `quotas` list in park order, then ascending slot,
with entries `{ "park": "Skatepark: Inbound", "skateboard": 0, "clips": 9 }`.
Plan enough distinct seeds within each quota block. Admission (rather than
an attempted recording) advances the count. A completed block skips its unused
plans. The first 50 have nine clips each for slots 0 and 1 and eight each for slots 2, 3, 4, and 6.
The full campaign must explicitly supply its approved quotas.

The fixed-coordinate selector uses the calibrated XR2 portrait layout
in `config/xr2_fixed_selector.json`. The board route homes ME vertically,
makes six rightward linear gestures to slot 00, then performs the recorded number of
leftward linear gestures and taps the fixed SELECT position. The park route uses
Show: All and ten downward linear gestures before its calibrated upward sequence.
Neither route interprets screenshots. The profile is tied to the current
menu order and viewport; do not assume it applies to another device.
Before starting, manually verify the game, Show: All filter, selected
skateboard and park, and ensure the list is within the calibrated range.
Seed the exclusive state with `scripts/ops/fixed_scene_selector.py
--profile ... --state ... --seed-park ... --seed-skateboard ...`.
A known same-slot transition skips SELECT (which would open EDIT);
interrupted input invalidates state. Re-seed after external manipulation.
The bounded rig-local `scripts/ops/qualify_fixed_scene_selector.py` saves
raw evidence for the 91 agreed directed cases and four combined checks.
Only manually checked results count as passes; the earlier OCR selector's
reports do not qualify the new routes. A partial park profile cannot
authorize collection. The campaign accepts `--selector-profile`,
`--selector-qualification`, `--selector-state`, and `--rig-owner`.
Selection artifacts are bound to capture receipts and labels. Historical
`deck` records retain their meaning. Skateboard metadata is not an input
to the model.

Menu qualification is distinct from gameplay/timing qualification. Collection
stays paused until explicitly authorized; all existing recording and timing
admission gates continue to apply.

### V4 cumulative timed IDM

Set `TRUESKATE_IDM_DATA_VOLUME` to the volume holding the verified V3 compact bundle.
Use one private `LEDGER` for **all** V4 Modal operations; the total reserve, including CPU staging,
is US$25. Record the actual invoice and available credits separately. For each compact tranche
the storage owner supplies its verified bundle digest and independent archive receipt.
With the main checkout's Python, from the V4 training worktree:

```sh
export PYTHONPATH=src
"$PYTHON" scripts/idm/v4_stage.py --ledger "$LEDGER" stage --storage-release "$STORAGE_WORKTREE" --bundle-hash "$TRANCHE_DIGEST" --expected-index "$INDEX_SHA"
"$PYTHON" scripts/idm/v4_stage.py --ledger "$LEDGER" assemble "$V3_DIGEST" "${TRANCHE_DIGESTS[@]}"
```

Build the finger file from the final recordings before training. It marks each board touch
`index`, `middle` or `undefined`; only operator reviews make a finger known. Rerun it after each
labelling export or new tranche. Execution labels and bundle digests do not change.

```sh
"$PYTHON" scripts/idm/build_finger_labels.py --bundles "$V3_BUNDLE" "$V4_LABELS" --plans "${PLAN_ROOTS[@]}" \
  --review "$ROLE_REVIEW/role-assignments.json" --touch-batches "$FINGERS"/batch-* \
  --sources "${IDM_LABEL_ROOTS[@]}" --movies "$FOOTAGE/recordings.json" --paths "$V3_LABELS" --out "$FINGERS/finger-labels.json"
"$PYTHON" -m trueskate_ai.policy.scene.finger_touches --catalogue "$FINGERS/catalogue.json" \
  --previous "$FINGERS/batch-01" --out "$FINGERS/batch-02"
"$PYTHON" -m trueskate_ai.policy.scene.finger_review --touches "$FINGERS/batch-02"
```

The second command picks a labelling batch and the third opens it. Validation touches hide the IDM's guess.
With finger labels, event F1 ignores the finger, and `validation.fingers` reports the finger choice on
reviewed touches. Do not compare that F1 with the older per-track numbers.

Run the operator clip audit, record the return/export and compare the warm start against V3
on the final validation set. Use the grown V3 epoch-15 checkpoint. Reserve the first L4
segment with `train_trick_modal.py train --timed --unique-windows --finger-labels "$FINGERS/finger-labels.json"
--approved-budget-usd 25
--budget-ledger "$LEDGER" --epochs 60 --patience 10 --onoff-weight 10 --lr 1e-4
--init "$INIT" --baseline "$V3_RUN/best.pt" --run "$RUN" --bundle-hash "$FINAL_DIGEST" --job-file "$JOB"
--max-seconds "$SEGMENT_SECONDS"`. Each job runs at most 12 hours. For a further segment
set a fresh job receipt, use the same ledger, run, flags and bundle, add `--resume`,
and reserve only seconds that fit the remaining gross ceiling. Include prior CPU
reservations and the per-call allowance. Epoch-level early stopping uses the entire resumed history.
A run interrupted mid-epoch repeats that epoch from the latest complete checkpoint.

### V4 finite collection and Drive handoff

Use the [bounded V4 campaign procedure](V4_CAMPAIGN.md) for a new approved run.
It covers the laptop packet, independent outage alert, XR2 service checks,
restarting safely and verifying a closed archive. The commands below describe
the underlying collector and manual fault investigation.

The staged four-plan Inbound transaction uses the pinned five-park release.
For later rounds that use the expanded selector set `TRUESKATE_PARK_PROFILE=round4`
in the isolated release environment and run the existing full selector and per-park
cadence qualification with `config/xr2_fixed_selector_round4.json`. Count only
qualified parks when calling `build_v4_tranche.py`. A pair of menu screenshots alone
does not establish the timing qualification.

The December 12 ten-park profile uses the Show All filter with separate tabs.
Start with the All list at the top and verify the first two entries are Paris
and Skateboard GB 2024. Keep that tab at the top throughout the run. The SLS and
Real tabs home to their first entry. The True Skate tab homes to the bottom,
then moves back one measured distance for Double Infinity and Inbound. The
selector never reads pixels to choose a route. Stop if the list or viewport
changes or a button moves outside the measured layout. Use fresh qualification
evidence for all 204 cases and four combined checks after a profile change.

Generate all-random plans with `build_long_recording_plans.py procedural --procedural-only`
and the 155-second profile. For human plans use `recursive_teacher_replay.py propose` and
`build_long_recording_plans.py convert` with the matching `--teacher-version v2|v3`.
V3 replays follow the decoded path with a few lines (`replay_fidelity.method: smoothed`), because an
exact copy does not fit the 5 ms report grid. `propose`, `convert` and `build_v4_tranche.py` all refuse
a pool whose replayed board contacts barely move. This includes every V2 pool.
`v4_replay_sources.py` prepares V3 replay inputs after the complete human label export.
For reserve plans, supply a fresh template seed range and pass the previous short
proposal index to `propose --prior-proposals` to preserve excerpt and seed diversity.
`build_v4_tranche.py` consumes the qualified park references, indexes, checkpoint identities
and previous closed handoffs and writes a finite manifest and the referenced plans.

The optional `TRUESKATE_WDA_FOREGROUND_TAKE` setting takes one exact recording
directory name in the isolated collector. During that playback only, the guard
can reuse one HTTP connection. Every poll still sends a new read of
`/wda/activeAppInfo` after the usual half-second wait. A timeout, broken
connection, unreadable response or different foreground app stops play without
a retry. By default the receipt contains only connection and poll counts
and the maximum reply time. Leave the setting unset for the original
transport. No menu, recording or dispatch commands use this connection.

A separate diagnostic requires `TRUESKATE_WDA_FOREGROUND_TIMING_TAKE`
to match that same single recording name. After playback and guard shutdown,
the existing counts event can include up to 360 host-monotonic request start
and response-read end pairs in seconds. An absent end is recorded as null.
The omitted count covers any later requests. These intervals describe the
client, with no phone-side execution timestamp. They do not authorize a
capture or affect independent timing or admission decisions.

At handoff, keep the collector lease and pause the campaign after the native exports finish.
When named label or pack reservations remain, or an interrupted callback left partial
quota counts, give the closure command
`--settle-from <transaction>/command-base.json --settlement-audit <new-directory>`.
It runs the ordinary offline label and packing checks, then calls ordered admission
with `--admission-only` while the campaign stays paused. The audit retains the ledger
before and after that callback. At the end of a capture tunnel, let its workers and connection
exit. If a named stopped take still needs native finalization, use `finalize_saved_batch.py`
through the GUI launcher with the original command base and native export config, a new
connection directory, and the owned capture root and manifest. This opens a fresh tunnel,
checks the exact stopped take and runs the standard native verification and cleanup.

If a new hardware fault stopped the capture wrapper during a concurrent export,
verify the stock restore and disarmed probe first. Under the paused lease,
`settle_v4_tranche.verified_recovered_stop` checks both stop reports, the exact
withheld recording, its recovery proof and the native status of earlier takes.
On success use the normal offline settlement above. A failed check requires
inspection. A cap still requires the operator's decision before more captures.

Run `close_v4_tranche.py` through the rig GUI launcher with the manifest, capture root,
output folder, teacher identities, owner, and verified firmware restore and clock receipts.
Keep handoff.json and pass its manifest/ledger digests, complete admitted ID list and compact
bundle path/digest to the storage owner. Release the rig for exclusive archive. Retain
withheld takes, qualifications, diagnostics and human footage. Resume in a fresh unique
campaign root after storage returns its receipts and releases the rig. A closed ledger is
immutable. Take the next quota from actual admitted clip counts.
Check the collector postflight's `progress.stop` before automatically handing the
rig to the next collector. A hardware or smoke cap requires the operator's decision.

The default two-take wrapper drains the last saved movie separately on a fresh
tunnel. For a bounded overlap trial, `next_batch_movie` in
`finalize_saved_batch.py` checks the exited supervisor, exact saved bytes, raw
evidence, reservation, worker, remaining time and disk budget. A returned ID may
go only to the immediately following ordinary two-thread native worker. Verify
its finalization after that batch. If no next batch starts, call `finish_saved`
for the named pending work. A failed check blocks dispatch. All checks for
native decode, exact cleanup, timing, quota and training admission still apply.

### Review the archived V4 training clips

After the last handback, use the local collector results, storage releases, compact
`bundle.json` files and storage queues. Repeat the four arguments to `--tranche`
in collection order for every closed tranche. Set `PYTHONPATH=src:scripts/ops`
and `TRUESKATE_PARK_PROFILE=round4`. Use the main checkout's Python.

```sh
"$PYTHON" scripts/ops/v4_review.py --seed "$SEED" --count 50 --out "$AUDIT" \
    --tranche "$RESULT" "$RELEASE" "$COMPACT_MANIFEST" "$QUEUE"
```

The command checks the archive indexes, admission digests, labels, timing,
splits and original frame spans before sampling uniformly across clips.
The private `audit-plan.json` lists one restore per selected movie. Give storage
the key and expected index hash for each `clip-audit` restore to a single empty
root on an unmetered connection. Leave training arrays on Drive.

Repeat the same command with `--restored "$RESTORED_ROOT"` to check all the
selected native inputs and reproduce each movie's full re-cut, including the
25 ms same-finger rule. Use the resulting `admitted.txt` and `episodes.json`
in the native timed reviewer with `--episodes` and the same count. The selection
is already random. Omit the viewer's optional second draw. The viewer
checks the re-cut list against each recording before opening.
Save the operator's exported decisions before launching training.
