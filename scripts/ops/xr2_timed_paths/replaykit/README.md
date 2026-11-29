# Phone-timestamped ReplayKit probe for XR2

XR2 was measured running iOS 18.7.10 (22H374). On this OS a system broadcast upload extension receives a video sample buffer with its source presentation time. The sample handler records the original CMTime numerator, timescale, epoch and flags. It stores callback uptime separately. The source clock's relationship to the displayed image is an experimental question. [Apple sample handler](https://developer.apple.com/documentation/replaykit/rpbroadcastsamplehandler) · [Apple Core Media presentation time](https://developer.apple.com/documentation/coremedia/cmsamplebuffer/presentationtimestamp)

## Build and provision

Use a fresh private stage. Set the existing signed marker helper's base bundle ID and the training Mac's numeric private Wi-Fi address. The build embeds a random 128-bit token shared only with that receiver. Keep the stage outside Git. The two targets share their build and marketing versions.

```sh
"$PROJECT_PYTHON" scripts/ops/xr2_timed_paths/replaykit/stage.py \
  --out "$STAGE" --helper-bundle "$HELPER_BUNDLE" --build-version "$HELPER_BUILD" \
  --receiver "$RIG_LAN_IP"
xcodebuild -project "$STAGE/TouchTimeline.xcodeproj" -scheme TouchTimeline \
  -configuration Debug -sdk iphoneos -destination 'generic/platform=iOS' \
  -derivedDataPath "$STAGE/build" CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO build
```

Before installing, retain the original signed marker helper, its profile and a successful device-identity/signature check for rollback. The generated Xcode project embeds `$HELPER_BUNDLE.FrameWitness` in that same marker app. Both targets require matching development profiles for XR2, with the same Team ID. Use the rig's usual Xcode GUI Personal Team signing. The nested extension needs its own bundle ID and profile. The previous three valid profiles covered the helper, its UI tests and WDA. Installation replaces the helper host in its existing slot and may still reach Apple's free provisioning limits. Preserve other apps and profiles. This probe uses the local network and requests no App Groups entitlement. Inspect the signed extension, its embedded profile and the containing app's sealed signature before installation. After the run, reinstall the original signed helper and check its normal signed clock reply.

Use `--build-version 8` for the surface timing diagnostic. Its authenticated start announces `buffer_metadata=surface-clock-v1`. Each video packet retains the original PTS fields, callback uptime, orientation, pixel format, marker samples and image grid. It also carries these raw observations.

| Field | Meaning |
| --- | --- |
| `output_pts`, `duration` | Core Media output presentation timestamp and original sample duration, each stored as `[value, timescale, flags, epoch]`, including invalid times. |
| `size` | Raw pixel buffer width and height before orientation, or `null` if the sample has no image buffer. |
| `surface` | `[IOSurfaceID, seed_before, seed_after]`. The seed reads bracket the grayscale sampling and its read-only lock. A buffer without IOSurface backing yields `null`. |

An IOSurface ID identifies a backing allocation. The seed can reveal a change to that allocation. Establishing when its image was displayed still requires the logged presentation markers. The end packet counts local encoding/size failures and socket send errors observed before ending. Receiver sequence gaps also include transit loss. Older streams omit the added fields. [Apple IOSurface reference](https://developer.apple.com/documentation/iosurface/iosurfaceref) · [Apple output PTS](https://developer.apple.com/documentation/coremedia/cmsamplebuffergetoutputpresentationtimestamp(_:))

For the build-10 comparison, stage with `--build-version 10 --delayed-read-ms 10 --paced-markers`. Use the new signed config with the matching receiver. The build sends the original fingerprint first. It releases the pixel lock, sleeps until the target measured from callback entry, then reads the same sample buffer again. Its second read must begin at or after the target and finish within 12 ms of callback entry and before broadcast expiry. A late wakeup is recorded as missed. A read that started on time and finished late retains its pixels with an overrun status. ReplayKit delivers buffers sequentially, so the extra wait may change the callback cadence. Inspect the source PTS gaps for this run. [Apple sample buffer lifetime and delivery](https://developer.apple.com/documentation/replaykit/rpbroadcastsamplehandler/processsamplebuffer(_:with:))

The authenticated start advertises the delayed-read target. Extra datagrams reuse the original UUID, callback sequence and raw source PTS. The receiver saves them in `broadcast/read-pairs.jsonl`, alongside the ordinary `samples.jsonl`. Each side record carries the actual beginning and end of both reads in phone uptime. Completed reads include the delayed surface ID, seeds and the complete grayscale fingerprint. The end record counts attempted, sent, failed and expired paired datagrams. Compare retained pairs with:

```sh
PYTHONPATH=src:scripts/ops "$PROJECT_PYTHON" -m xr2_timed_paths.replaykit.compare_reads \
  --broadcast "$NEW_RUN/broadcast" --phone-log "$NEW_RUN/phone.jsonl"
```

The report binds the helper log to the stream, scores opening and closing using the logged Metal presentation time, and compares all original frames with the subset having on-time pairs. It exposes repeated, reversed and skipped marker IDs, unadjusted presentation-to-PTS differences, clock holdouts, source gaps and sender/receiver losses. Omit `--phone-log` to inspect transport and read timing when helper bookends are unavailable. This experiment produces timing diagnostics only.

## Run one measurement

In a free booked slot, start unlocked in the saved Workshop scene. Use the private config from the installed build. The command opens the signed **Touch Timeline** app on XR2. Once the rig reports `waiting-for-operator-broadcast`, tap the circle below **Tap the circle, then Start Broadcast.** Confirm **Start Broadcast** on the iOS sheet. After an authenticated start, the rig opens the marker page inside the running picker app, then returns to Workshop for the game interval. The extension ignores audio and sends 18 marker intensities, a 20×32 grayscale grid and timing metadata to the registered local rig for at most 60 seconds. The UDP receiver checks the phone address, private token and broadcast UUID. It reports missing packets.

```sh
PYTHONPATH=src "$PROJECT_PYTHON" scripts/ops/probe_xr2_replaykit.py \
  --out "$NEW_RUN" --config "$STAGE/Witness/WitnessConfig.plist" \
  --marker-helper "$HELPER_BUNDLE" --runner "$ORDINARY_WDA_RUNNER" \
  --phone-ip "$XR2_WIFI" --defer-control \
  --tunnel-python "$TUNNEL_PYTHON" --cleanup-python "$CLEANUP_PYTHON" \
  --in-app-picker --operator-wait 1800 --attachment-directory tmp/Attachments
```

The rig's Wi-Fi control connection lasts at most 15 minutes. In deferred mode the UDP receiver listens through the operator's wait. The probe uses one short control connection to show the picker and a fresh one after the authenticated start to acquire the movie. A supervisor opening the picker can use the session in `picker-session.json` and acknowledge the checked sheet in `picker-shown.json` with schema `xr2-picker-shown-v1` and the same `session_id`. The opening phone-clock exchanges determine how much of the one-minute broadcast remains for the native recording and guarded push.

For an operator-authorized bounded run, add `--start-broadcast "$EVIDENCE/replaykit-sign-01/phone-picker-deferred-06/sheet.png"` with `--in-app-picker`. The existing supervisor or operator opens the circular launcher. The probe checks a fresh portrait screen for the heading, “XR2 Frame Witness”, its selected checkmark and the exact “Start Broadcast” button against the retained verified image. It uses the capture-owned WDA session for one normal tap. The same option is available to the stock collector and campaign. The exclusive `broadcast-start-intent.json` records the attempt. On a changed sheet or uncertain tap response the ordinary manual start remains available for the original wait period. The authenticated receiver's first stream packet confirms that the broadcast started.

Run this source-only measurement first on the rebuilt helper. The rig switches the running picker into Metal marker mode through a one-use request bound to that process. A cold helper, old build or ended broadcast cannot pass the changing-marker check. Inspect the opening and closing source transitions and held-out phone-clock residuals. When that measurement passes, add `--native --one-workshop-push "$VERIFIED_WORKSHOP_REFERENCE"` in a fresh run directory. The paired measurement requires four fresh, advancing marker codes before native recording and four more after the recorder starts. The guarded push follows a separate Workshop scene check. Preserve the raw `broadcast/samples.jsonl`, helper log, native movie, UUID and original timestamps. If native capture fails, reconcile that recording before another attempt. Apple documents capture availability constraints when another recorder is active. [Apple recorder availability](https://developer.apple.com/documentation/replaykit/rpscreenrecorder/isavailable)

## Evaluate the evidence

```sh
PYTHONPATH=src:scripts/ops "$PROJECT_PYTHON" -m xr2_timed_paths.replaykit.analyze \
  --samples "$NEW_RUN/broadcast/samples.jsonl" --phone-log "$NEW_RUN/phone.jsonl" \
  --native-run "$NEW_RUN"
```

Omit `--native-run` for a standalone measurement. The analyzer pairs adjacent source-marker changes with the helper's logged Metal presentation on both sides of the game. It fits source PTS on the outside thirds of each bookend and scores the reserved middle thirds. The native movie has its own checked marker fit. During game motion, it searches the original movie for each sampled grayscale grid, checks uniqueness and consecutive frames on both paths, then adds the observed clock difference and both held-out maxima. The report lists each comparison, the count within 5 ms, and missing packets. Too few measured transitions, ambiguous game pixels, unsupported formats, pauses, changed CMTime epoch or a missing end prevent a positive diagnostic. A successful diagnostic still requires integration and verification across a complete training window before this source can admit a label.
