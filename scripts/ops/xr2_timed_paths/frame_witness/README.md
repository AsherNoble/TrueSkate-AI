# XR2 stock-game screenshot timing probe

The probe records one helper → stock True Skate → helper sequence with zero contacts. Each phase samples up to eight screenshots. The recorder has a 45-second stop deadline. It starts with unlocked foreground True Skate, the installed Metal-marking helper, an idle recorder, a verified paired XR2 tunnel and the usual attachment cleanup interpreter. The ordinary rig recorder owns the verified native backup and exact-UUID cleanup. Use a fresh evidence folder.

```sh
PYTHONPATH=src "$PROJECT_PYTHON" scripts/ops/probe_xr2_frame_witness.py \
  --out "$NEW_RUN" --rsd "$RSD_HOST" "$RSD_PORT" --phone-ip "$XR2_WIFI" \
  --marker-helper "$HELPER_BUNDLE" --tunnel-python "$TUNNEL_PYTHON" \
  --cleanup-python "$CLEANUP_PYTHON" --attachment-directory tmp/Attachments
```

With the default `--method instruments`, one developer-service session serially requests a device Mach-clock sample, an Instruments screenshot, and the next Mach-clock sample. Each pair of device samples bounds the intervening screenshot request including its network transit. Read the raw ticks, scale and hashes in `instruments-frame-witnesses.json`. The diagnostic checks each helper image's marker against the matched native frame's observed presentation interval. It reports independent, unique stock-game matches and adjacent transitions. A static game scene may yield none. Clock widths and native pixel matches are reported separately in `witness-probe.json`. A rig without PyAV can still finish the capture. On a machine with the project's decoder dependencies, run `scripts/ops/probe_xr2_frame_witness.py --analyze-only --out "$RUN"` to compare the saved pixels and regenerate the report. Network transit makes these bounds conservative. They cannot directly be used as in-process screenshot brackets.

For `--method xctest`, the runner takes two `NSProcessInfo.systemUptime` readings immediately around each `XCUIScreen.mainScreen.screenshot` call, then encodes the pixels after the burst. It checks the live recording UUID and foreground bundle on the phone before and after acquisition. Apple supplies the image and PNG data. The observed uptime interval covers the call. The independent Metal-marker check and unique native game transitions must pass to establish that the pixels describe that interval. [Apple XCUIScreenshot documentation](https://developer.apple.com/documentation/xcuiautomation/xcuiscreenshot)

Stage a committed version of the WDA fork in a fresh directory. A separate install uses a registered runner bundle ID, matching signing identity and profile covering XR2. Normal installation follows the project's WDA deployment procedure in an idle test slot. To check the arm64 build without signing or contacting the phone:

```sh
python3 scripts/ops/xr2_timed_paths/frame_witness/stage_runner.py \
  --source "$WDA_FORK" --ref "$DEPLOYED_REF" --out "$NEW_WDA_STAGE"
xcodebuild -project "$NEW_WDA_STAGE/WebDriverAgent.xcodeproj" \
  -scheme WebDriverAgentRunner -configuration Debug -sdk iphoneos \
  -destination 'generic/platform=iOS' -derivedDataPath "$NEW_DERIVED_DATA" \
  CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO build-for-testing
```

For a dedicated signed build, stage with `--runner-id "$REGISTERED_BASE_ID"` and use the matching development team and profile. A healthy ordinary WDA will reject the additional route before any recorder start or app foreground change. The separate diagnostic endpoint is needed only for the in-process measurement. It does not read the game's input callbacks.

## One moving-game measurement

To measure signed in-process acquisition with a moving board, add `--method xctest --one-workshop-push "$VERIFIED_WORKSHOP_REFERENCE"` to the capture command. Start at the same saved Workshop camera position as the existing reference. Once the opening helper screenshots are saved, the probe activates the game, verifies the settled scene, foreground, recording UUID and pause state, and issues one 130 ms push from the filmed kickflip recipe. The push uses WDA for scene motion. The diagnostic records the exact command and acknowledgment and samples the board's coast. No Pico firmware change is needed.

The first game burst contains up to eight screenshots. If any adjacent pair spans at most 10 ms, up to two more short bursts can sample other refresh phases during the same coast. A ±5 ms transition requires two uniquely matched consecutive movie frames and an entire screenshot-pair interval inside the budget around the predicted transition. The existing verifier also checks both helper bookends, at least three transitions and a supported interval between two transitions. Inspect `screenshot-call-widths.json` even if pixel matching fails. The 531–654 ms intervals from the previous Instruments run measured a different API and included transport. XCTest documents neither an acquisition latency limit nor a timestamp for the image itself.

## Record the witnesses during timed Pico playback

After the moving-game probe qualifies this runner, add `--frame-witnesses --touch-anchors --marker-helper "$HELPER_BUNDLE" --runner "$SIGNED_WITNESS_RUNNER"` to the normal timed collector or bounded timed campaign command. Start from the verified park and deck reference. The collector checks the on-device route before the first gesture. Each native recording acquires two helper screenshots at each end. A separate process requests bursts of four game screenshots across both training blocks, starting 750 ms before each block and ending 750 ms after it. It attempts a burst at least every 1.5 seconds. The host clock schedules those requests. Each screenshot carries its own phone-clock bounds, run identity, recording UUID and original PNG.

Inspect `game-witness-schedule.json` for missed slots and `screenshot-call-widths.json` for the measured widths. The recorder still has its 58.5-second deadline. After the Pico acknowledges disarm and drains its final reports, the collector closes the marker and stops the recorder before serializing the USB ledger. Capture success still requires complete matching receipts. The frame verifier checks the saved pixels and PTS before the label exporter can use a span. A ten-second, 600-frame example needs an uninterrupted chain of supported intervals across its whole duration.

## Start the visible PiP clock from the active helper

The native PiP diagnostic uses a separate standalone helper. Stage it with
`build_helper.py --pip-clock --build-version 11` and invoke the bounded probe
with `--method pip-metal` for a zero-game-gesture run. The helper enables its
PiP button once its scene is active, laid out, visible in the key window and
AVKit reports PiP possible. After the eight opening phone-clock replies and
native recorder start, WDA locates the single enabled button and taps it once.
The helper records app state, controller state, delegate events, view geometry
and drawable counts in `phone.jsonl`. Check `pip-button-intent.json`,
`pip-button-result.json`, the three original screenshots and the native movie.
An acknowledged tap records the attempt. The Metal presentation log and decoded
movie pixels establish whether a render reached the recording.
[Apple video-call PiP source views](https://developer.apple.com/documentation/avkit/adopting-picture-in-picture-for-video-calls)

### Check a finite media player over Workshop

The separate `build_helper.py --pip-media-clock --build-version 13` build stages
a sixty-second H.264 clip with one complement-checked code per frame and a
synthetic silent audio track. Use a new private build and the existing helper's
signing and rollback procedure. For one zero-game-gesture measurement run the
normal probe with `--method pip-media --pip-media-asset "$STAGE/PipClockVideo.mp4"
--pip-game-seconds 12`. The observation can be 4–20 seconds. WDA checks the
game before and after each endpoint screenshot and polls foreground throughout.
The visible helper stop button ends playback after the closing screenshot.

The analyzer checks every source frame against its original PTS and the asset
digest from the installed helper. It matches both game screenshots to their
native frames using the visible code, distributed pixels outside the PiP window
and independently calibrated phone-clock exchanges. The separate primary Metal
strip sits at 72% of screen height in the media build. The report compares
native time with the AVPlayer item/host timebase in opening, verified game and
closing intervals. It tests a fixed timing offset in the opposite bookend and
in the game. Player scheduling provides no physical drawable callbacks. This
probe can report advancing video over the game and always sets training
admission to false. [Apple custom player PiP](https://developer.apple.com/documentation/avkit/adopting-picture-in-picture-in-a-custom-player)

## Check for stock display swaps in Instruments

The training Mac's Xcode 16.2 Metal System Trace template includes display swaps with timestamps, surface IDs and swap IDs. Its command-buffer table also includes the presenting process and surface ID. These fields could tie stock True Skate to display updates. First establish that the phone actually exports both tables.

When Apple CoreDevice reports XR2 connected, use a short exclusive slot with True Skate foreground. The following probe collects six seconds, issues no gesture, and writes raw trace data only under the new private output directory.

```bash
python scripts/ops/probe_xr2_metal_display.py --record --out "$new_private_dir"
```

To inspect an existing one-run trace offline, substitute `--trace "$saved_trace"` for `--record`. The result counts swaps and game command buffers with a present. Xcode's device discovery, tracing, and table export are separate stages. The original XR2 Wi-Fi trace timed out during discovery, and a later check still showed an unavailable Apple tunnel. The working RSD service for phone control does not establish an Xcode trace connection.

A positive table count still requires a join from a game present to the display swap, a trace-clock calibration against logged helper presentations, and a correspondence to specific movie frames. The stock movie contains no swap IDs. These traces are diagnostics and cannot generate training labels by themselves. [Apple Metal performance analysis](https://developer.apple.com/documentation/xcode/analyzing-the-performance-of-your-metal-app) · [Apple render and display tracks](https://developer.apple.com/videos/play/tech-talks/10857/)
