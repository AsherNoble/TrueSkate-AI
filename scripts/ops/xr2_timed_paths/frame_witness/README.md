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
