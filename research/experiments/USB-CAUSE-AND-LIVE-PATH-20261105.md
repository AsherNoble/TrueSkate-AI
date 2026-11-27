# USB-CAUSE-AND-LIVE-PATH-20261105

Question: is the reported moving-touch offset real, and how can USB gestures and live video reach the rig?
Result: most of the reported 5–7 pt offset is a colour-mask artifact; command and video paths need separate connections.
Decision: defer the flashed seven-point shift trial; preserve the successful unshifted replay as the reference.
Next: compare expert/replay geometry and board yaw offline; choose a live-video route before implementing the command bridge.
Link: Model 1 labels → Model 2 → executor → intended outcome, with fresh video closing the loop.

Explore; offline analysis and primary-source research only. No rig operations,
flashing, wiring, training, purchases or live-player changes in this investigation.

## The large offset came from the measurement

The original estimator pooled orange pixels over each gesture and its afterglow,
selected hue 5–20, saturation >120 and value >150, then measured median signed
distance from the commanded path. That measures selected colour, not touch position.

Sequential decoding of the existing unshifted `pico-usb-6/rec.MP4` reproduces
the first three attempts. On identical first-flick frames, changing **only**
the saturation cutoff from >120 to >100 changes the result **−7.62 → −0.95 pt**.
The stricter mask retains 1,229 pixels, the latter 6,636: the stricter mask
selects a coloured flank and excludes much of the bright centre. Native-resolution
background-adjusted colour excess and independent bright-core measurements agree.
The parent independently reproduced this saturation sweep.

| Gesture | Original narrow mask, attempts 1 / 2 / 3 | Bright-core check |
|---|---:|---:|
| Push 1 | +5.86 / +6.31 / +4.88 pt | +0.54 / +0.52 / +0.58 pt |
| Push 2 | +5.18 / +5.46 / +5.26 pt | +0.22 / +0.05 / +0.04 pt |
| Flick | −7.62 / −7.50 / −7.74 pt | −1.30 / −1.24 / −1.51 pt |

Broad masks can admit floor texture; they are not ground truth either. The
single-variable saturation change and independent bright-core/background checks
establish the large estimator bias without asserting subpoint touch accuracy.
This does not identify the exact renderer/compositing cause of asymmetric colour,
or the cause of sideways board rotation. A smaller residual remains unresolved.
Attempts 1/3 were labelled KICKFLIP and 2 HARD FLIP; their corrected residuals are
similar, so this three-attempt sample does not associate the large shift with naming.

The seven-point command shift is already flashed as an alternating experiment,
not a validated correction. Even if it later improves a trick, that would show
a better recipe under those conditions, not validate the original position estimate.
Do not add the rim displacement to Model 1 labels or executor coordinates.

## Expert labels are a separate question

Using the exact historical two-point replay label, rather than a later refit,
comparison with the original expert clip finds its visible flick core about
5.2–5.6 pt above the command, versus USB about 1–1.5 pt above it. Thus the replay
is roughly 4 pt **lower** than the expert's visible glow in these measurements,
contrary to the earlier inference that USB executes too high. Apparent slopes
are similar: command 16.34°, expert 16.46°, USB 15.91°. These are descriptive
rendered-trail measurements, not calibrated finger positions.

No gross difference in initial board heading was identified. Later projected
board-angle comparisons mix different flip phases; by phase 1.8 s the expert's
own catch has already started, while the replay's borrowed catch has not.
Neither comparison pins down sideways yaw. Preserve the unshifted reference;
do not convert this smaller label-versus-glow discrepancy into another offset fix.

## Double reset: deliberate troubleshooting code remained

The replay sends a 100 ms reset contact, 300 ms up, another 100 ms contact, then
the 5.5 s settle wait. These are two contacts, not repeated USB reports within
one held contact. They prepare each attempt, so after the first they appear
between the previous landing and the next routine.

Claude explicitly introduced this on 2026-11-04 while guessing how to fix missed
resets: y49→62, 50→100 ms and two taps together. The later working fix retained
the last down coordinates when lifting; the double tap remained afterward.
The recording shows both button contacts, with a clear first reset effect.
Sequential native frames of three pairs show smooth, continuing board-angle
settling through the second contact, without another scene jump. Whether that
contact is ignored or accepted idempotently is unresolved. A full 5.5 s wait
follows it; these examples do not implicate it in the later yaw or flick offset.

## Command connection: keep the USB-to-phone stage

| Route | What it buys | What remains |
|---|---|---|
| Existing rig USB → ESP32 → UART → Pico → phone USB | Independent rig command channel with the tested Pico USB output | Queue/receiver firmware, confirmed free pins, wiring and timing/cancel tests |
| Rig Wi-Fi → Pico W → phone USB | Closest single wireless replacement: RP2040 plus radio | Port/revalidate USB under radio load; a network packet must not pace each report |
| Rig USB-UART → ESP32-S3-DevKitC-1 → native USB to phone | One board with two independent wired interfaces; Wi-Fi/BLE also available | New hardware/USB port, exact board revision and iOS validation |

The [Pico W brief](https://datasheets.raspberrypi.com/picow/pico-w-product-brief.pdf)
documents Wi-Fi/Bluetooth, UARTs and USB host/device hardware. The
[S3 DevKitC-1 guide](https://docs.espressif.com/projects/esp-idf/en/v5.2/esp32s3/hw-reference/esp32s3/user-guide-devkitc-1-v1.0.html)
documents independent USB-UART/native USB ports and power from either or both.
The existing original ESP32 is a useful bridge, not a native-USB HID replacement.

Wireless ingress is different from Bluetooth HID into the phone: the board can
receive plans over Wi-Fi while retaining USB touch delivery. It must execute
on its own clock, reject late/stale plans, lift at last coordinates on cancellation,
and report committed actions. Buffering absorbs network jitter at the cost of
reaction time. Keep video direct from phone to rig; an MCU need not relay it.

## Video: recording and live feedback are separate requirements

| Route alongside Pico | Evidence | Use |
|---|---|---|
| Wi-Fi control of native phone recordings | Existing powered-adapter/WDA RemotePairing runs produced ~59.9 fps movies | Offline labels/evidence; movie arrives after stop |
| Wi-Fi WDA/MJPEG | Existing live screenshot components; prior stream ~28 distinct fps | First rough live candidate; coexistence/freshness on this topology unmeasured |
| AirPlay → existing Mac → ScreenCaptureKit | Supported platform ingredients, no rig test yet | Second existing-hardware live candidate |
| ReplayKit broadcast extension → local network receiver | Official system-wide screen-buffer API | Larger implementation if existing routes fail |
| Compatible USB-C phone → HDMI + USB multiport adapter | Supported independent display output plus USB peripherals | Hardware fallback, with purchase/loan and capture validation |

A hub cannot restore the old Mac USB capture while the XR is USB host to Pico.
[Apple documents USB-C display mirroring](https://support.apple.com/en-au/105099);
the independent HDMI route is a structural benefit, not proof of low frame age.
The existing Wi-Fi recording path is documented in
[HID-USB-20261006](HID-USB-20261006.md); it does not establish live 60 fps.

## Recommended next decisions

1. **Existing footage, ≤30 min, $0:** compare the original expert path, exact old
   replay label and board yaw before/after flick. If mismatch predates execution,
   investigate Model 1 reconstruction; otherwise retain executor/state hypotheses.
2. **Proposed, ≤60 min video-only rig probe, $0:** test MJPEG with Pico attached;
   if image age/cadence cannot support the relevant catch cue, compare AirPlay once.
   Measure distinct moving images, buffering and screen-to-rig freshness separately
   from command-to-glow delay. No universal FPS or latency pass number is assumed.
3. **Only after route choice:** existing ESP32–UART–Pico bridge, roughly one offline
   implementation day plus ≤1 h bounded validation, $0 if wiring is available.
   Compare identical preloaded commands before adding deadline-based live refill;
   if preloaded works but refill fails, fix ingress/queueing rather than gesture offsets.

New rig work and implementation are proposals, not actions performed here. Keep
the held Model 2 changes on hold; preserve actual frame times and committed-action
history when the chosen route is eventually integrated.

## Retained evidence

Under `SCENE-ROUTINE-20261102/`: `research-offset-cause/`,
`research-double-reset/`, `research-wireless-pico/`, `research-video-routes/`.
Reports, original estimator, sequential-decode scripts, numeric outputs and native
JPGs stay outside Git in the laptop evidence folder; worktree `tmp/` holds scratch.
