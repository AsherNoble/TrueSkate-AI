# ioscap: 60 fps iPhone screen capture over USB (CoreMediaIO)

Captures a USB-attached iPhone's screen the way QuickTime's "New Movie Recording" does, and
stamps each frame on the rig's monotonic clock (`DispatchTime` uptime ns, the same clock as
Python's `time.monotonic()` on macOS).

    ioscap <udid> <seconds> <outdir> [every=6]
    -> outdir/frames.tsv (arrival_ns, pts_s, w, h) and every Nth frame as a 207x448 JPEG

For a paired phone whose USB display uses a different identifier, pass
`display-name=<exact Mac display source name>` in the first argument. This selects
one named iOS screen source. Check a saved frame to establish which view it shows.

Build and bundle on the rig (camera permission is per app signature, so rebuilding
re-asks; reset with `tccutil reset Camera ai.trueskate.ioscap`):

    swiftc -O ioscap.swift -o ioscap
    mkdir -p ioscap.app/Contents/MacOS && cp ioscap ioscap.app/Contents/MacOS/
    # Info.plist: CFBundleIdentifier ai.trueskate.ioscap, CFBundleExecutable ioscap,
    # LSUIElement true, NSCameraUsageDescription
    codesign --force -s - ioscap.app

Launch it into the desktop session (SSH sessions cannot hold camera permission); the first
run shows an Allow prompt on the rig's screen:

    open -W -n ioscap.app --stdout out.txt --args "$IPHONE_XR2_UDID" 20 /path/to/out 1

Measured 2026-10-29 on XR2: ~60 fps at 828x1792; command -> touch visible 110-199 ms
(median 162) vs 209-338 ms in WDA's MJPEG stream. **Starting a capture drops the phone's
usbmux forwards** (the service monitor restores iproxy), and WDA requests to that phone
were reset while the capture ran. In one run WDA wedged, the rig services agent restarted
it, and that killed True Skate (WDA had launched it). Live play with the capture must not
use WDA, and the agent's WDA restart for that phone must be paused while capturing.

## Physical hand demo

With the iPhone camera app showing the hand and Workshop open on XR2, run
the following in a Python 3.11+ environment with pymobiledevice3 supporting
NativeRemotedTunnel and UserspaceRsdTunnel. Export IPHONE_XR2_UDID from the local rig configuration.

    python hand_demo.py --app /path/to/ioscap.app --hand-source "display-name=<camera phone name>" --seconds 8 --out /path/to/new-take

The command records for up to 60 seconds. It uses the USB camera preview for
the hand and a paired developer tunnel for game screenshots. The hand filenames
contain Mac frame arrival times. Each game screenshot has host request and receive
times in game/frames.tsv. The screen sampling rate depends on the link. In a
five-second XR2 check five screenshots arrived, enough to inspect the scene
but too sparse to measure individual strokes. An eight-second XR2-only check using the native tunnel returned 46 screenshots
in 8.14 seconds with a median request duration of 158 ms. Neither phone receives touch input.

For an XR2-only check use `--game-only` and omit the camera arguments.
The native tunnel is the default. `--tunnel userspace` selects the independent
route used in the first paired smoke. Game screenshots include the request
and receive time on the Mac. The time between them includes transport.

To locate a visible trick banner in a finished take, use the project Python
with `PYTHONPATH=src` and run `scripts/ops/ioscap/read_trick_banner.py <take>/game`.
The reader prints changed OCR text alongside its source image. Review the
board and landing around a candidate banner before counting a landed trick.
