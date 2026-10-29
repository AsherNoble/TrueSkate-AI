# ioscap: 60 fps iPhone screen capture over USB (CoreMediaIO)

Captures a USB-attached iPhone's screen the way QuickTime's "New Movie Recording" does, and
stamps each frame on the rig's monotonic clock (`DispatchTime` uptime ns, the same clock as
Python's `time.monotonic()` on macOS).

    ioscap <udid> <seconds> <outdir> [every=6]
    -> outdir/frames.tsv (arrival_ns, pts_s, w, h) and every Nth frame as a 207x448 JPEG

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
