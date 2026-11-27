# PICO-LIVE-VIDEO-20261105

Question: can an existing live video route coexist with Pico USB gestures?
Result: preflight only; XR2 pairing service reachable, WDA/MJPEG unavailable, no video measured.
Decision: prepare the bounded logger; confirm phone/Pico setup and authenticate the existing Wi-Fi tunnel before capture.
Next: read current MJPEG settings, capture moving content for 12 seconds, then assess whether an AirPlay comparison is needed.
Link: live phone frames → Model 2 → Pico executor → intended kickflip.

## Approved scope

Operator approved the bounded existing-hardware video probe on 2026-11-05.
Start with MJPEG alongside Pico; compare AirPlay if necessary. Collection stays
off. No purchases, paid training, firmware flashing or healthy WDA restart/build.
Existing held Model 2 integration changes are outside this first probe.
Operator subsequently redirected this to [XR2 wired Ethernet](XR2-WIRED-VIDEO-20261105.md);
Wi-Fi probe is deferred. Powered hub available; Ethernet adapters still missing.

## Preflight, around 23:25–23:30 UTC on 2026-11-04

- Shared board had no running bookings; shared curved-recording lock absent.
  Reserved a 60-minute XR2 probe as `codex pico-live-video-20261105`.
- Root recording tunnel daemon running; its registry had zero active tunnels.
- WDA local endpoints 8100/8103 unreachable; Appium 4723/4726 healthy but no
  sessions. Previously paired XR2 Wi-Fi hostname resolves; RemotePairing port
  49152 accepts TCP, classic pairing 62078 times out, WDA/MJPEG ports refuse.
  These checks do not establish unlocked state, app foreground or Pico attachment.
- Mac USB inventory sees an RP2 Boot device, no iPhone or USB serial bridge.
  This cannot identify the board on the phone or establish that there is only one Pico.
- Existing Python 3.13 tunnel environment imports correctly; logger dependencies
  are available. Noninteractive administrator authentication is unavailable.
- Requested operator confirmation of XR2 unlocked in Workshop with powered
  adapter/replay Pico. No device actions while that answer is pending.
- Released this session's booking while awaiting readiness/authentication; no
  busy lock acquired, probe services started or shared services changed.

## Prepared measurement

`scripts/ops/probe_pico_mjpeg.py` opens only the specified MJPEG socket. It caps
capture at 20 seconds and 96 MiB, retains JPEGs and receiver timestamps, and
decodes after capture to avoid competing decoder work during the reader phase.
Default capture is 12 seconds. It does not manage WDA, change settings, record
through XCTest, send gestures or start collection.

The logger reports arrival cadence/gaps, repeated JPEG bytes, resolution and
decoded image-change statistics. Synthetic localhost smoke passed: fragmented
multipart input, three decodable frames, one identical pair, known black/white
pixel change. CLI/import compilation passed. This is logger verification, not
evidence about phone capture quality or latency.

MJPEG does not provide phone source PTS. Arrival timestamps cannot establish
absolute image age. Pixel changes require moving-content inspection and can
reflect encoding noise. Establish freshness separately with a timestamped source
or an independent matched phone/rig display observation; otherwise report it as
unmeasured rather than subtracting an old executor latency.

Once phone readiness is confirmed, use the retained bounded RemotePairing
launcher, with administrator authentication. Check installed-runner state before
any launch; do not replace an existing runner. Save current MJPEG settings before
changes, restore changes in cleanup, and release only this session's booking/lock.
If network/runner setup cannot safely proceed, stop this probe and retain the
concrete blocker. Do not interpret unavailable endpoints as poor MJPEG performance.

## Recommendation

Finish the existing-hardware preflight and moving-image baseline before buying
capture hardware or implementing Model 2 integration. No live-video route is
validated by this preflight.
