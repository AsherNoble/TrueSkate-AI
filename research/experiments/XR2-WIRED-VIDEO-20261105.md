# XR2-WIRED-VIDEO-20261105

Question: can XR2 supply wired live video while retaining Pico USB touches?
Result: supported Lightning Ethernet ingredients exist; combined Pico/NIC operation and usable frame age are untested.
Decision: retain XR2; keep rig CHU810 on Mac. Phone needs a separate hub or a tested multiport Lightning adapter.
Next: obtain/borrow the phone hub and Ethernet adapters, then run a bounded enumeration/video/coexistence probe.
Link: fresh phone frames → Model 2 → Pico executor → intended kickflip, without replacing the phone.

Explore. Three parallel source-research threads, retained-video bandwidth analysis
and read-only rig inventory. No phone gestures, wiring, recording, installation,
service changes, firmware flash, purchases or training. Operator rejects a new
USB-C phone and redirects the Wi-Fi probe to XR2 wired Ethernet. Operator confirms
a powered USB hub is owned and no Ethernet dongles are currently owned. Re-reading
HID-USB-20261006 lines121–129 identifies it as Simplecom CHU810, already serving
the rig. The earlier assumption that it was spare was wrong; it must stay on Mac.

## Recommended physical arrangement

```text
XR2 Lightning → existing powered Lightning camera adapter → separate powered USB hub
                                                       ├─ Pico USB HID
                                                       └─ compatible USB-A Ethernet NIC
Phone NIC → Ethernet LAN/switch → Mac Ethernet NIC → rig
Rig → separate USB-UART bridge → Pico UART       [command ingress, still unbuilt]
```

Keep the camera adapter's Lightning charging input powered. The hub belongs to
the phone for this test; its upstream data connection cannot also go to the Mac.
Use downstream data ports, not charge-only sockets. Do not unplug the rig's active
hub or join extra Pico power rails as a shortcut. Exact hub model/power capacity
remains to inspect for the phone-side unit. Existing camera-adapter brand is not
established as Apple by the retained setup record; Apple's support establishes
its own adapter's ingredients. A Mac-visible hub does not prove phone compatibility.

[Apple's support list](https://support.apple.com/en-gb/111811) explicitly covers
iPhone, USB hubs, Ethernet adapters and powered-hub/camera-adapter power options.
It names Apple USB Ethernet Adapter, Buffalo LUA-U2-GT, Linksys USB200M/USB1000,
IO-Data ETG-US2 and Belkin F5D5055. This supports the components, not a claim that
the complete custom HID plus NIC combination has already worked on XR2.

**Preferred phone-side lead:** genuine Apple USB Ethernet Adapter (A1277/MC704
family), or an exact Apple-listed adapter available to borrow. Check the physical
label/revision rather than buying a similar-looking generic device. No arbitrary
ASIX/Realtek chipset substitution is established. These are legacy products;
current local availability/condition and returns need checking before purchase.

Read-only rig inventory confirms no Ethernet hardware interface or USB NIC is
attached. Rig remains MacBookAir9,1, macOS14.8.5. A completely wired video path
therefore needs a second, Mac-compatible NIC and cable. It need not match the
phone NIC. A phone wired to a router with the Mac on Wi-Fi still has a radio hop.
Use an existing LAN with DHCP first; a direct cable/static-address setup is an
alternative after exact adapters/crossover support are known. No internet or
cloud relay is intrinsically required by local IP video.

## Attractive adapters that do not preserve Pico

[Belkin F8J227/B2B165](https://www.belkin.com/au/support-article/?articleNum=306788)
is MFi and supports Lightning iPhone Ethernet/charging, but its spare Lightning
socket is charging-only and its FAQ prohibits daisy-chaining. It has no USB host
socket for Pico. [Redpark L5-NET](https://redpark.com/lightning-ethernet-cable-l5-net/)
and L6-NETPOE likewise do not document a downstream host port for this use.
Do not buy either as a combined Ethernet/Pico solution.

No manufacturer-verified integrated Lightning Ethernet + USB host + charging
replacement was found in this search. Unverified three-in-one splitters remain
test candidates, not established substitutes for the modular Apple route.

## Buy-list check, 2026-11-05 ([inventory and smaller adapter alternatives](XR2-WIRED-PARTS-20261105.md))

- Phone NIC: [genuine Apple A1277, refurbished, A$19](https://www.secondbyte.com.au/products/genuine-apple-usb-ethernet-adapter-a1277); public product JSON reports available.
- Mac NIC: [USB-A TP-Link UE300, A$19](https://www.umart.com.au/product/tp-link-usb-3-0-10-100-1000-ethernet-adapter-ue300-33026); plugs into rig CHU810, preserving Mac charging/host ports. Store availability varies; not the phone NIC.
- Separate phone hub: [Simplecom CH345C, A$29](https://www.ple.com.au/products/678034/simplecom-ch345c-4-port-usb-30-hub-with-individual-switches-and-power-adapter); four data ports, includes5V3A supply, USB-A upstream option. Exact iPhone combination remains untested.
- Total A$67 before shipping. Existing Ethernet cables are recorded in HID-USB-20261006; direct NIC-to-NIC link can avoid buying a router/switch. Preserve Mac default route; configure private phone link. No purchase made.

## What runs over the cable

| Feed | Why investigate it | What still needs proof |
|---|---|---|
| Existing WDA/MJPEG over phone Ethernet IP | Existing reader/logger; no new screen app | WDA listening/reachability, frame cadence and age; no restart of healthy WDA |
| AirPlay screen mirroring over Ethernet | Different compressed-video pipeline, no new phone app | Actual wired media route, XR cadence/age, native receiver capture into model |
| Existing ReplayKit broadcaster to local rig | Avoid building/signing our own broadcast extension first | Free limits/overlay, buffering, portrait geometry, XR performance and decoder path |

[UxPlay author documentation](https://github.com/FDH2/UxPlay) explicitly discusses
wired client/server Ethernet mirroring. AirPlay is not inherently limited to Wi-Fi.
However, native Mac Receiver may discover/use peer-to-peer Wi-Fi; Ethernet plugged
in is insufficient evidence. Verify media endpoints/interface traffic. Preserve
Mac Wi-Fi/Tailscale remote control until another control path is established.
Native Receiver plus Sonoma-compatible ScreenCaptureKit is one candidate; UxPlay
plus a decoded-frame integration is another. Neither adapter is built here.
Requested60fps, Mac capture PTS or repeating60Hz callbacks do not prove60 fresh
phone frames or phone render time. Newest-frame buffering and measured CPU matter.

WDA HTTP video need not use RemotePairing if already reachable directly. Developer
service setup/recording is separate. Existing RemotePairing TCP code is not radio-
specific, but iOS listening over Ethernet remains untested. Do not recreate pairing
records to force a result. `ioscap` has no network input: a hostname change does not
turn its Mac USB capture into an Ethernet feed while XR2 hosts Pico.

Existing screen apps make a custom broadcast-extension build premature.
[Larix Screencaster](https://softvelum.com/larix/screencaster/) supports screen
capture to local SRT/RTMP; its [free tier](https://softvelum.com/larix/premium/)
allows5minutes with a mandatory overlay. The AU store requires iOS15+, so XR2
qualifies by OS. However, [its FAQ Q7](https://wp.softvelum.com/larix/faq/) describes
a usual library interleave buffer of roughly250ms before transport; this is not
a measured Screencaster/video-only minimum. Low SRT settings cannot prove low
total age. Test at most60–120s free, inspect overlay coverage and decoded geometry.
[PRISM ScreenCast](https://guide.prismlive.com/mobile/guides/features/screencast/using-screencast)
is another ReplayKit/local-custom-RTMP candidate;1080p requires iPhone12+, so XR
is capped at720p. Its iOS release3.8.2 added screen60fps, not a measured XR guarantee.
Free watermark, buffering and service-account requirements need inspection. Neither
app was installed; do not subscribe or assume either is suitable for live Model2.

## Bandwidth: 100Mbps is a credible first test

Recomputed JPEG payload from retained `LIVE-FRAMES-20261016` `stream.npz` arrays:
414×896 runs2/4/6 used22.515/22.182/22.493Mbps;207×448 runs5/7 used6.962/6.872Mbps.
All delivered about28fps. These exclude HTTP/TCP/IP overhead and were XR1 tests
with concurrent native recording, not Ethernet/Pico tests.100Mbps has plausible
headroom for these payloads. It does not promise60fps or remove screenshot/encoder
delay. Reducing JPEG size in those historical runs barely changed frame cadence;
do not assume the network alone explains the old28fps ceiling.

## Proposed bounded bench, after parts are available

Question: does simultaneous Ethernet/video disturb the proven Pico output, and
does a wired feed deliver recent images useful for Model2? Box:≤60min,$0 with
available/borrowed parts; no training, collection or firmware change. Purchases
are a separate operator choice. This remains within the approved video-probe aim.

1. Verify NIC alone enumerates on XR2, obtains an Ethernet address and reaches rig.
2. Add the idle Pico via powered hub; verify both devices and sustained charging.
3. Read moving-content MJPEG for12–20s if healthy WDA is available. Save settings,
   timestamps/JPEGs and verify the traffic uses Ethernet; restore settings afterward.
4. Compare wired mirroring/broadcaster if MJPEG remains too old/sparse. Do not
   build several integrations before one feed demonstrates useful observations.
5. In separately bounded playback, compare the saved unshifted replay with
   Ethernet idle versus video flowing. Stop on guards/faults; do not run the
   unsupported7pt correction as a substitute. Keep XCTest recordings≤1minute.

If enumeration fails, isolate NIC versus hub/power before replacing parts. If
Pico works idle but changes under traffic, investigate shared USB/power scheduling.
If MJPEG remains slow despite headroom, compare the compressed source rather than
buying faster Ethernet blindly. Integrate Model2 only after output and observations
coexist; calibrate their new timeline rather than importing BLE latency numbers.

Recommendation: retain CHU810 on the rig; obtain a separate powered phone hub and
two NICs, then validate this wiring before committing to video software.
Evidence: `SCENE-ROUTINE-20261102/xr2-wired-video/`; the INDEX identifies scratch
research threads, bandwidth calculation and the earlier source arrays.
