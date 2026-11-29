# XR2-WIRED-PARTS-20261105

Question: which parts must be bought, given the actual hub and operator's two adapter links?
Result: CHU810 is occupied by rig; a dual-USB Lightning adapter could replace a separate phone hub; integrated Ethernet/USB remains unvalidated.
Decision: retain rig hub; choose either modular hub/NIC or a bounded trial of the smaller Lightning branch adapter, not both blindly.
Next: operator chooses purchase; validate simultaneous Pico/Ethernet/charging before video integration.
Link: wired phone observations alongside Pico output → Model2 → intended kickflip.

## Inventory correction

`HID-USB-20261006.md` lines121–129 records Simplecom **CHU810** powered10-port
USB data hub; operator confirmed it is the rig's active data hub. Ethernet cables
are already available; no spare router/adapters were recorded. Current operator
also confirms no Ethernet dongles. The earlier assumption that owning this hub
meant a spare phone hub was available was wrong.

[Manufacturer CHU810](https://www.simplecom.com.au/simplecom-chu810-48w-10-port-usb-3-0-hub-and-charger-with-individual-switches-12v-4a-power-adapter-bc1-2-fast-charging.html)
documents10 data ports,48W12V4A supply; six blue ports up to0.9A, four red up to1.5A
and data. Its sole upstream stays on rig; charging a phone from a downstream port
does not make that phone the USB host for the other ports.

Mac has only two USB-C ports: one charging, the other CHU810 upstream. The prior
UE300C recommendation did not fit this layout. Use a USB-A NIC through CHU810;
no extra Mac port or USB-C splitter is required.

## Checked modular buy links

- [Apple A1277 USB Ethernet, Second Byte](https://www.secondbyte.com.au/products/genuine-apple-usb-ethernet-adapter-a1277): A$19 refurbished, public `.js` product data reports available. Also [local eBay seller](https://www.ebay.com.au/itm/394939225191), A$19 used, returns accepted in checked listing. Apple's111811 supports Apple USB Ethernet through its camera adapter.
- [Mac-side USB-A TP-Link UE300, Umart](https://www.umart.com.au/product/tp-link-usb-3-0-10-100-1000-ethernet-adapter-ue300-33026): A$19 listed, availability varies by store. Connect to a spare CHU810 data port. [Manufacturer](https://www.tp-link.com/au/home-networking/computer-accessory/ue300/) lists Mac plug-and-play; no phone-side substitution inferred.
- [Separate powered Simplecom CH345C, PLE](https://www.ple.com.au/products/678034/simplecom-ch345c-4-port-usb-30-hub-with-individual-switches-and-power-adapter): direct product A$29; [manufacturer](https://www.simplecom.com.au/simplecom-ch345c-superspeed-usb-a-and-usb-c-to-4-port-usb-3-0-hub-5gbps-individual-switches-and-power-adapter.html) confirms USB-A upstream option, four data ports and included5V3A supply. No explicit XR endorsement; combined setup needs a test.

Modular subtotal A$67 before delivery, reusing current Lightning camera adapter
and Ethernet cable for direct phone-to-rig link. No router/switch purchase is
intrinsically needed; configure a private direct link without changing Mac's
existing Wi-Fi/default route. This is a test-parts recommendation, not measured
video performance. Prices are page observations, not checkout promises.

## Operator's first link: integrated Sharllen

Resolved ad→[Sharllen B091923NWM](https://www.amazon.com.au/Sharllen-Ethernet-Lightning-Compatible-Projector/dp/B091923NWM).
Actual merchant bullets advertise Lightning charging, USB keyboard/mouse/hub,
10/100 Ethernet and HDMI mirroring. This is a plausible compact replacement
for phone adapter/hub/NIC, not an incompatible charging-only Belkin dongle.
However no simultaneous Ethernet+USB or HDMI+USB guarantee, MFi evidence or
XR/Pico test was found in the primary listing. HDMI resolution descriptions
conflict (4K wording versus1080p); no verified60Hz or low capture latency.
Do not turn reseller-generated review summaries into evidence. HDMI would still
need a capture device on Mac, so buy none until simultaneous USB works.

## Second link: two-USB Lightning adapter

Resolved ad→[WASRUYI B0DPSPXPW7](https://www.amazon.com.au/Lightning-Charging-Keyboard-Connector-Transfer/dp/B0DPSPXPW7).
Merchant title/bullets specify two USB-A data ports plus Lightning charge-only
socket, iOS13+, keyboard/mouse/drive support and simultaneous data/charging.
No Ethernet port or Ethernet compatibility promise is stated. Inference: Pico
and Apple NIC can each use one data port, replacing the existing camera adapter
and separate phone hub if both enumerate reliably under power. That is a useful
smaller test candidate, not a proven XR solution. Seller's5Gbps wording is not
evidence of XR USB3 throughput. No reliable current offer price was retrieved.

Recommendation: for a compact experiment consider the second adapter plus Apple
NIC and Mac NIC, subject to return terms; do not also buy CH345C initially. The
Sharllen is an integrated alternative worth a bounded test if returnable, but
its simultaneous-function behavior is the specific missing evidence. Neither
listing establishes Pico digitizer support; mouse support is only a useful lead.
No purchases or device actions were performed.
