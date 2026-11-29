# iOS dispatch audit: qualify observer overhead before tuning Zoom

Question: do the phone logs identify an Accessibility setting that delays gestures?
Result: no named setting is identified; the trace contains a large AutomationModeUI property-update storm.
Decision: qualify logging/observer overhead first; do not change Zoom or Touch Accommodations blindly.
Next step: compare identical gestures with DEBUG logging on/off, retaining capture and Bluetooth receipt logging.
Link: phone touch dispatch → repeatable pop timing → reliable Model 2 kickflip.

Offline source/log inspection only; no device access or settings changes. Input is
the three retained files in `SCENE-ROUTINE-20261102/esp32-trace/syslog-3/`.
Their contents match the original analysis copies byte for byte. The private
`ESP32-LATENCY-AUDIT-20261104/INDEX.md` gives the source and derived paths. Figures below describe one ramp,
not a distribution of gameplay attempts or an established cause.

## What the raw backboardd trace shows

- 32,379 lines over 8.575 s; 28,705 are
  `set property:IOHIDEventSystemClientIsUnresponsive` messages.
- These updates span 113 service identifiers and three client handles. Every
  explicit `SetProperty called ... IsUnresponsive` caller in this trace is
  `AutomationModeUI` (254 calls). One connection's counters show ~1.386M historical
  drops; these cumulative counts are not losses in this ramp or in True Skate.
- The True Skate connection reports zero drops. Its 60 down/move coordinate samples
  and eventual lift remain present; no missing final down sample was found here.
- Pairing the first destination's full-resolution digitizer events with the
  app destination's half-resolution events gives 61 pairs. The interval is
  1.133 ms median, 1.886 ms p95, 15.396 ms maximum.
- The three largest such intervals (15.396, 9.326 and 6.367 ms) contain 190, 121
  and 80 property-update lines respectively. This is association, not proof of
  causation: a longer interval also permits more unrelated log messages.
- Lift: `presence:none` at 58.936627; first destination's up at 58.972851;
  app destination's up at 58.974271. The first 36.224 ms contains 548 property
  updates. The app's IOKit `Event latency` message then reports 56,526,166;
  its exact unit and clock semantics should be verified before using it as latency.

First down also includes hit testing: presence becomes touching at 58.041394 and
app down is dispatched at 58.054613 (13.219 ms later). These are timestamps of log
calls, not necessarily when True Skate consumes a `UITouch`.

## Why the trace does not establish a Zoom recognition delay

The log says system gestures are initially possible, then impossible at about
58.0803. App down and the first two moves were already dispatched at 58.0546,
58.0629 and 58.0708. Thus system gesture observation did not withhold all input
until recognition finished. The long lift delay occurs much later, after that
system-gesture ambiguity cleared. No Zoom, HoldDuration, TapAssistance,
IgnoreRepeat or TouchAccommodations marker occurs in the inspected p68 log.

Apple's [Zoom guide](https://support.apple.com/guide/iphone/zoom-in-on-the-iphone-screen-iph3e2e367e/ios)
documents three-finger zoom/pan gestures, but does not specify a one-finger input
delay or support contract for the external digitizer route used here. A one-finger
delay attributed specifically to Zoom remains speculation.

Apple's [gesture recognizer API](https://developer.apple.com/documentation/uikit/uigesturerecognizer/delaystouchesended)
allows ended touches to be withheld while a recognizer decides. This establishes
a general mechanism, not which recognizer is active here. The observed delay is
already inside backboardd's dispatch path, before the app's UIKit view receives it;
the UIKit API alone cannot explain that particular interval.

## A targeted measurement control, without changing Accessibility settings

[pymobiledevice3's source](https://github.com/doronz88/pymobiledevice3/blob/master/pymobiledevice3/cli/syslog.py#L224-L240)
enables DEBUG streaming by default. Its `--no-debug` option clears the DEBUG flag
before requesting the stream; text/subsystem match filters run client-side after
receipt. Check the rig's installed version, because this describes upstream source.
Filtering stdout alone therefore does not establish a low-overhead phone trace.

The useful next comparison is identical bounded gestures with (A) full backboardd
DEBUG streaming, (B) backboardd non-DEBUG streaming, and (C) no backboardd logger,
while preserving the same capture and Bluetooth receipt instrumentation. Outcomes
and video are needed because B/C intentionally lose the detailed dispatch messages.
If stalls shrink only without DEBUG, reduce observer overhead before interpreting
fine timing. If they persist, investigate AutomationModeUI's observer work and
event timestamps without stopping healthy WDA or assuming its clients are stale.

## Inspect settings only if a later result points to their documented behavior

[Apple Touch Accommodations documentation](https://support.apple.com/102222) says
Hold Duration defers recognition, Ignore Repeat merges close taps, and Tap Assistance
can use initial/final position with a gesture-delay window. Those are possible
confounds only if enabled; none is established by this trace.
The [AXAudit read API](https://github.com/doronz88/pymobiledevice3/blob/master/pymobiledevice3/services/accessibilityaudit.py#L395-L402)
offers `settings()` via `deviceAccessibilitySettings`. It can inspect returned
key/value pairs without toggling them. Close the audit connection before timing;
unsupported or absent keys do not prove a setting is disabled. Do not reset all
settings or disable the required Zoom input route as a diagnostic shortcut.

Recommendation: test the observer first, then use timestamp-matched phone events
to locate remaining variability. Scan Time, controller sleep and transport changes
remain lower priority when Bluetooth receipt is already regular.
