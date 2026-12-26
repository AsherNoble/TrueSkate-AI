# Direct expert touch telemetry — feasibility review

Date: 2026-10-13. Repository inspected at
`5ff12564d6fc50d92686d553867bef85924197af`.

Status: documentation and source review only. No True Skate executable or replay
format was inspected, no hook was installed, and no device capture or training
was run. The operator is open to Android if it provides reliable direct labels.
This review does not change the current Model 1 development direction or
authorize a new collection tranche.

## Recommendation

Investigate **physical Android gameplay with passive ADB touch capture first**.
It offers a plausible route to timestamped expert finger trajectories without
altering True Skate. Root access may be unnecessary: AOSP deliberately gives the
non-root ADB shell the input group and SELinux read permission for input devices.
The actual handset and vendor firmware still need a permission check.
[ADB implementation](https://android.googlesource.com/platform/packages/modules/adb/+/refs/heads/main/daemon/main.cpp),
[shell policy](https://android.googlesource.com/platform/system/sepolicy/+/refs/heads/main/private/shell.te).

If the requirement is the exact input **delivered to or consumed by the game**,
add a narrowly scoped app input hook after establishing the passive baseline.
Reverse engineering the entire game into editable source is a much larger task
and is unnecessary for recording finger positions.

An instrumented build supplied by True Axis is the most direct iOS solution.
Public jailbreak support does not cover the XRs' last recorded OS versions.

## What “where my finger is right now” can mean

Keep three measurements distinct:

| Layer | What is observed | Limitation |
|---|---|---|
| Touchscreen driver | Physical contact samples, before app dispatch | The OS can transform, filter, resample or cancel input afterward. |
| App input boundary | Touch events delivered to True Skate | Delivery time and original sample time differ; the engine may process them later. |
| Game input/physics update | The touch state used for a particular update | Requires identifying a game-specific consumer and its update clock. |

The first layer is a strong candidate for human demonstration labels. The
second is closer to the inputs the game receives. The third would also help
investigate the input/replay repeatability problem, but is a separate extension.
None measures a continuous physical position between sensor samples.

Our current pipeline infers gestures from rendered footage. The linear result
of 91.04% is a clip recovery score, not instantaneous finger accuracy or a
curved/multitouch guarantee ([STATUS](../STATUS.md)). In the controlled short
gesture audit, board response sometimes occurred without a stable visible
trail ([LINEAR-LENGTH](../experiments/LINEAR-LENGTH-20261003.md)). Direct input
logging removes dependence on that visual cue for new recordings.

## Practical routes

| Route | Feasibility for this project | Priority |
|---|---|---|
| Android, unchanged game, ADB `getevent` | Standard OS diagnostic interface; handset access and alignment untested. | First investigation. |
| Android app input hook | Frida or an embedded logger can observe Java or native input, depending on the actual app. Root or repackaging may be needed. | If app-delivered input is needed. |
| iOS build with a logger from True Axis | Could run on current devices without a jailbreak; requires developer cooperation. | Best iOS route. |
| iOS runtime hook on a compatible spare phone | Technically plausible with a supported jailbreak; game and recorder compatibility untested. | Fallback for retaining iOS. |
| iOS repackaged, development-signed build | Possible in principle with a usable decrypted executable, compatible entitlements and signing. | More access work than Android. |
| Recover and rebuild the whole game | No source project established; native decompilation would not reproduce the original project. | Not justified for this goal. |

### Android without changing the game

True Skate is available as `com.trueaxis.trueskate` on
[Google Play](https://play.google.com/store/apps/details?id=com.trueaxis.trueskate).
The AOSP `getevent` diagnostic exposes live kernel events with device timestamps
in `CLOCK_MONOTONIC`. Its official examples use `su`; that is not proof that
reading requires root on every handset. The source permissions above support
trying an ordinary authorized ADB shell first.
[getevent documentation](https://source.android.com/docs/core/interaction/input/getevent).

Initial read-only commands for a later device check:

```sh
adb devices -l
adb shell id
adb shell getevent -lp
```

Identify the real touchscreen node from its capabilities. A later bounded
capture would read that node with `getevent -lt /dev/input/eventN`; `eventN`
must come from discovery, not an assumed device number. Do not leave the capture
running indefinitely. A permission denial should lead to assessing another
device or an explicitly agreed privileged route, not automatic rooting.

For a type-B touchscreen, maintain state per slot using `ABS_MT_SLOT`,
`ABS_MT_TRACKING_ID` and `ABS_MT_POSITION_X/Y`, and commit changes together at
`SYN_REPORT`. A tracking ID of -1 ends a contact. Unchanged fields and stationary
fingers remain valid; absence of a new coordinate is not a lift. Assign a new
session contact ID when a recycled slot begins another contact.
[Linux multitouch protocol](https://docs.kernel.org/input/multi-touch-protocol.html).

Preserve original events. Reject uncertain spans after `SYN_DROPPED`, recorder
disconnection or incomplete lifecycles. An evdev overrun requires state recovery,
not continuing with stale finger positions.
[Linux event codes](https://docs.kernel.org/input/event-codes.html).

Raw sensor coordinates need an explicit map through axis ranges, rotation and
display geometry before normalizing. Android documents these transformations;
raw units are not necessarily display pixels.
[Android touch-device mapping](https://source.android.com/docs/core/interaction/input/touch-devices).
Keep full-screen normalized coordinates consistent with [GESTURES](../../GESTURES.md).
The existing iPhone mapping has no y offset. Android geometry must be validated
separately, including insets, letterboxing and the >0.5% aspect-ratio review rule.

### Android input hooks and actual code modification

Frida documents runtime instrumentation on rooted Android and an alternative
using an app repackaged with Gadget. These are different access routes from
passive ADB reading. Repackaging can affect signatures, licensing, purchases and
integrity checks; compatibility with True Skate has not been established.
[Frida Android](https://frida.re/docs/android/).

Inspect the legitimately available app's manifest and libraries before choosing
a hook. A Java input path could expose `MotionEvent` at dispatch; a native input
queue may instead expose events through `AInputQueue_getEvent`. These are
candidates, not identified True Skate entry points. Native motion-event APIs
include event timestamps and history.
[NDK input API](https://developer.android.com/ndk/reference/group/input).

Record pointer IDs, coordinates, down/up/cancel transitions, event/sample time
and logger receipt time. Preserve historical samples in batched events and use
pointer IDs, not array indices, for tracking. The latter can change while a
finger remains down.
[MotionEvent](https://developer.android.com/reference/android/view/MotionEvent).

A prototype hook should observe and then pass the event through unchanged,
buffering output off the input thread. A later native logger can replace a
research hook if overhead is material. Internal touch-to-physics state logging
or direct input injection would require further game-specific work. Neither
follows automatically from successfully recording OS input.

The inspected material does not establish the game's engine or a Unity/IL2CPP
layout. Do not choose Unity-specific tools based on historical five-touch
observations. Similarly, no official touch telemetry or replay-touch export
interface was established in this review. Replay-buffer extraction remains an
unverified alternative, not an implementation plan.

### iOS routes and current XR limits

The 2026-10-04 device readings were XR1 iOS 18.7.6 and XR2 iOS 18.7.10
([CURVE-AUDIT](../experiments/CURVE-AUDIT-20261003.md)). The current official
Dopamine README lists A12/A13 support through iOS 18.7.1, plus 26.0–26.0.1.
It does not cover either recorded XR installation. This is a dated support
assessment, not a claim that future access is impossible or a downgrade plan.
[Dopamine](https://github.com/opa334/Dopamine).

With in-process access, `UIApplication.sendEvent`, a window's dispatch method
or the actual receiving view are candidate observation points. UIKit provides
touch location, phase and sample timestamp. The sample timestamp is time since
system startup. These APIs exist inside the target app; they are not a public
system-wide touch monitor for an unrelated app.
[UIApplication dispatch](https://developer.apple.com/documentation/uikit/uiapplication/sendevent(_:)),
[UITouch](https://developer.apple.com/documentation/uikit/uitouch),
[touch timestamp](https://developer.apple.com/documentation/uikit/uitouch/timestamp).

Copy available coalesced samples immediately, without duplicating their final
sample, and distinguish them from predicted touches. Predictions must not be
treated as measurements.
[Apple coalesced input](https://developer.apple.com/documentation/uikit/getting-high-fidelity-input-with-coalesced-touches).

Frida's non-jailbroken iOS support applies to **debuggable apps**, not arbitrary
installed App Store apps. Developer Mode or our existing WDA signing alone does
not make True Skate debuggable.
[Frida iOS](https://frida.re/docs/ios/).
App Store binaries are encrypted and normally lack `get-task-allow`; patching
and development re-signing require first obtaining a usable decrypted binary.
[OWASP patching reference](https://mas.owasp.org/MASTG/techniques/ios/MASTG-TECH-0147/).
Apple also validates executable code and linked libraries.
[Apple code signing](https://support.apple.com/guide/security/app-code-signing-process-sec7c917bf14/web).

An embedded Frida Gadget is not a blanket bypass: in jailed iOS mode, its
`code_signing: required` setting disables Interceptor, and enabling that API
requires launching with a debugger before Gadget loads. A purpose-built compiled
logger in an authorized build is another design.
[Gadget signing constraints](https://frida.re/docs/gadget/).

Our WDA instrumentation timestamps gestures it submits. It does not observe
the operator's physical fingers. HID work likewise controls a pointer; it does
not turn the phone's touch sensor into a host-readable device. Those are
execution capabilities, separate from expert-input capture.

## Video synchronization is part of the solution

Use a native screen recording with original per-frame presentation timestamps
(PTS). scrcpy records timestamps on the device and offers bounded recording
with control disabled; its frame rate can vary. Capturing the desktop mirroring
window would introduce another timing path.
[scrcpy recording](https://github.com/Genymobile/scrcpy/blob/master/doc/recording.md),
[scrcpy video](https://github.com/Genymobile/scrcpy/blob/master/doc/video.md).

Source inspection found a concrete integration issue: scrcpy transmits encoder
PTS, but its recorder subtracts `pts_origin` before muxing. A regular MP4 alone
therefore does not preserve that original origin. Save it and the original frame
timestamps in a sidecar, or extend the open-source capture path to expose them.
This is a likely smaller modification than patching True Skate.
[Streamer.java](https://github.com/Genymobile/scrcpy/blob/master/server/src/main/java/com/genymobile/scrcpy/device/Streamer.java),
[recorder.c](https://github.com/Genymobile/scrcpy/blob/master/app/src/recorder.c).

Verify the relationship between input `CLOCK_MONOTONIC` and the chosen encoder's
PTS on the actual device. Do not infer it from USB arrival time or assume two
recordings started together. Keep synchronization evidence at the beginning,
middle and end, and retain uncertainty. The expected relation is a testable
clock mapping, not yet a validated project contract.

Keep input-to-render latency distinct from clock alignment. The first orange
trail frame is a rendered consequence of input; shifting every raw touch to
that frame would change the meaning of the timestamp. Native event generation,
app delivery, game consumption and display presentation are separate moments.

For causal Model 2 examples, use the available preceding observation and retain
explicit down/up boundaries. A frame-level latest measured position should carry
its sample age. Any interpolation is derived data, must not cross lifts or
cancellations, and must not introduce future information into observations.

## Dataset integration and remaining work

Keep raw touches and video immutable, with separate derived labels. A future
record might contain `contact_id`, original sample time, phase, normalized x/y,
source layer and mapping provenance. Session metadata should identify device,
OS, app build, park, board/physics/camera settings, display geometry and recorder
version. Record all contacts, including a second finger on the spin button;
retain menu/system contamination labels for exclusion.

The current [BC builder](../../scripts/model2/build_bc_clips.py) runs inferred
peaks through causal tracking and gesture assembly. Direct IDs and lifecycles
could replace those inferred tracks. The [assembler](../../src/trueskate_ai/model2/assemble.py)
fits a three-waypoint/easing gesture, however; fitting arbitrary human paths
introduces another approximation. Preserve full timed paths and score any
compatibility fit instead of treating fitted recipes as lossless raw labels.
Spin is not represented in the current nine-value
[gesture token](../../src/trueskate_ai/model2/tokens.py).

The [expert decoder](../../scripts/data/extract_expert_frames.py) currently
uses nominal cadence, and the [Model 2 dataset](../../src/trueskate_ai/model2/dataset.py)
constructs frame times as `index / fps`. Variable-rate Android capture needs a
versioned exact-PTS path through both stages. Do not silently feed variable-rate
recordings into the current uniform-time assumption.

Android data does not establish transfer to iOS. Match settings and retain
platform provenance; normalized coordinates do not prove identical physics,
camera projection or timing. Existing research holdouts are not refactor tests.
Direct capture helps future demonstrations; it cannot recover unavailable raw
touches from historical videos. Model 1 remains useful for those recordings.
Capture also does not fix the previously measured replay executor limitations.

## Proposed bounded feasibility gate — not executed

1. On an available Android handset, check ADB permission, touchscreen capabilities
   and the game's installed build. Do not buy hardware or unlock a bootloader
   before this check establishes a need.
2. Use a small calibration app to compare raw positions and lifecycles with
   app-delivered input, including stationary holds, fast curves, short gaps,
   two fingers and one finger lifting while the other remains down. Establish
   the coordinate map and input/video clock relation.
3. Record one isolated expert gameplay segment, at most 60 seconds, retaining
   raw events, video, exact PTS, clock-origin metadata and session provenance.
   This recording requires a separately authorized workload.
4. Review derived contact markers against footage. Require complete finger
   lifecycles, no unexplained data loss, and synchronization checks within one
   native video frame at the start, middle and end. Select a spatial tolerance
   before testing and compare raw and app-delivered positions in calibration.
5. If driver-level labels are adequate, implement the additive recorder/importer
   and validate it with synthetic fixtures. If game-received input is essential,
   proceed to a narrowly scoped native/Java hook with the baseline retained.

No claim of reliable True Skate touch labels follows until these checks pass.

## Developer cooperation and terms

True Axis's published terms expressly restrict file modification without written
consent and reverse engineering. Its supported Sandbox content customization
does not itself grant a code-instrumentation interface. Requesting an authorized
research build or permission is a practical route, especially for iOS.
This review makes no determination about statutory exceptions.
[True Skate terms](https://trueaxis.com/tsua.html).

A concrete developer request would be an unchanged-gameplay research build
that logs each contact's ID, normalized position, down/move/up/cancel phase,
original sample timestamp, app delivery time, and ideally game-update/render
identifiers. That does not require sharing the game's source. No contact was
made during this research.
