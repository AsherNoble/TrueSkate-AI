// USB digitizer kickflip replay for a first-generation Pico (Arduino-Pico + Adafruit TinyUSB), no host link.
// Question: with touches reported every 2 ms over USB (no 15/17.5 ms Bluetooth cadence), does an identical
// kickflip land every time? Plays routine 021 with 031's catch +30 ms (SCENE-ROUTINE-20261029 replay-swap-021c031,
// the plan the XR1 Bluetooth runs used) ATTEMPTS times: reset tap, 5.5 s settle, routine, 6 s to judge, then stops
// until a power cycle. Odd attempts send the flick 7.3 pt across its path (2.0 pt left, 7.0 pt down): its trail
// drew that far above the command on XR2 (pico-usb-6), so this puts the trail on the labelled line.
// Same descriptor/report layout as hardware/hid_digitizer; iOS needs Zoom on (1x).
// LED: slow blinks = 8 s lead; on = routine playing; short blink per attempt boundary; solid = done;
// double blinks = host lost (aborted, contacts never re-pressed).
#include <Adafruit_TinyUSB.h>

struct Contact { bool down; float x, y; };
struct Gesture { uint16_t onset; uint8_t n; uint16_t t[5]; float x[5], y[5]; };

constexpr int kSlots = 3, kAttempts = 20;
constexpr uint32_t kStepMs = 2, kSettleMs = 5500, kJudgeMs = 6000, kLeadMs = 8000;
static const Gesture kRoutine[] = {   // times in ms from the routine start, positions normalised to the screen
  {0, 4, {0, 46, 107, 157}, {.8232f, .7888f, .7580f, .8302f}, {.2530f, .3164f, .6007f, .7222f}},
  {402, 4, {0, 41, 102, 157}, {.7990f, .7640f, .7524f, .7700f}, {.2391f, .3164f, .6124f, .7060f}},
  {782, 4, {0, 40, 100, 141}, {.8450f, .8036f, .7703f, .7811f}, {.2078f, .2776f, .5786f, .6568f}},
  {1100, 3, {0, 59, 108}, {.4940f, .5148f, .5384f}, {.5137f, .7235f, .8169f}},                       // pop
  {1317, 2, {0, 78}, {.5605f, .8318f}, {.4946f, .5314f}},                                              // flick
  {1830, 5, {0, 284, 369, 499, 838}, {.5158f, .5153f, .5801f, .6542f, .6766f}, {.4945f, .5247f, .4935f, .5034f, .5341f}},  // catch +30
};
static const Contact kReset = {true, 207.f / 414, 62.f / 896};   // reset icon centre in XR captures (WDA's 49 pt sits at its top edge)

static const uint8_t kHeader[] = {
  0x05, 0x0D, 0x09, 0x04, 0xA1, 0x01, 0x85, 0x01,
  0x15, 0x00, 0x25, 0x01, 0x35, 0x00, 0x45, 0x00, 0x55, 0x00, 0x65, 0x00,
  0x75, 0x01, 0x95, 0x02,
};
static const uint8_t kContact[] = {
  0xA4, 0x09, 0x22, 0xA1, 0x02,
  0x09, 0x42, 0x09, 0x47, 0x81, 0x02,
  0x95, 0x06, 0x81, 0x03,
  0x09, 0x51, 0x25, 0x7F, 0x75, 0x08, 0x95, 0x01, 0x81, 0x02,
  0x05, 0x01, 0x09, 0x01, 0xA1, 0x00, 0x09, 0x30, 0x09, 0x31,
  0x26, 0x10, 0x27, 0x75, 0x10, 0x95, 0x02, 0x81, 0x02, 0xC0,
  0xB4, 0xC0,
};
static const uint8_t kTail[] = {
  0x09, 0x54, 0x25, kSlots, 0x75, 0x08, 0x95, 0x01, 0x81, 0x02,
  0x85, 0x02, 0x09, 0x55, 0xB1, 0x02, 0xC0,
};
static uint8_t reportMap[sizeof(kHeader) + kSlots * sizeof(kContact) + sizeof(kTail)];
static Adafruit_USBD_HID hid;
static bool failed = false;

static uint16_t onGetReport(uint8_t id, hid_report_type_t type, uint8_t *buf, uint16_t len) {
  if (id == 2 && type == HID_REPORT_TYPE_FEATURE && len >= 1) { buf[0] = kSlots; return 1; }
  return 0;
}
static void onSetReport(uint8_t, hid_report_type_t, uint8_t const *, uint16_t) {}

// One finger (slot 0) is enough: the routine's gestures never overlap.
// A lift is sent at the last down position: a lift reported elsewhere (e.g. 0, 0) reads as the finger sliding off
// before release, so the reset button (fires on release) ignores it.
static bool send(const Contact &c) {
  static bool wasDown = false;
  static float lastX = 0, lastY = 0;
  uint8_t r[kSlots * 6 + 1] = {};
  if (c.down) { lastX = c.x; lastY = c.y; }
  if (c.down || wasDown) {
    uint16_t x = constrain(int(lastX * 10000), 0, 10000), y = constrain(int(lastY * 10000), 0, 10000);
    r[0] = c.down ? 0x03 : 0x02; r[1] = 0; r[2] = x & 0xFF; r[3] = x >> 8; r[4] = y & 0xFF; r[5] = y >> 8;
    r[kSlots * 6] = 1;
  }
  wasDown = c.down;
  for (uint32_t t0 = millis(); !hid.ready(); )
    if (!TinyUSBDevice.mounted() || millis() - t0 > 20) { failed = true; return false; }
  if (!hid.sendReport(1, r, sizeof(r))) { failed = true; return false; }
  return true;
}

static float flickDx = 0, flickDy = 0;   // added to the flick (kRoutine[4]) only
static Contact at(uint32_t ms) {
  for (const Gesture &g : kRoutine) {
    const float dx = &g == &kRoutine[4] ? flickDx : 0, dy = &g == &kRoutine[4] ? flickDy : 0;
    if (ms < g.onset || ms > uint32_t(g.onset + g.t[g.n - 1])) continue;
    uint32_t rel = ms - g.onset;
    for (int i = 0; i + 1 < g.n; ++i)
      if (rel <= g.t[i + 1]) {
        float f = g.t[i + 1] > g.t[i] ? float(rel - g.t[i]) / (g.t[i + 1] - g.t[i]) : 1.f;
        return {true, g.x[i] + (g.x[i + 1] - g.x[i]) * f + dx, g.y[i] + (g.y[i + 1] - g.y[i]) * f + dy};
      }
  }
  return {false, 0, 0};
}

static void blink(int n, int ms) { for (int i = 0; i < n; ++i) { digitalWrite(LED_BUILTIN, HIGH); delay(ms); digitalWrite(LED_BUILTIN, LOW); delay(ms); } }

// Holds `c` (re-sent every step) for `ms`, on the board's own millisecond clock.
static bool hold(const Contact &c, uint32_t ms) {
  for (uint32_t t0 = millis(), next = t0; millis() - t0 < ms; next += kStepMs) {
    if (!send(c)) return false;
    while (int32_t(millis() - (next + kStepMs)) < 0) {}
  }
  return true;
}

void setup() {
  size_t k = 0;
  memcpy(reportMap, kHeader, sizeof(kHeader)); k += sizeof(kHeader);
  for (int i = 0; i < kSlots; ++i) { memcpy(reportMap + k, kContact, sizeof(kContact)); k += sizeof(kContact); }
  memcpy(reportMap + k, kTail, sizeof(kTail));
  pinMode(LED_BUILTIN, OUTPUT);
  TinyUSBDevice.setProductDescriptor("TrueSkate Pico Kick Replay");
  hid.setPollInterval(1);
  hid.setReportDescriptor(reportMap, sizeof(reportMap));
  hid.setReportCallback(onGetReport, onSetReport);
  hid.begin();
  if (TinyUSBDevice.mounted()) { TinyUSBDevice.detach(); delay(10); TinyUSBDevice.attach(); }
}

void loop() {
  static bool done = false;
  if (done) { digitalWrite(LED_BUILTIN, failed ? (millis() / 150) % 4 < 2 : HIGH); return; }
  while (!TinyUSBDevice.mounted()) delay(10);
  for (uint32_t i = 0; i < kLeadMs / 1000; ++i) { blink(1, 500); if (!TinyUSBDevice.mounted()) return; }
  const Contact up = {false, 0, 0};
  uint32_t end = 0;
  for (const Gesture &g : kRoutine) end = max(end, uint32_t(g.onset + g.t[g.n - 1]));
  for (int a = 0; a < kAttempts && !failed; ++a) {
    blink(1, 80);
    flickDx = a % 2 ? -2.0f / 414 : 0; flickDy = a % 2 ? 7.0f / 896 : 0;
    if (!hold(kReset, 100) || !hold(up, 300) || !hold(kReset, 100) || !hold(up, kSettleMs)) break;   // reset tap twice, then settle
    digitalWrite(LED_BUILTIN, HIGH);
    uint32_t t0 = millis(), next = t0;
    for (uint32_t ms = 0; ms <= end + kStepMs && !failed; ms = next - t0) {   // the routine on the board's clock
      send(at(ms));
      next += kStepMs;
      while (int32_t(millis() - next) < 0) {}
    }
    digitalWrite(LED_BUILTIN, LOW);
    if (failed || !hold(up, kJudgeMs)) break;
  }
  if (!failed) send(up);
  done = true;
}
