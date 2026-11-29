// Lift sweep for the Pico USB digitizer (no host link). Recordings show the Pico's reset taps press and release
// True Skate's reset icon (it shrinks, then returns, as with WDA) but the reset never fires: a sign that iOS ends
// the touch as cancelled, not lifted. A Pico tap on the replay icon (x 297) did open Replay, so other buttons fire.
// Each step: 1) a lone reset tap as the very first touch (operator moves the board by hand first), 6 s; then for each
// lift variant: one push to move the board, 3 s, a 100 ms reset tap ending with that lift, 3 s.
//   1 tip up, confidence set (current)   2 tip up, confidence cleared   3 contact omitted (count 0)
//   4 tip up, then an empty report
// LED: 8 s slow-blink lead; before each step N quick blinks (first lone tap = 1, lifts 2..5); solid = done.
#include <Adafruit_TinyUSB.h>

struct Contact { bool down; float x, y; };
struct Gesture { uint16_t onset; uint8_t n; uint16_t t[5]; float x[5], y[5]; };

constexpr int kSlots = 3;
constexpr uint32_t kStepMs = 2, kLeadMs = 8000;
static const Gesture kPush = {0, 4, {0, 46, 107, 157}, {.8232f, .7888f, .7580f, .8302f}, {.2530f, .3164f, .6007f, .7222f}};
static const Contact kReset = {true, 207.f / 414, 62.f / 896};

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

// One finger (slot 0). lift: 1 tip up + confidence, 2 tip up without confidence, 3 omit the contact, 4 as 1 then empty.
static bool report(const uint8_t *r, size_t n) {
  for (uint32_t t0 = millis(); !hid.ready(); )
    if (!TinyUSBDevice.mounted() || millis() - t0 > 20) { failed = true; return false; }
  if (!hid.sendReport(1, r, n)) { failed = true; return false; }
  return true;
}
static bool send(const Contact &c, int lift = 1) {
  static bool wasDown = false;
  uint8_t r[kSlots * 6 + 1] = {};
  if (c.down || (wasDown && lift != 3)) {
    uint16_t x = constrain(int(c.x * 10000), 0, 10000), y = constrain(int(c.y * 10000), 0, 10000);
    r[0] = c.down ? 0x03 : (lift == 2 ? 0x00 : 0x02); r[1] = 0; r[2] = x & 0xFF; r[3] = x >> 8; r[4] = y & 0xFF; r[5] = y >> 8;
    r[kSlots * 6] = 1;
  }
  bool lifting = wasDown && !c.down;
  wasDown = c.down;
  if (!report(r, sizeof(r))) return false;
  if (lifting && lift == 4) { uint8_t e[kSlots * 6 + 1] = {}; return report(e, sizeof(e)); }
  return true;
}

static Contact lastTap;
static Contact pushAt(uint32_t ms) {
  const Gesture &g = kPush;
  if (ms > g.t[g.n - 1]) return {false, 0, 0};
  for (int i = 0; i + 1 < g.n; ++i)
    if (ms <= g.t[i + 1]) {
      float f = float(ms - g.t[i]) / (g.t[i + 1] - g.t[i]);
      return {true, g.x[i] + (g.x[i + 1] - g.x[i]) * f, g.y[i] + (g.y[i + 1] - g.y[i]) * f};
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
  TinyUSBDevice.setProductDescriptor("TrueSkate Pico Lift Sweep");
  hid.setPollInterval(1);
  hid.setReportDescriptor(reportMap, sizeof(reportMap));
  hid.setReportCallback(onGetReport, onSetReport);
  hid.begin();
  if (TinyUSBDevice.mounted()) { TinyUSBDevice.detach(); delay(10); TinyUSBDevice.attach(); }
}

static void idle(uint32_t ms) { for (uint32_t t0 = millis(); millis() - t0 < ms; ) { if (!TinyUSBDevice.mounted()) { failed = true; return; } delay(5); } }

static void tap(const Contact &at, int lift) {
  uint32_t t0 = millis();
  send(at);
  for (uint32_t next = t0 + 17; !failed && next - t0 < 100; next += 17) { while (int32_t(millis() - next) < 0) {} send(at); }
  while (millis() - t0 < 100) {}
  send({false, at.x, at.y}, lift);
}

void loop() {
  static bool done = false;
  if (done) { digitalWrite(LED_BUILTIN, failed ? (millis() / 150) % 4 < 2 : HIGH); return; }
  while (!TinyUSBDevice.mounted()) delay(10);
  for (uint32_t i = 0; i < kLeadMs / 1000; ++i) { blink(1, 500); if (!TinyUSBDevice.mounted()) return; }
  const Contact up = {false, 0, 0};
  blink(1, 120); tap(kReset, 1); idle(6000);   // first touch since power-up: no earlier Pico contact can be stuck
  for (int round = 0; round < 2 && !failed; ++round)
    for (int lift = 1; lift <= 4 && !failed; ++lift) {
      uint32_t t0 = millis(), next = t0;                                   // push the board off its spot
      for (uint32_t ms = 0; ms <= 160 && !failed; ms = next - t0) { send(pushAt(ms)); next += kStepMs; while (int32_t(millis() - next) < 0) {} }
      send(up); idle(3000);
      blink(lift + 1, 120);
      if (!failed) tap(kReset, lift);
      idle(3000);
    }
  done = true;
}
