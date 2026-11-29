// USB multi-touch digitizer smoke test for a first-generation Pico (RP2040), Arduino-Pico + Adafruit TinyUSB.
// Same descriptor and report layout as hardware/hid_digitizer (3 contacts, absolute 0..10000), but over USB
// with a 1 ms interrupt endpoint and a report every 2 ms. Question: does iOS (Zoom on at 1x) take USB digitizer
// touches through the powered Lightning camera adapter? No host command link: after the host mounts it, the
// LED blinks slowly for 8 s, then three rounds of [one-finger line, two-finger lines, one-finger hold] play
// inside the middle of the screen (~2 s each, 1 s apart), every contact is lifted, and nothing more is sent
// until a power cycle. LED solid = finished; double blinks = host lost (aborted, not restarted).
#include <Adafruit_TinyUSB.h>

struct Contact { bool down; float x, y; };  // before Arduino's generated prototypes

constexpr int kSlots = 3;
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

static uint16_t onGetReport(uint8_t id, hid_report_type_t type, uint8_t *buf, uint16_t len) {
  if (id == 2 && type == HID_REPORT_TYPE_FEATURE && len >= 1) { buf[0] = kSlots; return 1; }  // contact count maximum
  return 0;
}
static void onSetReport(uint8_t, hid_report_type_t, uint8_t const *, uint16_t) {}


static bool send(const Contact c[kSlots]) {
  uint8_t r[kSlots * 6 + 1] = {};
  static bool wasDown[kSlots] = {};
  int n = 0;
  for (int i = 0; i < kSlots; ++i) {
    if (!c[i].down && !wasDown[i]) continue;
    uint16_t x = constrain(int(c[i].x * 10000), 0, 10000), y = constrain(int(c[i].y * 10000), 0, 10000);
    uint8_t *p = r + n * 6;
    p[0] = c[i].down ? 0x03 : 0x02; p[1] = i; p[2] = x & 0xFF; p[3] = x >> 8; p[4] = y & 0xFF; p[5] = y >> 8;
    ++n; wasDown[i] = c[i].down;
  }
  r[kSlots * 6] = n;
  for (uint32_t t0 = millis(); !hid.ready(); )
    if (!TinyUSBDevice.mounted() || millis() - t0 > 20) return false;
  return hid.sendReport(1, r, sizeof(r));
}

// Contacts at time t (ms) within one round.
static void round_at(uint32_t t, Contact c[kSlots]) {
  for (int i = 0; i < kSlots; ++i) c[i] = {false, 0, 0};
  if (t < 500) { float f = t / 500.f; c[0] = {true, 0.40f, 0.40f + 0.30f * f}; }                         // one finger down the middle
  else if (t >= 700 && t < 1200) { float f = (t - 700) / 500.f;                                         // two fingers side by side
    c[0] = {true, 0.35f, 0.70f - 0.30f * f}; c[1] = {true, 0.65f, 0.40f + 0.30f * f}; }
  else if (t >= 1400 && t < 1800) c[0] = {true, 0.50f, 0.55f};                                          // hold still
}

static void blink(int n, int ms) { for (int i = 0; i < n; ++i) { digitalWrite(LED_BUILTIN, HIGH); delay(ms); digitalWrite(LED_BUILTIN, LOW); delay(ms); } }

void setup() {
  size_t k = 0;
  memcpy(reportMap, kHeader, sizeof(kHeader)); k += sizeof(kHeader);
  for (int i = 0; i < kSlots; ++i) { memcpy(reportMap + k, kContact, sizeof(kContact)); k += sizeof(kContact); }
  memcpy(reportMap + k, kTail, sizeof(kTail));
  pinMode(LED_BUILTIN, OUTPUT);
  TinyUSBDevice.setProductDescriptor("TrueSkate Pico Digitizer Test");
  hid.setPollInterval(1);
  hid.setReportDescriptor(reportMap, sizeof(reportMap));
  hid.setReportCallback(onGetReport, onSetReport);
  hid.begin();
  if (TinyUSBDevice.mounted()) { TinyUSBDevice.detach(); delay(10); TinyUSBDevice.attach(); }
}

void loop() {
  static bool done = false;
  if (done) { digitalWrite(LED_BUILTIN, HIGH); return; }
  while (!TinyUSBDevice.mounted()) delay(10);
  for (int i = 0; i < 8; ++i) { blink(1, 500); if (!TinyUSBDevice.mounted()) return; }   // 8 s lead
  Contact c[kSlots];
  for (int round = 0; round < 3 && !done; ++round) {
    uint32_t t0 = millis();
    for (uint32_t t = 0; t < 2000; t = millis() - t0) {
      digitalWrite(LED_BUILTIN, (t / 50) & 1);
      round_at(t, c);
      if (!send(c)) { for (int j = 0; j < 5; ++j) blink(2, 100); done = true; break; }
      delay(2);
    }
    for (int i = 0; i < kSlots; ++i) c[i] = {false, 0, 0};
    send(c);
    delay(1000);
  }
  for (int i = 0; i < kSlots; ++i) c[i] = {false, 0, 0};
  send(c);
  done = true;
}
