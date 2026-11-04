// Bluetooth LE multi-touch digitizer test firmware (3 contacts, absolute 0..10000).
// Descriptor and frame layout follow sakx7/iOSBleDigitizer (MIT, d572ce99): iOS only
// admits digitizer input while Accessibility > Zoom is on (set to 1x). Diagnostic only.
//
// Serial (115200, one command per line, via hid_bridge.py):
//   HELLO T1          -> HELLO T1
//   C <id> <x> <y>    stage contact id (0..2) down at x,y (0..10000) -> OK
//   U <id>            stage contact id up (sent as a lifting frame) -> OK
//   S                 send one frame with every staged contact -> OK
//   F d0 x0 y0 d1 x1 y1 d2 x2 y2   whole frame in one line (d: 1 down, 0 up) -> OK
//   UPALL             lift every contact now -> OK
//   STATUS
//   QCLEAR            empty the playback queue -> OK
//   Q d0 x0 y0 d1 x1 y1 d2 x2 y2   append one frame to the queue (as F, not sent) -> OK
//   RUN <step_us>     play the queue on the board's own clock, one frame every step_us, then lift
//                     -> OK, and when done: PLAYED <frames> late_max_us=<worst lateness>
//                     (the rig's sends ran up to ~30 ms late under load; the board's clock does not)
//   TLOG              dump buffered RUN submission telemetry while idle (no logging in the timed loop)
//                     TLOG_BEGIN n; TLOG rows; TLOG_END n overflow=0. Status 1 is SUCCESS_NOTIFY:
//                     stack submission, NOT phone receipt. -1 means callback missing; -2 not ready.
//   CLOG              dump the controller transmit-window log of the last RUN while idle: every change of
//                     esp_ble_get_sendable_packets_num() (free controller buffers; a notify takes one, the
//                     controller's packets-completed event returns it) from RUN until CLOG, with board micros()
//                     -> CLOG_BEGIN n; CLOG <i> us=<t> window=<w>; CLOG_END n overflow=0
//   CLOCK             CLOCK us=<board micros()> while idle, for host RTT clock brackets (no BLE send)
//   CONN <min> <max> <latency> <timeout>   ask the phone again for connection parameters while idle (intervals in
//                     1.25 ms units, timeout in 10 ms units) -> PARAMS request=1; the phone answers in a PARAMS line
//   TXP <0..7>        radio transmit power while idle (0 = -12 dBm ... 5 = +3 dBm default ... 7 = +9 dBm), for
//                     the default, advertising and first connection handles -> TXP level=<read back for handle 0>
// Any contact held with no command for 100 ms is lifted (ABORT live-timeout); C is then
// refused until UPALL. CANCEL (sent by the bridge when its owner disconnects) lifts and locks.
#include <BLEDevice.h>
#include <BLEHIDDevice.h>
#include <BLE2902.h>
#include <BLESecurity.h>
#include <BLEServer.h>
#include <esp_gatt_common_api.h>

constexpr int kSlots = 3;
constexpr int kContactBytes = 6;
constexpr int kReportLen = kSlots * kContactBytes + 1;
constexpr uint32_t kLiftMs = 100;

static const uint8_t kHeader[] = {
  0x05, 0x0D, 0x09, 0x04, 0xA1, 0x01, 0x85, 0x01,
  0x15, 0x00, 0x25, 0x01, 0x35, 0x00, 0x45, 0x00, 0x55, 0x00, 0x65, 0x00,
  0x75, 0x01, 0x95, 0x02,
};
static const uint8_t kContact[] = {
  0xA4, 0x09, 0x22, 0xA1, 0x02,
  0x09, 0x42, 0x09, 0x47, 0x81, 0x02,     // tip switch + confidence
  0x95, 0x06, 0x81, 0x03,                 // padding
  0x09, 0x51, 0x25, 0x7F, 0x75, 0x08, 0x95, 0x01, 0x81, 0x02,  // contact id
  0x05, 0x01, 0x09, 0x01, 0xA1, 0x00, 0x09, 0x30, 0x09, 0x31,
  0x26, 0x10, 0x27, 0x75, 0x10, 0x95, 0x02, 0x81, 0x02, 0xC0,  // x, y 0..10000
  0xB4, 0xC0,
};
static const uint8_t kTail[] = {
  0x09, 0x54, 0x25, kSlots, 0x75, 0x08, 0x95, 0x01, 0x81, 0x02,  // contact count
  0x85, 0x02, 0x09, 0x55, 0xB1, 0x02, 0xC0,                      // contact count maximum
};
static uint8_t reportMap[sizeof(kHeader) + kSlots * sizeof(kContact) + sizeof(kTail)];

static BLEHIDDevice *hid = nullptr;
static BLECharacteristic *input = nullptr;
static volatile bool connected = false, linkFault = false;
static volatile int authStatus = -1;
static bool protocolReady = false, locked = false;
static bool down[kSlots] = {}, lifting[kSlots] = {};
static uint16_t px[kSlots] = {}, py[kSlots] = {};
static uint32_t lastCommandMs = 0;
static esp_bd_addr_t peer = {0};
constexpr int kQueueMax = 600;
static int16_t queue[kQueueMax][9];
static int queued = 0, playPos = 0;
static bool playing = false;
static uint32_t stepUs = 0, nextUs = 0, lateMaxUs = 0;
static bool paramsRequested = false;

// Keep timing telemetry in RAM; printing each report would perturb the experiment.
// One entry per queued report plus the automatic terminal/emergency lift.
struct Submission {
  uint32_t scheduledUs, beforeUs, afterUs, code;
  int status;
  uint8_t downMask, liftMask;
};
constexpr int kTraceMax = kQueueMax + 2;
static Submission submissions[kTraceMax];
static int submissionCount = 0;
static bool tracing = false, traceOverflow = false;
// When the controller returns a report's buffer (on hand-off, on transmit or on the phone's acknowledgement)
// decides whether playback can wait for delivery; log each window change from RUN until CLOG.
struct Credit { uint32_t us; uint16_t window; };
constexpr int kCreditMax = 2400;
static Credit credits[kCreditMax];
static int creditCount = 0;
static bool creditTracing = false, creditOverflow = false;
static uint16_t lastWindow = 0xFFFF;
static void sampleCredits() {
  if (!creditTracing) return;
  const uint16_t w = esp_ble_get_sendable_packets_num();
  if (w == lastWindow) return;
  lastWindow = w;
  if (creditCount < kCreditMax) credits[creditCount++] = {micros(), w};
  else creditOverflow = true;
}
static volatile int notifyStatus = -1;
static volatile uint32_t notifyCode = 0;

class ReportCallbacks : public BLECharacteristicCallbacks {
  void onStatus(BLECharacteristic *, Status status, uint32_t code) override {
    // Arduino 3.3.8 Bluedroid invokes this inline during notify(). A missing
    // callback is a submission failure; never interpret silence as success.
    notifyCode = code;
    notifyStatus = static_cast<int>(status);
  }
};

class Security : public BLESecurityCallbacks {
  uint32_t onPassKeyRequest() override { return 0; }
  void onPassKeyNotify(uint32_t) override {}
  bool onSecurityRequest() override { return true; }
  bool onConfirmPIN(uint32_t) override { return true; }
  void onAuthenticationComplete(esp_ble_auth_cmpl_t d) override {
    authStatus = d.success ? 1 : 0;
    if (!d.success) linkFault = true;
    Serial.printf("AUTH success=%d reason=%d\n", d.success ? 1 : 0, d.fail_reason);
  }
};

class ServerEvents : public BLEServerCallbacks {
  void onConnect(BLEServer *, esp_ble_gatts_cb_param_t *p) override {
    connected = true; authStatus = -1; paramsRequested = false;
    memcpy(peer, p->connect.remote_bda, sizeof(peer));
    Serial.printf("CONN connect interval_us=%u\n", p->connect.conn_params.interval * 1250u);
  }
  void onDisconnect(BLEServer *s, esp_ble_gatts_cb_param_t *p) override {
    connected = false; authStatus = -1; linkFault = true;
    Serial.printf("CONN disconnect reason=0x%02x\n", p->disconnect.reason);
    s->getAdvertising()->start();
  }
};

static bool subscribed() {
  BLEDescriptor *c = input ? input->getDescriptorByUUID(BLEUUID(static_cast<uint16_t>(0x2902))) : nullptr;
  return c && static_cast<BLE2902 *>(c)->getNotifications();
}
static bool ready() { return connected && authStatus == 1 && subscribed(); }

// The interval iOS actually grants (it may refuse a request and keep its default).
static void gapEvent(esp_gap_ble_cb_event_t event, esp_ble_gap_cb_param_t *p) {
  if (event == ESP_GAP_BLE_UPDATE_CONN_PARAMS_EVT)
    Serial.printf("PARAMS status=%d interval_us=%u latency=%u timeout_ms=%u\n", p->update_conn_params.status,
                  p->update_conn_params.conn_int * 1250u, p->update_conn_params.latency, p->update_conn_params.timeout * 10u);
}

// One snapshot: every down contact, lifting ones with tip=0 (then forgotten).
static bool sendFrame(uint32_t scheduledUs = 0) {
  uint8_t frame[kReportLen] = {};
  int n = 0; uint8_t downMask = 0, liftMask = 0;
  for (int i = 0; i < kSlots; ++i) {
    if (!down[i]) continue;
    if (lifting[i]) liftMask |= 1 << i;
    else downMask |= 1 << i;
    uint8_t *c = frame + n * kContactBytes;
    c[0] = lifting[i] ? 0x02 : 0x03; c[1] = i;
    c[2] = px[i] & 0xFF; c[3] = px[i] >> 8; c[4] = py[i] & 0xFF; c[5] = py[i] >> 8;
    ++n;
  }
  frame[kSlots * kContactBytes] = n;
  notifyStatus = -2; notifyCode = 0;
  uint32_t before = micros();
  if (ready() && !linkFault) {
    input->setValue(frame, sizeof(frame));
    notifyStatus = -1;
    before = micros();
    input->notify();
  }
  uint32_t after = micros();
  sampleCredits();
  const int status = notifyStatus;
  bool sent = status == BLECharacteristicCallbacks::SUCCESS_NOTIFY && ready() && !linkFault;
  if (tracing) {
    if (submissionCount < kTraceMax)
      submissions[submissionCount++] = {scheduledUs, before, after, notifyCode, status, downMask, liftMask};
    else { traceOverflow = true; sent = false; }
  }
  if (sent) for (int i = 0; i < kSlots; ++i) if (lifting[i]) { down[i] = lifting[i] = false; }
  return sent;
}

static bool anyDown() { for (bool d : down) if (d) return true; return false; }

static bool liftAll() {
  for (int i = 0; i < kSlots; ++i) if (down[i]) lifting[i] = true;
  bool sent = !anyDown() || sendFrame();
  for (int i = 0; i < kSlots; ++i) down[i] = lifting[i] = false;
  return sent;
}

static void stopPlayback(bool lock) {
  // Stop the source of future touches BEFORE attempting a lift. CANCEL must
  // remain final even if the radio is gone and the lift cannot be submitted.
  playing = false; queued = playPos = 0;
  bool lifted = liftAll();
  tracing = false;
  locked = lock || !lifted;
}

static bool parseFrame(const char *text, long v[9]) {
  if (sscanf(text, "%ld %ld %ld %ld %ld %ld %ld %ld %ld", v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6, v + 7, v + 8) != 9)
    return false;
  for (int i = 0; i < kSlots; ++i) {
    long d = v[3 * i], x = v[3 * i + 1], y = v[3 * i + 2];
    if ((d != 0 && d != 1) || x < 0 || x > 10000 || y < 0 || y > 10000) return false;
  }
  return true;
}

static void applyFrame(const long v[9]) {
  for (int i = 0; i < kSlots; ++i) {
    if (v[3 * i]) { down[i] = true; lifting[i] = false; px[i] = v[3 * i + 1]; py[i] = v[3 * i + 2]; }
    else if (down[i]) lifting[i] = true;
  }
}

static void handle(char *line) {
  int id; long x, y;
  if (strcmp(line, "HELLO T1") == 0) { protocolReady = true; Serial.println("HELLO T1"); return; }
  lastCommandMs = millis();
  if (strcmp(line, "CANCEL") == 0) { stopPlayback(true); Serial.println("ABORT cancel"); return; }
  if (!protocolReady) { Serial.println("ERR protocol requires HELLO T1"); return; }
  if (strcmp(line, "STATUS") == 0) {
    Serial.printf("STATUS connected=%d auth=%d subscribed=%d locked=%d down=%d%d%d\n", connected, authStatus,
                  subscribed(), locked, down[0], down[1], down[2]);
  } else if (strcmp(line, "UPALL") == 0) {
    stopPlayback(false); Serial.println(locked ? "ERR lift" : "OK");
  } else if (strcmp(line, "CLOCK") == 0) {
    if (playing) { Serial.println("ERR busy"); return; }
    Serial.printf("CLOCK us=%lu\n", static_cast<unsigned long>(micros()));
  } else if (strncmp(line, "CONN ", 5) == 0) {
    unsigned mn, mx, lat, to;
    if (playing || !ready() || sscanf(line + 5, "%u %u %u %u", &mn, &mx, &lat, &to) != 4 || mn < 6 || mx < mn || mx > 3200 ||
        lat > 499 || to < 10 || to > 3200) { Serial.println("ERR conn"); return; }
    esp_ble_conn_update_params_t prm = {};
    memcpy(prm.bda, peer, sizeof(peer));
    prm.min_int = mn; prm.max_int = mx; prm.latency = lat; prm.timeout = to;
    Serial.printf("PARAMS request=%d\n", esp_ble_gap_update_conn_params(&prm) == ESP_OK);
  } else if (sscanf(line, "TXP %d", &id) == 1) {
    if (playing || id < ESP_PWR_LVL_N12 || id > ESP_PWR_LVL_P9) { Serial.println("ERR txp"); return; }
    const esp_ble_power_type_t types[] = {ESP_BLE_PWR_TYPE_DEFAULT, ESP_BLE_PWR_TYPE_ADV, ESP_BLE_PWR_TYPE_CONN_HDL0,
                                          ESP_BLE_PWR_TYPE_CONN_HDL1, ESP_BLE_PWR_TYPE_CONN_HDL2};
    for (esp_ble_power_type_t t : types) esp_ble_tx_power_set(t, static_cast<esp_power_level_t>(id));
    Serial.printf("TXP level=%d\n", static_cast<int>(esp_ble_tx_power_get(ESP_BLE_PWR_TYPE_CONN_HDL0)));
  } else if (strcmp(line, "CLOG") == 0) {
    if (playing) { Serial.println("ERR busy"); return; }
    creditTracing = false;
    Serial.printf("CLOG_BEGIN %d\n", creditCount);
    for (int i = 0; i < creditCount; ++i)
      Serial.printf("CLOG %d us=%lu window=%u\n", i, static_cast<unsigned long>(credits[i].us), credits[i].window);
    Serial.printf("CLOG_END %d overflow=%d\n", creditCount, creditOverflow);
  } else if (strcmp(line, "TLOG") == 0) {
    if (playing) { Serial.println("ERR busy"); return; }
    Serial.printf("TLOG_BEGIN %d\n", submissionCount);
    for (int i = 0; i < submissionCount; ++i) {
      const Submission &s = submissions[i];
      Serial.printf("TLOG %d scheduled_us=%lu before_us=%lu after_us=%lu status=%d code=%lu down_mask=%u lift_mask=%u\n",
                    i, static_cast<unsigned long>(s.scheduledUs), static_cast<unsigned long>(s.beforeUs),
                    static_cast<unsigned long>(s.afterUs), s.status, static_cast<unsigned long>(s.code), s.downMask, s.liftMask);
    }
    Serial.printf("TLOG_END %d overflow=%d\n", submissionCount, traceOverflow);
  } else if (sscanf(line, "C %d %ld %ld", &id, &x, &y) == 3) {
    if (locked || playing || id < 0 || id >= kSlots || x < 0 || x > 10000 || y < 0 || y > 10000) { Serial.println("ERR contact"); return; }
    down[id] = true; lifting[id] = false; px[id] = x; py[id] = y; Serial.println("OK");
  } else if (sscanf(line, "U %d", &id) == 1) {
    if (playing || id < 0 || id >= kSlots) { Serial.println("ERR up"); return; }
    if (down[id]) lifting[id] = true;
    Serial.println("OK");
  } else if (strcmp(line, "S") == 0) {
    if (locked || playing) { Serial.println("ERR send"); return; }
    bool sent = sendFrame();
    if (!sent) stopPlayback(true);
    Serial.println(sent ? "OK" : "ERR send");
  } else if (strncmp(line, "F ", 2) == 0) {
    long v[9];
    if (locked || playing || !parseFrame(line + 2, v)) { Serial.println("ERR frame"); return; }
    applyFrame(v);
    bool sent = sendFrame();
    if (!sent) stopPlayback(true);
    Serial.println(sent ? "OK" : "ERR send");
  } else if (strcmp(line, "QCLEAR") == 0) {
    if (playing) { Serial.println("ERR busy"); return; }
    queued = 0; Serial.println("OK");
  } else if (strncmp(line, "Q ", 2) == 0) {
    long v[9];
    if (playing || queued >= kQueueMax || !parseFrame(line + 2, v)) { Serial.println("ERR queue"); return; }
    for (int i = 0; i < 9; ++i) queue[queued][i] = v[i];
    ++queued; Serial.println("OK");
  } else if (strncmp(line, "RUN ", 4) == 0) {
    unsigned long step = 0;
    if (sscanf(line + 4, "%lu", &step) != 1 || locked || playing || !queued || step < 1000 || step > kLiftMs * 1000 || !ready()) {
      Serial.println("ERR run"); return;
    }
    stepUs = step; playing = true; playPos = 0; lateMaxUs = 0; nextUs = micros();
    submissionCount = 0; traceOverflow = false; tracing = true;
    creditCount = 0; creditOverflow = false; lastWindow = 0xFFFF; creditTracing = true; sampleCredits();
    Serial.println("OK");
  } else {
    Serial.println("ERR unknown");
  }
}

void setup() {
  Serial.begin(115200);
  size_t n = 0;
  memcpy(reportMap + n, kHeader, sizeof(kHeader)); n += sizeof(kHeader);
  for (int i = 0; i < kSlots; ++i) { memcpy(reportMap + n, kContact, sizeof(kContact)); n += sizeof(kContact); }
  memcpy(reportMap + n, kTail, sizeof(kTail));
  BLEDevice::init("TrueSkate Touch");
  BLEDevice::setCustomGapHandler(gapEvent);
  BLEDevice::setSecurityCallbacks(new Security());
  BLEServer *server = BLEDevice::createServer();
  server->setCallbacks(new ServerEvents());
  hid = new BLEHIDDevice(server);
  input = hid->inputReport(1);
  input->setCallbacks(new ReportCallbacks());
  BLECharacteristic *feature = hid->featureReport(2);
  uint8_t maxContacts = kSlots;
  feature->setValue(&maxContacts, 1);
  hid->manufacturer()->setValue("TrueSkate-AI");
  hid->pnp(0x02, 0x05AC, 0x0001, 0x0001);   // as in iOSBleDigitizer
  hid->hidInfo(0x00, 0x01);
  // (bonding, mitm, sc): the uint8_t overload leaves security off on core 3.3.x.
  BLESecurity::setAuthenticationMode(true, false, true);
  BLESecurity::setForceAuthentication(true);
  BLESecurity::setCapability(ESP_IO_CAP_NONE);
  BLESecurity::setInitEncryptionKey(ESP_BLE_ENC_KEY_MASK | ESP_BLE_ID_KEY_MASK);
  BLESecurity::setRespEncryptionKey(ESP_BLE_ENC_KEY_MASK | ESP_BLE_ID_KEY_MASK);
  hid->reportMap(reportMap, sizeof(reportMap));
  hid->startServices();
  BLEAdvertising *adv = server->getAdvertising();
  adv->setAppearance(0x03C2);   // HID digitizer tablet
  adv->addServiceUUID(hid->hidService()->getUUID());
  adv->start();
  Serial.println("READY");
}

void loop() {
  sampleCredits();
  static char line[64];
  static size_t len = 0;
  static bool discard = false;
  for (unsigned budget = 0; Serial.available() && budget < 1024; ++budget) {
    char c = Serial.read();
    if (c == '\n') {
      line[len] = 0;
      if (!discard && len) { handle(line); lastCommandMs = millis(); }  // a slow send is not host silence
      len = 0; discard = false; continue;
    }
    if (c < 32 || c > 126 || len == sizeof(line) - 1) { discard = true; continue; }
    if (!discard) line[len++] = c;
  }
  // Safety checks precede playback: a late loop must not replay another down
  // frame and refresh its own watchdog after the deadline has already expired.
  if (linkFault || (playing && !ready())) {
    bool active = playing || anyDown();
    if (active) { stopPlayback(true); Serial.println("ABORT live-link"); }
    linkFault = false;
  }
  if (anyDown() && static_cast<uint32_t>(millis() - lastCommandMs) > kLiftMs) {
    stopPlayback(true); Serial.println("ABORT live-timeout");
  }
  if (playing && locked) { stopPlayback(true); Serial.println("ABORT play-locked"); }
  if (playing && static_cast<int32_t>(micros() - nextUs) >= 0) {   // queued playback on the board's clock
    uint32_t late = micros() - nextUs;
    if (late > lateMaxUs) lateMaxUs = late;
    long v[9];
    for (int i = 0; i < 9; ++i) v[i] = queue[playPos][i];
    applyFrame(v);
    bool sent = sendFrame(nextUs);
    lastCommandMs = millis();
    nextUs += stepUs;
    if (!sent || ++playPos >= queued) {
      int completed = playPos;
      playing = false;
      bool lifted = liftAll();
      tracing = false;
      if (sent && lifted && !traceOverflow) Serial.printf("PLAYED %d late_max_us=%lu\n", completed, static_cast<unsigned long>(lateMaxUs));
      else { queued = playPos = 0; locked = true; Serial.println("ABORT play-send"); }
    }
  }
  if (ready() && !paramsRequested) {  // ask for 15 ms (Apple accepts min = max = 15 ms); the timeout must be 6-18 s
    paramsRequested = true;           // (Accessory Design Guidelines R32 57.6): the old 4 s got the request refused
    esp_ble_conn_update_params_t prm = {};
    memcpy(prm.bda, peer, sizeof(peer));
    prm.min_int = 12; prm.max_int = 12; prm.latency = 0; prm.timeout = 700;
    Serial.printf("PARAMS request=%d\n", esp_ble_gap_update_conn_params(&prm) == ESP_OK);
  }
}
