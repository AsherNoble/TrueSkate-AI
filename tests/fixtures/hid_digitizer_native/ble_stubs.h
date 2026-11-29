#pragma once
// Minimal hardware boundary for compiling the actual digitizer sketch natively.
// The scheduler, parser, safety logic and telemetry are all production code.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

inline uint64_t fakeNowUs = 1000000;
inline uint32_t micros() { return static_cast<uint32_t>(fakeNowUs); }
inline uint32_t millis() { return static_cast<uint32_t>(fakeNowUs / 1000); }

struct SerialStub {
  std::string incoming, output;
  void begin(unsigned) {}
  int available() const { return static_cast<int>(incoming.size()); }
  char read() { char c = incoming.front(); incoming.erase(0, 1); return c; }
  void println(const char *s) { output += std::string(s) + '\n'; }
  template<class... Args> void printf(const char *format, Args... args) {
    char buffer[1024]; std::snprintf(buffer, sizeof(buffer), format, args...); output += buffer;
  }
};
inline SerialStub Serial;

using esp_bd_addr_t = uint8_t[6];
using esp_gap_ble_cb_event_t = int;
constexpr int ESP_GAP_BLE_UPDATE_CONN_PARAMS_EVT = 1;
constexpr int ESP_IO_CAP_NONE = 0;
constexpr int ESP_BLE_ENC_KEY_MASK = 1, ESP_BLE_ID_KEY_MASK = 2, ESP_OK = 0;
struct esp_ble_auth_cmpl_t { bool success; int fail_reason; };
struct esp_ble_gatts_cb_param_t {
  struct { uint8_t remote_bda[6]; struct { unsigned interval; } conn_params; } connect;
  struct { unsigned reason; } disconnect;
};
struct esp_ble_gap_cb_param_t {
  struct { int status; unsigned conn_int, latency, timeout; } update_conn_params;
};
struct esp_ble_conn_update_params_t { uint8_t bda[6]; unsigned min_int, max_int, latency, timeout; };
inline int esp_ble_gap_update_conn_params(esp_ble_conn_update_params_t *) { return ESP_OK; }
enum esp_power_level_t { ESP_PWR_LVL_N12 = 0, ESP_PWR_LVL_P3 = 5, ESP_PWR_LVL_P9 = 7 };
enum esp_ble_power_type_t { ESP_BLE_PWR_TYPE_CONN_HDL0, ESP_BLE_PWR_TYPE_CONN_HDL1, ESP_BLE_PWR_TYPE_CONN_HDL2,
                            ESP_BLE_PWR_TYPE_ADV = 9, ESP_BLE_PWR_TYPE_DEFAULT = 11 };
inline esp_power_level_t stub_tx_power = ESP_PWR_LVL_P3;
inline int esp_ble_tx_power_set(esp_ble_power_type_t, esp_power_level_t level) { stub_tx_power = level; return ESP_OK; }
inline esp_power_level_t esp_ble_tx_power_get(esp_ble_power_type_t) { return stub_tx_power; }

class BLECharacteristic;
class BLECharacteristicCallbacks {
public:
  enum Status { SUCCESS_INDICATE, SUCCESS_NOTIFY, ERROR_INDICATE_DISABLED,
                ERROR_NOTIFY_DISABLED, ERROR_GATT, ERROR_NO_CLIENT,
                ERROR_NO_SUBSCRIBER, ERROR_INDICATE_TIMEOUT, ERROR_INDICATE_FAILURE };
  virtual ~BLECharacteristicCallbacks() = default;
  virtual void onStatus(BLECharacteristic *, Status, uint32_t) {}
};
class BLEUUID { public: explicit BLEUUID(uint16_t) {} };
class BLEDescriptor { public: virtual ~BLEDescriptor() = default; };
class BLE2902 : public BLEDescriptor {
public:
  bool notifications = true;
  bool getNotifications() const { return notifications; }
};

inline uint16_t fakeWindow = 10;   // controller transmit window (esp_gatt_common_api.h)
inline uint16_t esp_ble_get_sendable_packets_num() { return fakeWindow; }

struct FakeReport { uint32_t timeUs; std::vector<uint8_t> bytes; };
inline std::vector<FakeReport> fakeReports;
inline int fakeNotifyStatus = BLECharacteristicCallbacks::SUCCESS_NOTIFY;
inline std::vector<int> fakeNotifyStatuses;
inline uint32_t fakeNotifyCode = 0, fakeNotifyDurationUs = 7;
inline bool fakeNotifyCallback = true;
class BLECharacteristic {
public:
  BLECharacteristicCallbacks *callbacks = nullptr;
  BLE2902 descriptor;
  std::vector<uint8_t> value;
  BLEDescriptor *getDescriptorByUUID(BLEUUID) { return &descriptor; }
  void setValue(const uint8_t *p, size_t n) { value.assign(p, p+n); }
  void setValue(const char *text) { value.assign(text, text+std::strlen(text)); }
  void setCallbacks(BLECharacteristicCallbacks *p) { callbacks = p; }
  void notify() {
    size_t call = fakeReports.size();
    fakeReports.push_back({micros(), value});
    fakeNowUs += fakeNotifyDurationUs;
    if (fakeNotifyCallback && callbacks)
      callbacks->onStatus(this, static_cast<BLECharacteristicCallbacks::Status>(
          call < fakeNotifyStatuses.size() ? fakeNotifyStatuses[call] : fakeNotifyStatus), fakeNotifyCode);
  }
};

class BLESecurityCallbacks {
public:
  virtual ~BLESecurityCallbacks() = default;
  virtual uint32_t onPassKeyRequest() { return 0; }
  virtual void onPassKeyNotify(uint32_t) {}
  virtual bool onSecurityRequest() { return false; }
  virtual bool onConfirmPIN(uint32_t) { return false; }
  virtual void onAuthenticationComplete(esp_ble_auth_cmpl_t) {}
};
class BLESecurity {
public:
  static void setAuthenticationMode(bool, bool, bool) {}
  static void setForceAuthentication(bool) {}
  static void setCapability(int) {}
  static void setInitEncryptionKey(int) {}
  static void setRespEncryptionKey(int) {}
};
class BLEServer;
class BLEServerCallbacks {
public:
  virtual ~BLEServerCallbacks() = default;
  virtual void onConnect(BLEServer *, esp_ble_gatts_cb_param_t *) {}
  virtual void onDisconnect(BLEServer *, esp_ble_gatts_cb_param_t *) {}
};
class BLEAdvertising {
public:
  void start() {}
  void setAppearance(int) {}
  void addServiceUUID(int) {}
};
class BLEServer {
public:
  BLEAdvertising advertising;
  void setCallbacks(BLEServerCallbacks *) {}
  BLEAdvertising *getAdvertising() { return &advertising; }
};
class BLEService { public: int getUUID() const { return 0; } };
class BLEHIDDevice {
public:
  explicit BLEHIDDevice(BLEServer *) {}
  BLECharacteristic characteristic;
  BLEService service;
  BLECharacteristic *inputReport(int) { return &characteristic; }
  BLECharacteristic *featureReport(int) { return &characteristic; }
  BLECharacteristic *manufacturer() { return &characteristic; }
  void pnp(int, int, int, int) {}
  void hidInfo(int, int) {}
  void reportMap(uint8_t *, size_t) {}
  void startServices() {}
  BLEService *hidService() { return &service; }
};
class BLEDevice {
public:
  static void init(const char *) {}
  static void setCustomGapHandler(void (*)(esp_gap_ble_cb_event_t, esp_ble_gap_cb_param_t *)) {}
  static void setSecurityCallbacks(BLESecurityCallbacks *) {}
  static BLEServer *createServer() { static BLEServer server; return &server; }
};
