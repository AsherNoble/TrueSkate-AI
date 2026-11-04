"""Compile the actual ESP32 sketch with fake hardware; exercise fail-shut playback.

This does not emulate BLE delivery. It verifies production command handling,
scheduling, contact reports and buffered submission telemetry without a phone.
"""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def firmware(tmp_path_factory):
    directory = tmp_path_factory.mktemp('hid-digitizer-native')
    compiler = shutil.which('clang++') or shutil.which('g++')
    assert compiler, 'native C++ compiler required for digitizer safety tests'
    stub = ROOT / 'tests/fixtures/hid_digitizer_native/ble_stubs.h'
    for name in ('BLEDevice.h', 'BLEHIDDevice.h', 'BLE2902.h', 'BLESecurity.h', 'BLEServer.h', 'esp_gatt_common_api.h'):
        (directory / name).write_text(f'#include "{stub}"\n')
    source = directory / 'sketch_test.cpp'
    source.write_text(r'''
#include "ble_stubs.h"
#include "SKETCH_PATH"
#include <cassert>
#include <cstdlib>

static void command(const char *text) {
  std::vector<char> line(text, text + std::strlen(text)); line.push_back(0);
  handle(line.data());
}
static bool hasDown(const FakeReport &r) {
  for (int i=0; i<r.bytes[18]; ++i) if (r.bytes[i*6] & 1) return true;
  return false;
}
static void init() {
  static BLECharacteristic characteristic;
  static ReportCallbacks callbacks;
  characteristic.setCallbacks(&callbacks); input = &characteristic;
  connected = true; authStatus = 1; paramsRequested = true;
  command("HELLO T1"); command("UPALL");
}
static void queueDown(int count = 3) {
  command("QCLEAR");
  for (int i=0; i<count; ++i) command("Q 1 5000 6000 0 0 0 0 0 0");
  command("RUN 15000");
}
static void assertNeverRetouches(size_t after) {
  for (int i=0; i<10; ++i) { fakeNowUs += 20000; loop(); }
  for (size_t i=after; i<fakeReports.size(); ++i) assert(!hasDown(fakeReports[i]));
  assert(!playing && !anyDown());
}

int main(int argc, char **argv) {
  assert(argc==2); init(); const int test=std::atoi(argv[1]);
  if (test==0 || test==1) { // owner disconnect CANCEL or explicit UPALL
    queueDown(); loop(); assert(fakeReports.size()==1 && hasDown(fakeReports[0]));
    Serial.incoming = test==0 ? "CANCEL\n" : "UPALL\n";
    loop(); assert(!playing && queued==0 && !anyDown());
    assert(locked == (test==0)); assert(fakeReports.size()==2 && !hasDown(fakeReports.back()));
    assertNeverRetouches(1);
  } else if (test==2 || test==3) { // persistent disconnect or quick recovery with latched fault
    queueDown(); loop();
    linkFault=true; connected=test==3; loop();
    assert(locked && queued==0 && !playing);
    connected=true; assertNeverRetouches(1);
  } else if (test==4) { // delayed loop must time out BEFORE another queued down
    queueDown(); loop(); fakeNowUs += 101000; loop();
    assert(locked && queued==0 && Serial.output.find("ABORT live-timeout")!=std::string::npos);
    assertNeverRetouches(1);
  } else if (test==5 || test==6) { // known submission error or absent callback
    fakeNotifyStatus=BLECharacteristicCallbacks::ERROR_GATT; fakeNotifyCode=0x85;
    fakeNotifyCallback=test==5; queueDown(); loop();
    assert(locked && !playing && queued==0 && submissionCount==2);
    assert(submissions[0].status==(test==5 ? BLECharacteristicCallbacks::ERROR_GATT : -1));
    assert(submissions[0].code==(test==5 ? 0x85u : 0u));
    assert(Serial.output.find("PLAYED")==std::string::npos);
    assertNeverRetouches(1);
  } else if (test==7) { // legacy final-down behavior: immediate automatic lift retained
    queueDown(2); const uint32_t start=nextUs; loop();
    fakeNowUs=start+15000; loop();
    assert(!playing && fakeReports.size()==3 && !hasDown(fakeReports[2]));
    assert(fakeReports[2].timeUs-fakeReports[1].timeUs==fakeNotifyDurationUs);
    assert(submissionCount==3 && submissions[2].scheduledUs==0);
    assert(Serial.output.find("PLAYED 2 late_max_us=0")!=std::string::npos);
  } else if (test==8) { // explicit final UP is scheduled, with no duplicate automatic lift
    command("QCLEAR"); command("Q 1 5000 6000 0 0 0 0 0 0");
    command("Q 0 0 0 0 0 0 0 0 0"); command("RUN 15000");
    const uint32_t start=nextUs; loop(); fakeNowUs=start+15000; loop();
    assert(!playing && fakeReports.size()==2 && !hasDown(fakeReports[1]));
    assert(fakeReports[1].timeUs-fakeReports[0].timeUs==15000);
    assert(submissions[1].scheduledUs==start+15000 && submissionCount==2);
  } else if (test==9) { // telemetry captures duration/timing; does not print during each sample
    queueDown(); const std::string before=Serial.output; const uint32_t target=nextUs;
    fakeNowUs=target+38; fakeNotifyDurationUs=123; loop();
    assert(Serial.output==before && submissionCount==1);
    const Submission &s=submissions[0];
    assert(s.scheduledUs==target && s.beforeUs==target+38 && s.afterUs-s.beforeUs==123);
    assert(s.status==BLECharacteristicCallbacks::SUCCESS_NOTIFY && s.downMask==1 && s.liftMask==0);
    command("CANCEL"); command("TLOG");
    assert(Serial.output.find("TLOG_BEGIN 2")!=std::string::npos);
    assert(Serial.output.find("TLOG_END 2 overflow=0")!=std::string::npos);
  } else if (test==10) { // a failed terminal lift must never produce PLAYED success
    fakeNotifyStatuses={BLECharacteristicCallbacks::SUCCESS_NOTIFY, BLECharacteristicCallbacks::ERROR_GATT};
    queueDown(1); loop(); assert(locked && !playing && !anyDown());
    assert(Serial.output.find("PLAYED")==std::string::npos);
    assert(submissionCount==2 && submissions[1].liftMask==1);
  } else if (test==11) { // staged legacy commands cannot perturb an active queue
    queueDown(); command("C 1 8000 7000"); command("U 0"); command("S");
    assert(!down[1] && !anyDown() && fakeReports.empty());
    command("TLOG"); assert(Serial.output.find("ERR busy")!=std::string::npos);
  } else if (test==12) { // watchdog and deadline comparisons survive micros() wrap
    fakeNowUs=0xfffffff0ULL; queueDown(2); loop();
    fakeNowUs += 15000; loop(); assert(!playing && fakeReports.size()==3);
    assert(submissions[1].scheduledUs==14984);
  } else if (test==13) { // live F submission failure also stops and locks
    fakeNotifyStatus=BLECharacteristicCallbacks::ERROR_GATT;
    command("F 1 5000 6000 0 0 0 0 0 0");
    assert(locked && !playing && !anyDown());
    assertNeverRetouches(1);
  } else if (test==14) { // a >100ms queued step would defeat the live-contact watchdog
    command("Q 1 5000 6000 0 0 0 0 0 0"); command("RUN 100001");
    assert(!playing && Serial.output.find("ERR run")!=std::string::npos);
  } else if (test==15) { // clock brackets expose board micros without warming BLE
    fakeNowUs=0x100000021ULL; command("CLOCK");
    assert(Serial.output.find("CLOCK us=33")!=std::string::npos && fakeReports.empty());
    queueDown(); const auto before=Serial.output; command("CLOCK");
    assert(Serial.output.substr(before.size())=="ERR busy\n" && fakeReports.empty());
  } else if (test==16) { // a fault during no-finger warmup cannot let the first down occur later
    command("Q 0 0 0 0 0 0 0 0 0"); command("Q 1 5000 6000 0 0 0 0 0 0");
    command("RUN 15000"); loop(); assert(!anyDown());
    linkFault=true; loop(); assert(locked && !playing && queued==0);
    assertNeverRetouches(0);
  } else if (test==17) { // the 100ms contact watchdog also survives millis() wrap
    fakeNowUs=(1ULL<<32)*1000-50000; queueDown(); loop();
    fakeNowUs += 101000; loop(); assert(locked && !playing && !anyDown());
    assertNeverRetouches(1);
  } else if (test==18) { // transmit power: set and read back while idle, refused while playing or out of range
    command("TXP 7"); assert(Serial.output.find("TXP level=7")!=std::string::npos && fakeReports.empty());
    command("TXP 8"); assert(Serial.output.find("ERR txp")!=std::string::npos);
    queueDown(); const auto before=Serial.output; command("TXP 0");
    assert(Serial.output.substr(before.size())=="ERR txp\n" && stub_tx_power==ESP_PWR_LVL_P9);
  } else if (test==19) { // connection parameters: re-requested while idle, refused while playing or malformed
    command("CONN 9 12 0 700"); assert(Serial.output.find("PARAMS request=1")!=std::string::npos && fakeReports.empty());
    auto before=Serial.output; command("CONN 9 12 0"); assert(Serial.output.substr(before.size())=="ERR conn\n");
    queueDown(); before=Serial.output; command("CONN 12 12 0 700"); assert(Serial.output.substr(before.size())=="ERR conn\n");
  } else if (test==20) { // credit log: window changes from RUN are timestamped and dumped only while idle
    fakeNowUs=2000000; queueDown(2); fakeWindow=9; loop();
    fakeNowUs+=1500; fakeWindow=10; loop();
    auto before=Serial.output; command("CLOG"); assert(Serial.output.substr(before.size())=="ERR busy\n");
    for (int i=0; i<10; ++i) { fakeNowUs+=20000; loop(); }
    command("CLOG");
    assert(Serial.output.find("CLOG 0 us=2000000 window=10")!=std::string::npos);
    assert(Serial.output.find("CLOG 1 us=2000000 window=9")!=std::string::npos);
    assert(Serial.output.find("CLOG 2 us=2001507 window=10")!=std::string::npos);
    assert(Serial.output.find("CLOG_END 3 overflow=0")!=std::string::npos);
  } else { assert(false); }
}
'''.replace('SKETCH_PATH', str(ROOT / 'hardware/hid_digitizer/hid_digitizer.ino')))
    executable = directory / 'firmware'
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(directory),
                    '-I', str(stub.parent), str(source), '-o', str(executable)], check=True, capture_output=True)
    return executable


@pytest.mark.parametrize('scenario', range(21), ids=[
    'owner-disconnect-cancel', 'upall-stops-playback', 'link-down', 'latched-link-fault',
    'timeout-before-due-frame', 'notify-error', 'missing-notify-status', 'legacy-terminal-lift',
    'scheduled-terminal-up', 'buffered-submission-telemetry', 'failed-terminal-lift',
    'no-live-command-interleaving', 'micros-wrap', 'live-notify-error', 'step-watchdog-cap', 'clock-no-ble-send',
    'fault-during-warmup', 'millis-wrap-watchdog', 'tx-power', 'conn-params', 'credit-log',
])
def test_actual_firmware_safety_and_telemetry(firmware, scenario):
    subprocess.run([str(firmware), str(scenario)], check=True, capture_output=True)
