"""Compile the actual UART bridge with a fake serial surface; no device access."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKETCH = ROOT / "hardware/pico_uart_bridge/pico_uart_bridge.ino"
ARDUINO_STUB = r'''
#pragma once
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>
constexpr uint32_t SERIAL_8N1 = 0x800001c;
struct HardwareSerial {
  std::vector<uint8_t> incoming, outgoing;
  size_t next=0, read_count=0, write_count=0, rx_size=0, tx_size=999;
  size_t write_limit=64, read_limit=64;
  int room=0, rx_pin=-1, tx_pin=-1;
  unsigned long baud=0;
  bool initialized=false, debug=false, fail_resize=false, fail_begin=false;
  size_t setRxBufferSize(size_t size) { assert(!initialized); rx_size=size; return fail_resize ? 0 : size; }
  size_t setTxBufferSize(size_t size) { assert(!initialized); tx_size=size; return size; }
  void setDebugOutput(bool value) { debug=value; }
  void begin(unsigned long speed,uint32_t config,int8_t rx=-1,int8_t tx=-1) {
    assert(rx_size==4096 && tx_size==0 && config==SERIAL_8N1);
    baud=speed; rx_pin=rx; tx_pin=tx; initialized=!fail_begin;
  }
  explicit operator bool() const { return initialized; }
  int available() { return int(incoming.size()-next); }
  int availableForWrite() { return room; }
  size_t read(uint8_t* destination,size_t requested) {
    assert(requested<=64);
    const auto n=std::min({requested,size_t(available()),read_limit});
    for(size_t i=0;i<n;++i) destination[i]=incoming[next++];
    read_count+=n; return n;
  }
  size_t write(const uint8_t* bytes,size_t requested) {
    assert(requested<=64 && int(requested)<=room);
    const auto n=std::min(requested,write_limit);
    outgoing.insert(outgoing.end(),bytes,bytes+n);
    room-=int(n); write_count+=n; return n;
  }
};
inline HardwareSerial Serial0,Serial2;
'''
HARNESS = r'''
#include "SKETCH_PATH"
static void reset() {
  Serial0={}; Serial2={}; hostToPico={}; picoToHost={}; bridgeReady=false;
}
static void feed(HardwareSerial& port,size_t count,uint8_t seed) {
  for(size_t i=0;i<count;++i) port.incoming.push_back(uint8_t(i+seed));
}
static void bounded_loop(int host_space,int pico_space) {
  Serial0.room=host_space; Serial2.room=pico_space;
  const auto r0=Serial0.read_count,r2=Serial2.read_count,w0=Serial0.write_count,w2=Serial2.write_count;
  loop();
  assert(Serial0.read_count-r0<=256 && Serial2.read_count-r2<=256);
  assert(Serial0.write_count-w0<=256 && Serial2.write_count-w2<=256);
}
int main() {
  reset(); setup();
  assert(bridgeReady && Serial0.baud==PICO_BRIDGE_HOST_BAUD && Serial2.baud==2000000);
  assert(Serial2.rx_pin==26 && Serial2.tx_pin==25);
  assert(!Serial0.debug && !Serial2.debug);
  feed(Serial0,8192,11); feed(Serial2,8192,127);
  // A full destination never consumes new input. Opposite direction progresses.
  bounded_loop(128,0);
  assert(Serial0.next==0 && Serial2.next==128 && Serial0.outgoing.size()==128);
  for(unsigned i=0;i<100;++i) bounded_loop(0,0);
  assert(Serial0.next==0 && Serial2.next==128);
  for(unsigned i=0;i<100;++i) bounded_loop(128,128);
  assert(Serial2.outgoing==Serial0.incoming && Serial0.outgoing==Serial2.incoming);
  // Simulate partial and zero writes; pending bytes must survive without reorder.
  reset(); setup(); feed(Serial0,1000,33); feed(Serial2,1000,77);
  Serial2.write_limit=0;
  bounded_loop(128,128);
  assert(Serial0.next==64 && Serial2.outgoing.empty());
  assert(Serial0.outgoing.size()==128);
  Serial0.read_limit=3; Serial2.write_limit=1;
  Serial2.read_limit=5; Serial0.write_limit=2;
  for(unsigned i=0;i<2000;++i) bounded_loop(128,128);
  assert(Serial2.outgoing==Serial0.incoming && Serial0.outgoing==Serial2.incoming);
  // Work remains bounded even if a mock advertises more than hardware FIFO space.
  reset(); setup(); feed(Serial0,1000,0); feed(Serial2,1000,1);
  bounded_loop(10000,10000);
  assert(Serial0.next==256 && Serial2.next==256);
  reset(); Serial0.fail_resize=true; setup();
  assert(!bridgeReady && !Serial0.initialized && !Serial2.initialized);
  reset(); Serial2.fail_begin=true; setup();
  assert(!bridgeReady); feed(Serial0,1000,0); bounded_loop(128,128);
  assert(Serial0.next==0);
}
'''


@pytest.fixture(scope="module")
def surface(tmp_path_factory):
    compiler = shutil.which("c++")
    assert compiler, "native C++ compiler required"
    folder = tmp_path_factory.mktemp("pico_uart_bridge")
    (folder / "Arduino.h").write_text(ARDUINO_STUB)
    source = folder / "bridge.cpp"
    source.write_text(HARNESS.replace("SKETCH_PATH", str(SKETCH)))
    return compiler, folder, source


def compile_surface(surface, defines):
    compiler, folder, source = surface
    return subprocess.run([compiler,"-std=c++17","-Wall","-Wextra","-Werror","-I",str(folder),*['-D'+value for value in defines],str(source),"-o",str(folder / "bridge")],capture_output=True,text=True)


@pytest.mark.parametrize("baud", [115200, 2000000])
def test_actual_sketch_bounded_bidirectional_forwarding(surface, baud):
    result=compile_surface(surface,["ARDUINO_ARCH_ESP32=1","CONFIG_IDF_TARGET_ESP32=1","CORE_DEBUG_LEVEL=0",f"PICO_BRIDGE_HOST_BAUD={baud}"])
    assert result.returncode==0,result.stderr
    subprocess.run([str(surface[1] / "bridge")],check=True,capture_output=True,text=True)


@pytest.mark.parametrize("defines,reason",[
    (["ARDUINO_ARCH_ESP32=1","CONFIG_IDF_TARGET_ESP32S3=1"],"classic ESP32"),
    (["ARDUINO_ARCH_ESP32=1","CONFIG_IDF_TARGET_ESP32=0"],"classic ESP32"),
    ([],"classic ESP32"),
    (["ARDUINO_ARCH_ESP32=1","CONFIG_IDF_TARGET_ESP32=1","ARDUINO_USB_CDC_ON_BOOT=1"],"native USB CDC"),
    (["ARDUINO_ARCH_ESP32=1","CONFIG_IDF_TARGET_ESP32=1","CORE_DEBUG_LEVEL=3"],"Core Debug Level"),
])
def test_unsupported_compile_surfaces_rejected(surface,defines,reason):
    result=compile_surface(surface,defines)
    assert result.returncode!=0
    assert reason in result.stderr


def test_boundary_capture_and_observers_count_accepted_bytes(surface):
    compiler,folder,_=surface
    source=folder/'audit.cpp'
    source.write_text(r'''
#include <Arduino.h>
#include "AUDIT_HEADER"
pico_audit::Capture<2048> input_capture,output_capture;
#define PICO_BRIDGE_AFTER_READ(p,b,n) input_capture.append(b,n)
#define PICO_BRIDGE_AFTER_WRITE(p,b,n) output_capture.append(b,n)
#include "SKETCH_PATH"
int main(){
  setup();assert(bridgeReady);
  for(unsigned i=0;i<1000;++i)Serial2.incoming.push_back(uint8_t(i));
  Serial0.write_limit=1;
  for(unsigned i=0;i<2000;++i){Serial0.room=128;Serial2.room=128;loop();}
  assert(input_capture.count==1000 && output_capture.count==1000);
  assert(input_capture.complete() && output_capture.complete());
  for(unsigned i=0;i<1000;++i)assert(input_capture.bytes[i]==uint8_t(i) && output_capture.bytes[i]==uint8_t(i));
  pico_audit::Capture<4> bounded;
  const uint8_t bytes[]={0,1,2,3,4,5};
  bounded.append(bytes,3);bounded.append(bytes+3,3);
  assert(bounded.count==6 && bounded.used==4 && !bounded.complete());
  pico_audit::Capture<9> known;
  const uint8_t check[]={'1','2','3','4','5','6','7','8','9'};
  known.append(check,9);assert(known.crc32c()==0xe3069283u);
  assert(bounded.bytes[3]==3); // never wrap/drop the beginning of evidence
}
'''.replace('SKETCH_PATH',str(SKETCH)).replace('AUDIT_HEADER',str(ROOT/'hardware/pico_uart_bridge/boundary_audit.h')))
    build=subprocess.run([compiler,'-std=c++17','-Wall','-Wextra','-Werror','-I',str(folder),
        '-DARDUINO_ARCH_ESP32=1','-DCONFIG_IDF_TARGET_ESP32=1','-DCORE_DEBUG_LEVEL=0',
        str(source),'-o',str(folder/'audit')],capture_output=True,text=True)
    assert build.returncode==0,build.stderr
    subprocess.run([str(folder/'audit')],check=True,capture_output=True,text=True)
