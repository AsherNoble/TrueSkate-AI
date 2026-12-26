// Capture a USB iPhone's screen via CoreMediaIO/AVFoundation (QuickTime route).
// usage: ioscap <udid> <seconds> <outdir> [every=6] [stream_fifo] [width=207] [height=448] [flip=0]
//   outdir/frames.tsv (arrival_ns, pts_s, w, h); every Nth frame as a 207x448 JPEG (0 = none).
//   stream_fifo: every frame, scaled to width x height BGRA, written to that FIFO as a 16-byte
//   little-endian header (arrival_ns u64, index u32, width u16, height u16) then the pixels,
//   top row first. Frames are dropped until a reader opens the FIFO; the app exits when the
//   reader goes away or <seconds> pass.
import AVFoundation
import CoreMediaIO
import CoreImage
import Foundation

signal(SIGPIPE, SIG_IGN)
let args = CommandLine.arguments
let udid = args[1], seconds = Double(args[2])!, out = args[3]
let every = args.count > 4 ? Int(args[4])! : 6
let streamPath: String? = args.count > 5 ? args[5] : nil
let streamW = args.count > 6 ? Int(args[6])! : 207, streamH = args.count > 7 ? Int(args[7])! : 448
let flipStream = args.count > 8 && args[8] == "1"   // set by test if rows arrive bottom-up
try? FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
var prop = CMIOObjectPropertyAddress(mSelector: CMIOObjectPropertySelector(kCMIOHardwarePropertyAllowScreenCaptureDevices),
                                     mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
                                     mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain))
var allow: UInt32 = 1
CMIOObjectSetPropertyData(CMIOObjectID(kCMIOObjectSystemObject), &prop, 0, nil, UInt32(MemoryLayout<UInt32>.size), &allow)
print("auth", AVCaptureDevice.authorizationStatus(for: .video).rawValue)
if AVCaptureDevice.authorizationStatus(for: .video) != .authorized {
  var answered = false
  AVCaptureDevice.requestAccess(for: .video) { ok in print("access", ok); answered = true }
  let deadline = Date().addingTimeInterval(300)
  while !answered && Date() < deadline { RunLoop.current.run(until: Date().addingTimeInterval(0.2)) }
  if AVCaptureDevice.authorizationStatus(for: .video) != .authorized { print("NOT_AUTHORIZED"); exit(3) }
}
func same(_ a: String, _ b: String) -> Bool {
  a.lowercased().replacingOccurrences(of: "-", with: "") == b.lowercased().replacingOccurrences(of: "-", with: "")
}
var device: AVCaptureDevice? = nil
for _ in 0..<50 {   // devices appear asynchronously after enabling
  let found = AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .muxed, position: .unspecified).devices
              + AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .video, position: .unspecified).devices
  if udid.hasPrefix("display-name=") {
    let name = String(udid.dropFirst("display-name=".count))
    let screens = AVCaptureDevice.devices().filter {
      $0.hasMediaType(.muxed) && $0.modelID == "iOS Device" && $0.localizedName == name
    }
    if screens.count > 1 { print("AMBIGUOUS_DISPLAY_NAME"); exit(2) }
    device = screens.first
  } else {
    device = found.first { same($0.uniqueID, udid) }
  }
  if device != nil { break }
  RunLoop.current.run(until: Date().addingTimeInterval(0.2))
}
guard let dev = device else { print("NO_DEVICE"); exit(2) }
let session = AVCaptureSession()
session.addInput(try AVCaptureDeviceInput(device: dev))

final class Sink: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
  var rows: [String] = []; var n = 0; var fd: Int32 = -1; var readerGone = false
  let ctx = CIContext(); let out: String; let every: Int
  let w: Int, h: Int; var pixels: [UInt8]
  init(out: String, every: Int, w: Int, h: Int) {
    self.out = out; self.every = every; self.w = w; self.h = h; pixels = [UInt8](repeating: 0, count: w * h * 4)
  }
  func captureOutput(_ o: AVCaptureOutput, didOutput sb: CMSampleBuffer, from c: AVCaptureConnection) {
    let t = DispatchTime.now().uptimeNanoseconds
    guard let px = CMSampleBufferGetImageBuffer(sb) else { return }
    let sw = CVPixelBufferGetWidth(px), sh = CVPixelBufferGetHeight(px)
    rows.append("\(t)\t\(CMSampleBufferGetPresentationTimeStamp(sb).seconds)\t\(sw)\t\(sh)")
    let image = CIImage(cvPixelBuffer: px)
    if every > 0 && n % every == 0 {
      let small = image.transformed(by: CGAffineTransform(scaleX: 207.0 / Double(sw), y: 448.0 / Double(sh)))
      try? ctx.writeJPEGRepresentation(of: small, to: URL(fileURLWithPath: "\(out)/f\(String(format: "%05d", n))-\(t).jpg"),
                                       colorSpace: CGColorSpaceCreateDeviceRGB(), options: [:])
    }
    if fd >= 0 {
      var tf = CGAffineTransform(scaleX: Double(w) / Double(sw), y: Double(h) / Double(sh))
      if flipStream { tf = CGAffineTransform(scaleX: Double(w) / Double(sw), y: -Double(h) / Double(sh)).translatedBy(x: 0, y: -Double(sh)) }
      let scaled = image.transformed(by: tf)
      ctx.render(scaled, toBitmap: &pixels, rowBytes: w * 4, bounds: CGRect(x: 0, y: 0, width: w, height: h),
                 format: .BGRA8, colorSpace: CGColorSpaceCreateDeviceRGB())
      var header = [UInt8](repeating: 0, count: 16)
      withUnsafeBytes(of: t.littleEndian) { header.replaceSubrange(0..<8, with: $0) }
      withUnsafeBytes(of: UInt32(n).littleEndian) { header.replaceSubrange(8..<12, with: $0) }
      withUnsafeBytes(of: UInt16(w).littleEndian) { header.replaceSubrange(12..<14, with: $0) }
      withUnsafeBytes(of: UInt16(h).littleEndian) { header.replaceSubrange(14..<16, with: $0) }
      if !writeAll(header) || !writeAll(pixels) { readerGone = true; close(fd); fd = -1 }
    }
    n += 1
  }
  func writeAll(_ bytes: [UInt8]) -> Bool {
    var off = 0
    while off < bytes.count {
      let r = bytes.withUnsafeBytes { write(fd, $0.baseAddress! + off, bytes.count - off) }
      if r <= 0 { return false }
      off += r
    }
    return true
  }
}
let sink = Sink(out: out, every: every, w: streamW, h: streamH)
if let path = streamPath {   // opening a FIFO for writing blocks until the reader arrives
  DispatchQueue.global().async { let f = open(path, O_WRONLY); if f >= 0 { sink.fd = f; print("STREAM_OPEN"); fflush(stdout) } }
}
let output = AVCaptureVideoDataOutput()
output.alwaysDiscardsLateVideoFrames = true
output.setSampleBufferDelegate(sink, queue: DispatchQueue(label: "cap"))
session.addOutput(output)
session.startRunning()
print("CAPTURING"); fflush(stdout)
let end = Date().addingTimeInterval(seconds)
while Date() < end && !sink.readerGone { RunLoop.current.run(until: Date().addingTimeInterval(0.2)) }
session.stopRunning()
try (["arrival_ns\tpts_s\tw\th"] + sink.rows).joined(separator: "\n").write(toFile: "\(out)/frames.tsv", atomically: true, encoding: .utf8)
print("FRAMES", sink.rows.count, "reader_gone", sink.readerGone); fflush(stdout)
