// Capture a USB iPhone's screen via CoreMediaIO/AVFoundation (QuickTime route).
// usage: ioscap <udid> <seconds> <outdir>   -> outdir/frames.tsv (arrival_ns, pts_s, w, h) + every 6th frame as JPEG
import AVFoundation
import CoreMediaIO
import CoreImage
import Foundation

let args = CommandLine.arguments
let udid = args[1], seconds = Double(args[2])!, out = args[3], every = args.count > 4 ? Int(args[4])! : 6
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
var device: AVCaptureDevice? = nil
for _ in 0..<50 {   // devices appear asynchronously after enabling
  let found = AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .muxed, position: .unspecified).devices
              + AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .video, position: .unspecified).devices
  print("devices", found.map { "\($0.localizedName)|\($0.modelID)|match=\($0.uniqueID.lowercased().replacingOccurrences(of: "-", with: "") == udid.lowercased().replacingOccurrences(of: "-", with: ""))" })
  device = found.first { $0.uniqueID.lowercased().replacingOccurrences(of: "-", with: "") == udid.lowercased().replacingOccurrences(of: "-", with: "") }
  if device != nil { break }
  RunLoop.current.run(until: Date().addingTimeInterval(0.2))
}
guard let dev = device else { print("NO_DEVICE"); exit(2) }
print("formats", dev.formats.map { "\(CMVideoFormatDescriptionGetDimensions($0.formatDescription)) \($0.videoSupportedFrameRateRanges.map { $0.maxFrameRate })" })
let session = AVCaptureSession()
let input = try AVCaptureDeviceInput(device: dev)
session.addInput(input)
final class Sink: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
  var rows: [String] = []; var n = 0; let ctx = CIContext(); let out: String; let every: Int
  init(out: String, every: Int) { self.out = out; self.every = every }
  func captureOutput(_ o: AVCaptureOutput, didOutput sb: CMSampleBuffer, from c: AVCaptureConnection) {
    let t = DispatchTime.now().uptimeNanoseconds
    guard let px = CMSampleBufferGetImageBuffer(sb) else { return }
    let w = CVPixelBufferGetWidth(px), h = CVPixelBufferGetHeight(px)
    rows.append("\(t)\t\(CMSampleBufferGetPresentationTimeStamp(sb).seconds)\t\(w)\t\(h)")
    if n % every == 0 {
      let img = CIImage(cvPixelBuffer: px).transformed(by: CGAffineTransform(scaleX: 207.0 / Double(w), y: 448.0 / Double(h)))
      try? ctx.writeJPEGRepresentation(of: img, to: URL(fileURLWithPath: "\(out)/f\(String(format: "%05d", n))-\(t).jpg"),
                                       colorSpace: CGColorSpaceCreateDeviceRGB(), options: [:])
    }
    n += 1
  }
}
let sink = Sink(out: out, every: every)
let output = AVCaptureVideoDataOutput()
output.alwaysDiscardsLateVideoFrames = true
output.setSampleBufferDelegate(sink, queue: DispatchQueue(label: "cap"))
session.addOutput(output)
session.startRunning()
let start = Date()
RunLoop.current.run(until: start.addingTimeInterval(seconds))
session.stopRunning()
try (["arrival_ns\tpts_s\tw\th"] + sink.rows).joined(separator: "\n").write(toFile: "\(out)/frames.tsv", atomically: true, encoding: .utf8)
print("FRAMES", sink.rows.count, "in", seconds, "s"); fflush(stdout)
