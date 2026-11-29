import Foundation
import Vision
import AppKit

// The stock game's menu is a rendered surface. Read visible UI labels and
// their positions without relying on an accessibility tree or guessing rows.
let path = CommandLine.arguments[1]
let url = URL(fileURLWithPath: path)
let request = VNRecognizeTextRequest()
request.recognitionLevel = CommandLine.arguments.contains("--fast") ? .fast : .accurate
request.usesLanguageCorrection = false
try VNImageRequestHandler(url: url, options: [:]).perform([request])
let rows: [[String: Any]] = (request.results ?? []).compactMap { observation in
    guard let candidate = observation.topCandidates(1).first else { return nil }
    let r = observation.boundingBox
    return ["text": candidate.string, "confidence": candidate.confidence,
            "rect": [r.minX, 1-r.maxY, r.maxX, 1-r.minY]]
}
let raw = try JSONSerialization.data(withJSONObject: rows)
FileHandle.standardOutput.write(raw)
