// Reads the text in each image with macOS Vision (on-device; nothing leaves the Mac).
// privacy_core.py compiles this once into ~/.cache/private-replay/bin/ocr.
//
//   ocr a.png b.png ...   -> one JSON line per image:
//   {"path": .., "text": "a | b", "boxes": [[text, x, y, w, h], ...]}
// Boxes are normalised with the origin at the bottom-left (Vision's convention).
import Foundation
import Vision
import AppKit

for path in CommandLine.arguments.dropFirst() {
    var text = ""
    var boxes: [[Any]] = []
    if let img = NSImage(contentsOfFile: path),
       let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        req.usesLanguageCorrection = false
        try? VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
        text = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " | ")
        boxes = (req.results ?? []).compactMap { o in
            guard let t = o.topCandidates(1).first?.string else { return nil }
            let b = o.boundingBox
            return [t, Double(b.origin.x), Double(b.origin.y), Double(b.size.width), Double(b.size.height)]
        }
    }
    let row: [String: Any] = ["path": path, "text": text, "boxes": boxes]
    if let data = try? JSONSerialization.data(withJSONObject: row),
       let s = String(data: data, encoding: .utf8) {
        print(s)
    }
}
