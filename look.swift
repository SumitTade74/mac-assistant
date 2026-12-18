// look: one photo from the Mac's built-in camera, described by Apple Vision, all in memory.
//
//   swiftc -O look.swift -o ~/.cache/mac-assistant/look && ~/.cache/mac-assistant/look
//
// Prints one JSON line: {"people": 1, "faces": 1, "things": ["computer", ...], "text": ["..."]}
// The photo is never written to disk and is gone when the program ends. Only the built-in
// camera is used, never an external webcam. The camera light is on for about a second.
import AVFoundation
import CoreImage
import Foundation
import Vision

final class Grabber: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    let done = DispatchSemaphore(value: 0)
    var frames = 0
    var image: CIImage?

    func captureOutput(_ output: AVCaptureOutput, didOutput buffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        frames += 1
        guard frames == 12, let px = CMSampleBufferGetImageBuffer(buffer) else { return }  // skip frames while exposure settles
        image = CIImage(cvPixelBuffer: px)
        done.signal()
    }
}

func fail(_ msg: String) -> Never {
    print("{\"error\": \"\(msg)\"}")
    exit(1)
}

let builtIn = AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInWideAngleCamera], mediaType: .video, position: .unspecified)
    .devices.first
guard let camera = builtIn else { fail("no built-in camera") }

let sem = DispatchSemaphore(value: 0)
var allowed = false
AVCaptureDevice.requestAccess(for: .video) { ok in allowed = ok; sem.signal() }
sem.wait()
if !allowed { fail("camera permission denied: allow it in System Settings > Privacy & Security > Camera") }

let g = Grabber()
guard let input = try? AVCaptureDeviceInput(device: camera) else { fail("camera busy") }
g.session.sessionPreset = .high
g.session.addInput(input)
let out = AVCaptureVideoDataOutput()
out.setSampleBufferDelegate(g, queue: DispatchQueue(label: "frames"))
g.session.addOutput(out)
g.session.startRunning()
let got = g.done.wait(timeout: .now() + 8)
g.session.stopRunning()
guard got == .success, let photo = g.image else { fail("no picture from the camera") }

let handler = VNImageRequestHandler(ciImage: photo)
let classify = VNClassifyImageRequest()
let faces = VNDetectFaceRectanglesRequest()
let humans = VNDetectHumanRectanglesRequest()
let text = VNRecognizeTextRequest()
text.recognitionLevel = .accurate
try? handler.perform([classify, faces, humans, text])

let things = (classify.results ?? [])
    .filter { $0.confidence > 0.3 }
    .prefix(8)
    .map { $0.identifier.replacingOccurrences(of: "_", with: " ") }
let words = (text.results ?? [])
    .compactMap { $0.topCandidates(1).first }
    .filter { $0.confidence > 0.5 && $0.string.count > 2 }
    .prefix(6)
    .map { $0.string }
let result: [String: Any] = [
    "people": humans.results?.count ?? 0,
    "faces": faces.results?.count ?? 0,
    "things": Array(things),
    "text": Array(words),
]
let json = try! JSONSerialization.data(withJSONObject: result)
print(String(data: json, encoding: .utf8)!)
