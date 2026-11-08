import Foundation
import CoreGraphics
import CryptoKit
import ImageIO
import Darwin

struct WevisError: Error, CustomStringConvertible {
    let kind: String
    let message: String
    init(_ kind: String, _ message: String) { self.kind = kind; self.message = message }
    var description: String { "\(kind): \(message)" }
}

func wevisErrorText(_ bytes: [CChar]) -> String {
    String(decoding: bytes.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
}

func wevisSHA256(_ bytes: Data) -> String {
    SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
}

struct WevisFile: Decodable {
    let path: String
    let sha256: String

    func resolve(against root: URL) throws -> URL {
        guard !path.isEmpty, !path.contains("\0"), sha256.count == 64,
              sha256.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }) else {
            throw WevisError("reference", "Invalid path or SHA-256 in producer reference")
        }
        let url = path.hasPrefix("/") ? URL(fileURLWithPath: path) : root.appendingPathComponent(path)
        return url.resolvingSymlinksInPath().standardizedFileURL
    }

    func verifiedBytes(against root: URL) throws -> (URL, Data) {
        let url = try resolve(against: root)
        let bytes = try Data(contentsOf: url, options: .mappedIfSafe)
        guard wevisSHA256(bytes) == sha256 else {
            throw WevisError("identity", "SHA-256 mismatch: \(url.path)")
        }
        return (url, bytes)
    }
}

struct WevisGeneration: Decodable {
    let model: String
    let temperature: Double
    let do_sample: Bool
    let repetition_penalty: Float
    let min_pixels: Int32
    let max_pixels: Int32
    let max_new_tokens: Int32
    let exempt_coord_penalty: Bool
    let system_prompt: String
    let stop_token_ids: [Int]

    func validate() throws {
        guard model == "tencent/WeVisOne-VL-2B", temperature == 0, !do_sample,
              repetition_penalty.isFinite, repetition_penalty >= 1,
              min_pixels > 0, max_pixels >= min_pixels, max_new_tokens > 0,
              !system_prompt.isEmpty, Set(stop_token_ids) == [151643, 151645] else {
            throw WevisError("reference", "Unsupported WeVis generation contract")
        }
    }
}

struct WevisReference: Decodable {
    let schema: String
    let model_id: String
    let weights: WevisFile
    let tokenizer: WevisFile
    let generation: WevisFile
    let metallib: WevisFile
    let decoder: WevisFile?
    let preprocessing_id: String
    let upstream: String

    struct Loaded {
        let reference: WevisReference
        let url: URL
        let sha256: String
        let weightsURL: URL
        let decoderURL: URL?
        let metallibURL: URL
        let tokenizerData: Data
        let generation: WevisGeneration
    }

    static func load(_ url: URL) throws -> Loaded {
        let bytes = try Data(contentsOf: url)
        let spec = try JSONDecoder().decode(Self.self, from: bytes)
        guard spec.schema == "wevisone-resident-reference/v1", spec.model_id == "tencent/WeVisOne-VL-2B",
              spec.preprocessing_id == "wevis-rgb8-bicubic-blockmajor-v1", !spec.upstream.isEmpty else {
            throw WevisError("reference", "Unsupported resident reference")
        }
        let root = url.deletingLastPathComponent()
        let weightsURL = try spec.weights.resolve(against: root)
        // The native runtime hashes the actual mapped model and decoder. Small inputs are
        // verified here and frozen for this model's resident lifetime.
        let decoderURL = try spec.decoder?.resolve(against: root)
        let (metalURL, _) = try spec.metallib.verifiedBytes(against: root)
        let (_, tok) = try spec.tokenizer.verifiedBytes(against: root)
        let (_, genBytes) = try spec.generation.verifiedBytes(against: root)
        let gen = try JSONDecoder().decode(WevisGeneration.self, from: genBytes)
        try gen.validate()
        return Loaded(reference: spec, url: url, sha256: wevisSHA256(bytes), weightsURL: weightsURL,
                      decoderURL: decoderURL, metallibURL: metalURL, tokenizerData: tok, generation: gen)
    }
}

func wevisInteger(_ value: Any, name: String) throws -> Int32 {
    guard let n = value as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(),
          n.doubleValue.isFinite, n.doubleValue.rounded() == n.doubleValue,
          n.doubleValue >= 1, n.doubleValue <= Double(Int32.max) else {
        throw WevisError("invalid_request", "\(name) must be a positive int32")
    }
    return n.int32Value
}

func wevisBool(_ value: Any, name: String) throws -> Bool {
    guard let n = value as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() else {
        throw WevisError("invalid_request", "\(name) must be a boolean")
    }
    return n.boolValue
}

func wevisBox(_ value: Any, width: Int, height: Int) throws -> [Double] {
    guard let list = value as? [Any], list.count == 4 else {
        throw WevisError("invalid_request", "Box must be source-pixel [x1,y1,x2,y2]")
    }
    let box = try list.map { value -> Double in
        guard let n = value as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue.isFinite else {
            throw WevisError("invalid_request", "Box coordinates must be finite numbers")
        }
        return n.doubleValue
    }
    guard box[0] >= 0, box[1] >= 0, box[2] <= Double(width), box[3] <= Double(height),
          box[0] < box[2], box[1] < box[3] else {
        throw WevisError("invalid_request", "Box lies outside the image or is degenerate")
    }
    return box
}

func wevisImage(_ raw: Any?) throws -> (Data, Int, Int) {
    guard let text = raw as? String else { throw WevisError("invalid_request", "image must be base64 or a data URL") }
    let base64: String
    if text.hasPrefix("data:") {
        guard let comma = text.firstIndex(of: ","), text[..<comma].hasSuffix(";base64") else {
            throw WevisError("invalid_request", "image data URL must contain base64 bytes")
        }
        base64 = String(text[text.index(after: comma)...])
    } else { base64 = text }
    // Decoding from the UTF-8 bytes is about 50x faster than Data(base64Encoded: String) on a
    // multi-megabyte image (measured 1.2 ms against 53 ms for 2.6 MB).
    guard let data = Data(base64Encoded: Data(base64.utf8)), !data.isEmpty,
          let src = CGImageSourceCreateWithData(data as CFData, nil),
          let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
          let w = props[kCGImagePropertyPixelWidth] as? Int,
          let h = props[kCGImagePropertyPixelHeight] as? Int, w > 0, h > 0 else {
        throw WevisError("invalid_request", "image bytes do not decode")
    }
    if let o = props[kCGImagePropertyOrientation] as? NSNumber, o.intValue != 1 {
        throw WevisError("invalid_request", "Image pixels must be upright; EXIF rotations are not applied")
    }
    return (data, w, h)
}

func wevisGrayPNG(_ data: Data, width: Int, height: Int) throws -> Data {
    guard width > 0, height > 0, width <= Int.max / height, data.count == width * height,
          let provider = CGDataProvider(data: data as CFData),
          let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8,
                              bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
                              bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                              provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
        throw WevisError("decoder", "Alpha dimensions or bytes invalid")
    }
    let bytes = NSMutableData()
    guard let dest = CGImageDestinationCreateWithData(bytes, "public.png" as CFString, 1, nil) else {
        throw WevisError("decoder", "Could not create alpha PNG")
    }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else { throw WevisError("decoder", "Could not encode alpha PNG") }
    return bytes as Data
}
