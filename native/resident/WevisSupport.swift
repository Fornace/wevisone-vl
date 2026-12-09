import Foundation
import CoreGraphics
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

    static let supportedModels: Set<String> = ["fornace/native-vision-mask", "native-vision-mask", "tencent/WeVisOne-VL-2B"]

    func validate() throws {
        guard Self.supportedModels.contains(model), temperature == 0, !do_sample,
              repetition_penalty.isFinite, repetition_penalty >= 1,
              min_pixels > 0, max_pixels >= min_pixels, max_new_tokens > 0,
              !system_prompt.isEmpty, Set(stop_token_ids) == [151643, 151645] else {
            throw WevisError("reference", "Unsupported vision-mask generation contract")
        }
    }
}

// Release identity is the MANIFEST.json written once at publish (BLAKE3 per file, recorded by
// the publisher; fornace-models and Settings verify it once after a download). At runtime nothing is
// hashed: every listed file but the executable must exist as a regular file at its recorded byte
// size, and the roles below must name listed files.
struct WevisRelease {
    struct File: Decodable {
        let path: String
        let bytes: UInt64
        let blake3: String
        let executable: Bool?
    }
    struct Roles: Decodable {
        let executable: String
        let weights: String
        let tokenizer: String
        let generation: String
        let metallib: String
        let decoder: String
    }
    struct Manifest: Decodable {
        let schema: String
        let model: String
        let store: String
        let model_id: String
        let preprocessing_id: String
        let roles: Roles
        let upstream: String?
        let files: [File]
    }

    static let schema = "wevisone-resident-release/v2"
    static let supportedModels: Set<String> = ["native-vision-mask", "wevisone-vl-2b-resident"]
    let root: URL
    let manifestURL: URL
    let manifest: Manifest
    let weightsURL: URL
    let decoderURL: URL
    let metallibURL: URL
    let tokenizerData: Data
    let generation: WevisGeneration
    private let byPath: [String: File]

    func blake3(_ path: String) -> String { byPath[path]?.blake3 ?? "" }

    static func load(_ requested: URL) throws -> WevisRelease {
        let root = requested.resolvingSymlinksInPath().standardizedFileURL
        let manifestURL = root.appendingPathComponent("MANIFEST.json")
        let manifest: Manifest
        do { manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL)) }
        catch { throw WevisError("release", "Cannot read \(manifestURL.path): \(error)") }
        guard manifest.schema == schema, Self.supportedModels.contains(manifest.model),
              WevisGeneration.supportedModels.contains(manifest.model_id),
              manifest.preprocessing_id == "wevis-rgb8-bicubic-blockmajor-v1",
              manifest.store == root.lastPathComponent else {
            throw WevisError("release", "Unsupported release manifest \(manifestURL.path)")
        }
        var byPath: [String: File] = [:]
        for file in manifest.files {
            guard !file.path.isEmpty, !file.path.hasPrefix("/"), !file.path.contains("\0"),
                  !file.path.split(separator: "/").contains(".."), file.blake3.hasPrefix("blake3:"),
                  byPath.updateValue(file, forKey: file.path) == nil else {
                throw WevisError("release", "Invalid manifest entry \(file.path)")
            }
            // This process is the executable. A sandboxed app starts it from its own bundle,
            // and its installer may not download one, so the store need not hold a copy.
            if file.path == manifest.roles.executable { continue }
            var s = stat()
            let path = root.appendingPathComponent(file.path).path
            guard stat(path, &s) == 0, (s.st_mode & S_IFMT) == S_IFREG, UInt64(s.st_size) == file.bytes else {
                throw WevisError("release", "\(file.path) is missing or not \(file.bytes) bytes")
            }
        }
        let roles = manifest.roles
        for role in [roles.executable, roles.weights, roles.tokenizer, roles.generation, roles.metallib, roles.decoder] {
            guard byPath[role] != nil else { throw WevisError("release", "Role file \(role) is not listed") }
        }
        let url = { (path: String) in root.appendingPathComponent(path) }
        let tokenizer = try Data(contentsOf: url(roles.tokenizer))
        let generation = try JSONDecoder().decode(WevisGeneration.self, from: Data(contentsOf: url(roles.generation)))
        try generation.validate()
        return WevisRelease(root: root, manifestURL: manifestURL, manifest: manifest,
                            weightsURL: url(roles.weights), decoderURL: url(roles.decoder),
                            metallibURL: url(roles.metallib), tokenizerData: tokenizer,
                            generation: generation, byPath: byPath)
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

func wevisRGBAPNG(_ pixels: [UInt8], width: Int, height: Int) throws -> Data {
    guard pixels.count == width * height * 4,
          let provider = CGDataProvider(data: Data(pixels) as CFData),
          let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                              bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                              bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                              provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
        throw WevisError("runtime", "Cannot build the warm-up image")
    }
    let bytes = NSMutableData()
    guard let dest = CGImageDestinationCreateWithData(bytes, "public.png" as CFString, 1, nil) else {
        throw WevisError("runtime", "Cannot encode the warm-up image")
    }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else { throw WevisError("runtime", "Cannot encode the warm-up image") }
    return bytes as Data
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
