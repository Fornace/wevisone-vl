import CWevis
import Foundation
import Darwin

// The producer process serializes access to this model owner. A consumer never links or
// loads another copy. One explicit immutable release binds its weights and settings.
final class WevisResident: @unchecked Sendable {
    let releaseURL: URL
    private let captureRoot: URL?
    private var session: OpaquePointer?
    private var snapshot: WevisRelease?
    private var tokenizer: TextBPETokenizer?
    private var prefixTokens: [Int32] = []

    init(releaseURL: URL) {
        self.releaseURL = releaseURL
        self.captureRoot = ProcessInfo.processInfo.environment["WEVISONE_CAPTURE_ROOT"].map { URL(fileURLWithPath:$0, isDirectory:true) }
    }
    deinit { unload() }

    func unload() {
        if let session { wevis_session_close(session) }
        session = nil; snapshot = nil; tokenizer = nil; prefixTokens = []
    }

    var isLoaded: Bool { session != nil }

    // Loads the release and pays every first-touch cost here rather than in the first request:
    // one synthetic generation wires the 4.88 GB weight mapping into the GPU, builds the lazy
    // pipelines and grows the pooled and session KV buffers; its cache entry is then dropped.
    @discardableResult
    func load(cancellation: OpaquePointer) throws -> (OpaquePointer, TextBPETokenizer, WevisRelease) {
        if let session, let tokenizer, let snapshot { return (session, tokenizer, snapshot) }
        guard !wevis_cancel_is_requested(cancellation) else { throw WevisError("cancelled", "Client disconnected before model load") }
        let snap = try WevisRelease.load(releaseURL)
        let decoderURL = snap.decoderURL
        let tokJSON = try JSONSerialization.jsonObject(with: snap.tokenizerData) as? [String: Any]
        guard let pretok = tokJSON?["pre_tokenizer"] as? [String: Any],
              let steps = pretok["pretokenizers"] as? [[String: Any]],
              let split = steps.first, let pattern = split["pattern"] as? [String: Any],
              let regex = pattern["Regex"] as? String else {
            throw WevisError("reference", "Tokenizer has no declared pretokenizer grammar")
        }
        let tok = try TextBPETokenizer(data: snap.tokenizerData, pretokenizerGrammar: regex, normalization: .none)
        for (piece, id) in [("<|vision_start|>", 151652), ("<|image_pad|>", 151655),
                            ("<|vision_end|>", 151653), ("<0>", 151669), ("<1000>", 152669),
                            ("<ref>", 152670), ("<box>", 152672), ("<OBJ>", 152678)] {
            guard try tok.tokenID(forAddedToken: piece) == id else {
                throw WevisError("identity", "Tokenizer identity mismatch for \(piece)")
            }
        }
        let absenceTokens: [(Int, String)] = [(845, " null"), (1770, " NULL"), (2240, " None"),
            (2921, "null"), (3280, "Null"), (4064, "None"), (4576, "NULL"), (6697, "none"),
            (6857, " none"), (18084, " Null"), (31190, "\tNULL"), (40910, "\tNull"),
            (42869, " NONE"), (45425, "NONE"), (60274, "\tnull"), (84754, "\tNone")]
        for (id, spelling) in absenceTokens {
            guard try tok.decode([id], skipSpecialTokens: false) == spelling else {
                throw WevisError("identity", "Absence-token identity differs at \(id)")
            }
        }
        let prefix = "<|im_start|>system\n\(snap.generation.system_prompt)<|im_end|>\n<|im_start|>user\n<|vision_start|>"
        let ids = try tok.encode(prefix).map(Int32.init)
        guard !wevis_cancel_is_requested(cancellation) else { throw WevisError("cancelled", "Client disconnected while reading model inputs") }
        var opened: OpaquePointer?
        var error = [CChar](repeating: 0, count: 2048)
        fputs("WEVIS_LOAD_MODEL_BEGIN\n", stderr)
        let loadStart = ContinuousClock.now
        let ok = wevis_session_open(snap.weightsURL.path, snap.metallibURL.path,
                                    decoderURL.path, cancellation, &opened, &error, error.count)
        guard ok, let opened else {
            let cancelled = wevis_cancel_is_requested(cancellation)
            if cancelled { fputs("WEVIS_LOAD_CANCELLED\n", stderr) }
            throw WevisError(cancelled ? "cancelled" : "runtime", wevisErrorText(error))
        }
        let openMS = elapsed(loadStart)
        var decoderWarmMS = 0.0
        do { decoderWarmMS = try warm(opened, tok: tok, prefix: ids, generation: snap.generation, cancellation: cancellation) }
        catch { wevis_session_close(opened); throw error }
        guard !wevis_cancel_is_requested(cancellation) else {
            wevis_session_close(opened)
            throw WevisError("cancelled", "Client disconnected after model load")
        }
        loadedMS = elapsed(loadStart)
        fputs(String(format: "WEVIS_LOADED open_ms=%.1f warm_ms=%.1f decoder_warm_ms=%.1f\n", openMS, loadedMS - openMS, decoderWarmMS), stderr)
        session = opened; snapshot = snap; tokenizer = tok; prefixTokens = ids
        return (opened, tok, snap)
    }
    private var loadedMS = 0.0

    private func warm(_ sess: OpaquePointer, tok: TextBPETokenizer, prefix: [Int32], generation gen: WevisGeneration,
                      cancellation: OpaquePointer) throws -> Double {
        // A textured image at the full pixel budget, so pools and KV reach the size real requests use.
        let side = 1024
        var pixels = [UInt8](repeating: 0, count: side * side * 4)
        for y in 0..<side { for x in 0..<side {
            let o = (y * side + x) * 4
            pixels[o] = UInt8((x * 255) / side); pixels[o + 1] = UInt8((y * 255) / side)
            pixels[o + 2] = UInt8(((x ^ y) & 0xFF)); pixels[o + 3] = 255
        } }
        let png = try wevisRGBAPNG(pixels, width: side, height: side)
        let suffix = try tok.encode("<|vision_end|>\(try wevisPrompt(task: "referring", select: "the object", boxes: [], width: side, height: side))<|im_end|>\n<|im_start|>assistant\n").map(Int32.init)
        let draft = try tok.encode("<ref>the object</ref><box>").map(Int32.init)
        guard wevis_session_set_cancel(sess, cancellation) else { throw WevisError("runtime", "Cannot bind cancellation to native session") }
        defer { _ = wevis_session_set_cancel(sess, nil) }
        var native = wevis_generate_result()
        var error = [CChar](repeating: 0, count: 2048)
        let ok = png.withUnsafeBytes { bytes in
            prefix.withUnsafeBufferPointer { prefix in
                suffix.withUnsafeBufferPointer { suffix in
                    draft.withUnsafeBufferPointer { draft in
                        wevis_session_generate(sess, bytes.bindMemory(to: UInt8.self).baseAddress, png.count,
                            prefix.baseAddress, prefix.count, suffix.baseAddress, suffix.count,
                            gen.min_pixels, gen.max_pixels, 24, gen.repetition_penalty, gen.exempt_coord_penalty, false,
                            draft.baseAddress, draft.count, &native, &error, error.count)
                    }
                }
            }
        }
        guard ok else {
            wevis_free_generate_result(&native)
            throw WevisError(wevis_cancel_is_requested(cancellation) ? "cancelled" : "runtime", "Load warm-up failed: \(wevisErrorText(error))")
        }
        // Warm the mask decoder on the same cached image: the first matte in the app
        // must not pay the decoder's pool growth and first-dispatch work. The teacher
        // row is synthetic zeros; the decoder only needs to run its real kernels.
        let warmImage = native.prefix.image_id
        wevis_free_generate_result(&native)
        var alphas: UnsafeMutablePointer<UInt8>? = nil
        var decoderMS = 0.0
        let teacherRow = [Float](repeating: 0, count: 2048)
        let warmBox: [Float] = [0.1, 0.1, 0.9, 0.9]
        let masksWarmed = teacherRow.withUnsafeBufferPointer { teacher in
            warmBox.withUnsafeBufferPointer { box in
                wevis_session_decode_masks(sess, warmImage, gen.min_pixels, gen.max_pixels,
                                           Int32(side), Int32(side), teacher.baseAddress, box.baseAddress, Int32(1),
                                           &alphas, nil, nil, &decoderMS, &error, error.count)
            }
        }
        if let alphas = alphas { wevis_free_bytes(alphas) }
        wevis_session_clear_cache(sess)
        guard masksWarmed else {
            throw WevisError(wevis_cancel_is_requested(cancellation) ? "cancelled" : "runtime",
                             "Load warm-up matte failed: \(wevisErrorText(error))")
        }
        return decoderMS
    }

    // Identity is the release manifest recorded at publish. The producer admitted each listed
    // file by its byte size and hashed nothing.
    private func identity(_ sess: OpaquePointer, _ snap: WevisRelease) -> [String: Any] {
        let roles = snap.manifest.roles
        var out: [String: Any] = ["model_id": snap.manifest.model_id, "release": snap.manifest.store,
         "manifest": snap.manifestURL.path, "admission": "manifest_byte_sizes",
         "weights_blake3": snap.blake3(roles.weights), "decoder_blake3": snap.blake3(roles.decoder),
         "metallib_blake3": snap.blake3(roles.metallib), "tokenizer_blake3": snap.blake3(roles.tokenizer),
         "generation_blake3": snap.blake3(roles.generation),
         "preprocessing_id": snap.manifest.preprocessing_id,
         "device": String(cString: wevis_session_device(sess)), "shader_language": "Metal4.1",
         "queue": "MTLCommandQueue-tracked-resources", "decoder_execution": "Metal-FP32-GPU"]
        if let upstream = snap.manifest.upstream, !upstream.isEmpty { out["upstream"] = upstream }
        return out
    }

    private func vision(_ p: wevis_prefix_stats) -> [String: Any] {
        ["processed_px": [Int(p.target_width), Int(p.target_height)],
         "source_px": [Int(p.src_width), Int(p.src_height)],
         "image_tokens": Int(p.merged_tokens), "token_grid": [Int(p.grid_w) / 2, Int(p.grid_h) / 2],
         "max_pixels": Int(p.max_pixels), "min_pixels": Int(p.min_pixels),
         "vision_cache_hit": p.vision_cache_hit, "prefix_kv_cache_hit": p.prefix_kv_cache_hit]
    }

    struct Prepared {
        let data: Data
        let width: Int
        let height: Int
        let task: String
        let select: String
        let referenceBoxes: [[Double]]
        let prompt: String
    }

    // Parse and validate the actual request on the service's serial queue before
    // waiting for Metal. Keep these exact source bytes for the subsequent execution.
    func prepare(_ request: [String: Any], cancellation: OpaquePointer) throws -> Prepared {
        guard !wevis_cancel_is_requested(cancellation) else { throw WevisError("cancelled", "Client disconnected") }
        let allowed: Set<String> = ["image", "task", "select", "reference_boxes", "max_new_tokens", "max_pixels",
                                    "exempt_coord_penalty", "primitive", "box", "candidate_boxes", "capture_id", "capture_features"]
        guard Set(request.keys).isSubset(of: allowed) else {
            throw WevisError("invalid_request", "Unknown fields: \(Set(request.keys).subtracting(allowed).sorted())")
        }
        let (data, width, height) = try wevisImage(request["image"])
        guard width <= Int(Int32.max), height <= Int(Int32.max), width <= Int.max / height else {
            throw WevisError("invalid_request", "Image dimensions do not fit the native ABI")
        }
        let task: String
        if let raw = request["task"] {
            guard let text = raw as? String else { throw WevisError("invalid_request", "task must be a string") }
            task = text
        } else { task = "referring" }
        let select: String
        if let raw = request["select"] {
            guard let text = raw as? String, !text.contains("\0") else { throw WevisError("invalid_request", "select must be text without NUL") }
            select = text
        } else if ["ocr", "visual_prompt", "count_box", "count_point"].contains(task) { select = "" }
        else { throw WevisError("invalid_request", "select is required") }
        if ["ocr", "visual_prompt"].contains(task), request["select"] != nil {
            throw WevisError("invalid_request", "\(task) takes no select; use its declared prompt inputs")
        }
        if !["ocr", "visual_prompt", "count_box", "count_point"].contains(task), select.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw WevisError("invalid_request", "select must not be empty")
        }
        var referenceBoxes: [[Double]] = []
        if let raw = request["reference_boxes"] {
            guard task == "visual_prompt", let list = raw as? [Any], !list.isEmpty else {
                throw WevisError("invalid_request", "reference_boxes needs a nonempty visual_prompt box array")
            }
            referenceBoxes = try list.map { try wevisBox($0, width: width, height: height) }
        }
        let primitive: String?
        if let raw = request["primitive"] {
            guard let name = raw as? String, ["presence", "box_score", "box_likelihood", "matte", "training_capture"].contains(name) else {
                throw WevisError("invalid_request", "Unknown primitive")
            }
            guard !select.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw WevisError("invalid_request", "A visual primitive needs a nonempty select")
            }
            primitive = name
            switch name {
            case "presence":
                guard request["box"] == nil, request["candidate_boxes"] == nil else {
                    throw WevisError("invalid_request", "presence takes no boxes")
                }
            case "matte", "training_capture":
                if name == "training_capture" {
                    guard captureRoot != nil, let id = request["capture_id"] as? String, !id.isEmpty,
                          id.utf8.count <= 128, id.utf8.allSatisfy({ (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) || [45,95].contains($0) }) else {
                        throw WevisError("invalid_request", "training_capture needs a producer-configured capture root and ASCII capture_id")
                    }
                    if let raw = request["capture_features"] { _ = try wevisBool(raw, name:"capture_features") }
                }
                guard let box = request["box"], request["candidate_boxes"] == nil else {
                    throw WevisError("invalid_request", "matte needs a box and takes no candidate_boxes")
                }
                _ = try wevisBox(box, width: width, height: height)
            case "box_likelihood":
                guard request["box"] == nil, let values = request["candidate_boxes"] as? [Any], !values.isEmpty,
                      values.count <= Int(Int32.max) else {
                    throw WevisError("invalid_request", "box_likelihood needs candidate_boxes without a reference box")
                }
                for candidate in values { _ = try wevisBox(candidate, width: width, height: height) }
            default:
                guard let box = request["box"], let values = request["candidate_boxes"] as? [Any], !values.isEmpty,
                      values.count <= Int(Int32.max) else {
                    throw WevisError("invalid_request", "box_score needs a reference box and candidate_boxes")
                }
                _ = try wevisBox(box, width: width, height: height)
                for candidate in values { _ = try wevisBox(candidate, width: width, height: height) }
            }
        } else {
            primitive = nil
            guard request["box"] == nil, request["candidate_boxes"] == nil else {
                throw WevisError("invalid_request", "box and candidate_boxes belong to primitive requests")
            }
        }
        if primitive != "training_capture", request["capture_id"] != nil || request["capture_features"] != nil {
            throw WevisError("invalid_request", "Capture options need training_capture primitive")
        }
        if let raw = request["max_pixels"] { _ = try wevisInteger(raw, name: "max_pixels") }
        if let raw = request["max_new_tokens"] { _ = try wevisInteger(raw, name: "max_new_tokens") }
        if let raw = request["exempt_coord_penalty"] { _ = try wevisBool(raw, name: "exempt_coord_penalty") }
        let promptTask = primitive.map { ["presence", "box_likelihood"].contains($0) ? "referring" : "matting" } ?? task
        let prompt = try wevisPrompt(task: promptTask, select: select, boxes: referenceBoxes, width: width, height: height)
        return Prepared(data: data, width: width, height: height,
                        task: task, select: select, referenceBoxes: referenceBoxes, prompt: prompt)
    }

    // This method runs on the same serial queue, under the GPU lock. A cancelled
    // operation is joined before this method returns and the next request starts.
    func execute(_ request: [String: Any], prepared: Prepared, cancellation: OpaquePointer) throws -> [String: Any] {
        let start = ContinuousClock.now
        let data = prepared.data, width = prepared.width, height = prepared.height
        let task = prepared.task, select = prepared.select, referenceBoxes = prepared.referenceBoxes, prompt = prepared.prompt
        let (sess, tok, snap) = try load(cancellation: cancellation)
        guard wevis_session_set_cancel(sess, cancellation) else {
            throw WevisError("runtime", "Cannot bind cancellation to native session")
        }
        defer {
            if !wevis_session_set_cancel(sess, nil) { fputs("Cannot clear native cancellation binding\n", stderr) }
        }
        guard !wevis_cancel_is_requested(cancellation) else { throw WevisError("cancelled", "Client disconnected during load") }
        let gen = snap.generation
        let maxPixels = try request["max_pixels"].map { try wevisInteger($0, name: "max_pixels") } ?? gen.max_pixels
        let maxTokens = try request["max_new_tokens"].map { try wevisInteger($0, name: "max_new_tokens") } ?? gen.max_new_tokens
        guard maxPixels >= gen.min_pixels else { throw WevisError("invalid_request", "max_pixels is smaller than min_pixels") }
        let exempt = try request["exempt_coord_penalty"].map { try wevisBool($0, name: "exempt_coord_penalty") } ?? gen.exempt_coord_penalty
        let suffix = try tok.encode("<|vision_end|>\(prompt)<|im_end|>\n<|im_start|>assistant\n").map(Int32.init)
        // The real cached-attention kernel stores at most 8192 keys. The native runtime
        // also checks the full image + prompt extent before allocating its session cache.
        if request["primitive"] == nil, Int(maxTokens) + suffix.count + prefixTokens.count > 8192 {
            throw WevisError("invalid_request", "Token budget plus text prefix exceeds native 8192-key attention capacity")
        }
        if let raw = request["primitive"] {
            guard let primitive = raw as? String else { throw WevisError("invalid_request", "primitive must be a string") }
            return try primitiveResult(primitive, request: request, data: data, width: width, height: height,
                                       select: select, suffix: suffix, maxPixels: maxPixels,
                                       sess: sess, tok: tok, snap: snap, start: start, cancellation: cancellation)
        }
        let needsMasks = task == "segmentation" || task == "matting"
        // The released answer head echoes the selector; the runtime verifies it as a draft.
        let draft = select.isEmpty ? [] : try tok.encode("<ref>\(select)</ref><box>").map(Int32.init)
        var native = wevis_generate_result()
        var error = [CChar](repeating: 0, count: 2048)
        let ok = data.withUnsafeBytes { bytes in
            prefixTokens.withUnsafeBufferPointer { prefix in
                suffix.withUnsafeBufferPointer { suffix in
                    draft.withUnsafeBufferPointer { draft in
                        wevis_session_generate(sess, bytes.bindMemory(to: UInt8.self).baseAddress, data.count,
                            prefix.baseAddress, prefix.count, suffix.baseAddress, suffix.count,
                            gen.min_pixels, maxPixels, maxTokens, gen.repetition_penalty, exempt, needsMasks,
                            draft.baseAddress, draft.count, &native, &error, error.count)
                    }
                }
            }
        }
        guard ok else { throw WevisError(wevis_cancel_is_requested(cancellation) ? "cancelled" : "runtime", wevisErrorText(error)) }
        defer { wevis_free_generate_result(&native) }
        guard native.prefix.src_width == width, native.prefix.src_height == height else {
            throw WevisError("geometry", "Native decoded dimensions differ from source metadata")
        }
        let rawIDs = native.n_tokens > 0 ? Array(UnsafeBufferPointer(start: native.token_ids, count: Int(native.n_tokens))).map(Int.init) : []
        let stops = Set(gen.stop_token_ids)
        let ids = rawIDs.last.map(stops.contains) == true ? Array(rawIDs.dropLast()) : rawIDs
        let response = try tok.decode(ids, skipSpecialTokens: false)
        guard native.stopped_on_eos, !native.budget_exhausted else {
            throw WevisError("decode_incomplete", "Native output exhausted its budget: \(response)")
        }
        let parsed = try WevisParsed(tokens: ids, tokenizer: tok)
        let boxes = parsed.shapes.filter { $0.kind == "box" }
        let points = parsed.shapes.filter { $0.kind == "point" }
        // Count answers can explicitly encode zero without emitting a shape.
        // This parses only the released producer's literal output format and is
        // kept separate from inferred counts of successfully parsed shapes.
        let countTask = task == "count_box" || task == "count_point"
        let reportedCount = countTask ? try wevisReportedCount(response) : nil
        let explicitZero = reportedCount == 0 && parsed.shapes.isEmpty
        if reportedCount == 0 && !parsed.shapes.isEmpty {
            throw WevisError("malformed_output", "Count response declares zero with nonempty shapes: \(response)")
        }
        let found = !parsed.shapes.isEmpty || (task == "freeform" && parsed.absentRefs.isEmpty && !response.isEmpty)
        guard found || !parsed.absentRefs.isEmpty || explicitZero else {
            throw WevisError("no_shape", "No explicit absence or supported result: \(response)")
        }
        if found, task == "point" || task == "count_point", points.isEmpty {
            throw WevisError("malformed_output", "Point task produced no points: \(response)")
        }
        if found, !["point", "count_point", "freeform"].contains(task), boxes.isEmpty {
            throw WevisError("malformed_output", "Box task produced no boxes: \(response)")
        }
        var result: [String: Any] = ["found": found, "response": response,
            "response_coordinate_space": "source_image_bins_1000",
            "box": boxes.first.map { primary($0, width: width, height: height) } ?? NSNull(),
            "boxes": boxes.map { $0.json(width: width, height: height) },
            "points": points.map { $0.json(width: width, height: height) },
            "parse": ["method": "token_ids", "n_boxes": boxes.count, "n_points": points.count,
                      "stopped_on_eos": native.stopped_on_eos, "budget_exhausted": native.budget_exhausted]]
        if let reportedCount { result["reported_count"] = reportedCount }
        if !found {
            if explicitZero {
                result["absent"] = ["explicit": true, "refs": [select], "basis": "reported_count_zero"]
            } else {
                result["absent"] = ["explicit": true, "refs": parsed.absentRefs]
            }
        }
        var decoderMS = 0.0
        if needsMasks, found {
            guard parsed.objectCount == boxes.count, parsed.objectCount == native.n_obj, let states = native.obj_states,
                  boxes.allSatisfy({ $0.objectIndex != nil }) else {
                throw WevisError("obj_alignment", "Every mask box must have its own generated and consumed <OBJ> state")
            }
            let ordered = boxes.sorted { $0.objectIndex! < $1.objectIndex! }
            let coords = ordered.flatMap { $0.bins.map { Float($0) / 1000 } }
            var alpha: UnsafeMutablePointer<UInt8>?
            var fg = [Float](repeating: 0, count: ordered.count), soft = fg
            let decoded = coords.withUnsafeBufferPointer { coords in
                wevis_session_decode_masks(sess, native.prefix.image_id, gen.min_pixels, maxPixels, Int32(width), Int32(height),
                    states, coords.baseAddress, Int32(ordered.count), &alpha, &fg, &soft, &decoderMS, &error, error.count)
            }
            guard decoded, let alpha else {
                throw WevisError(wevis_cancel_is_requested(cancellation) ? "cancelled" : "decoder", wevisErrorText(error))
            }
            defer { wevis_free_bytes(alpha) }
            result["mattes"] = try ordered.enumerated().map { index, box -> [String: Any] in
                let png = try wevisGrayPNG(Data(bytes: alpha.advanced(by: index * width * height), count: width * height), width: width, height: height)
                return ["ref": box.label, "obj_index": index, "alpha_base64": png.base64EncodedString(),
                        "source_width": width, "source_height": height, "alpha_width": width, "alpha_height": height,
                        "matte_producer": "native-vision-mask-decoder-fp32", "decoder_execution": "Metal-FP32-GPU",
                        "mask_foreground_percent": fg[index], "soft_edge_percent": soft[index],
                        "wevis_mask_decoder_sidecar_executed": true]
            }
        }
        var echoed: [String: Any] = ["task": task, "select": select,
            "image": ["width": width, "height": height, "bytes": data.count],
            "prompt": "<|im_start|>system\n\(gen.system_prompt)<|im_end|>\n<|im_start|>user\n<__media__>\(prompt)<|im_end|>\n<|im_start|>assistant\n"]
        if !referenceBoxes.isEmpty { echoed["reference_boxes"] = referenceBoxes }
        return ["schema": "wevisone-ground/v1", "ok": true,
            "tool": ["name": "native-vision-mask-resident", "producer": "fornace/native-vision-mask", "version": "2.1.0"],
            "request": echoed, "result": result, "model": identity(sess, snap),
            "runtime": ["resident": true, "vision": vision(native.prefix)],
            "sampling": ["greedy": true, "max_new_tokens": maxTokens, "temperature": gen.temperature,
                         "repetition_penalty": gen.repetition_penalty, "exempt_coord_penalty": exempt],
            "tokens": ["generated": ids.count, "ids": ids, "stop_included_ids": rawIDs],
            "timing": ["request_wall_ms": elapsed(start), "runtime_ms": native.total_ms,
                       "loaded_session_ms": loadedMS, "decode_image_ms": native.prefix.decode_image_ms,
                       "vision_encode_ms": native.prefix.vision_encode_ms, "prefix_prefill_ms": native.prefix.prefix_prefill_ms,
                       "suffix_prefill_ms": native.suffix_prefill_ms, "decode_ms": native.decode_ms,
                       "decode_wall_ms": native.decode_wall_ms, "decode_passes": Int(native.decode_passes),
                       "draft_tokens_accepted": Int(native.draft_tokens_accepted), "decoder_ms": decoderMS]]
    }

    private func primary(_ shape: WevisShape, width: Int, height: Int) -> [String: Any] {
        let px = shape.pixels(width: width, height: height)
        return ["space": "source_image_pixels", "origin": "top_left", "format": "xyxy", "ref": shape.label,
                "xyxy_px": px, "xyxy_px_int": px.map { Int($0.rounded()) },
                "xyxy_norm": shape.bins.map { Double($0) / 1000 }, "bins_1000": shape.bins]
    }
    private func elapsed(_ start: ContinuousClock.Instant) -> Double {
        let d = start.duration(to: .now)
        return Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15
    }

    private func primitiveResult(_ name: String, request: [String: Any], data: Data, width: Int, height: Int,
                                  select: String, suffix: [Int32], maxPixels: Int32,
                                  sess: OpaquePointer, tok: TextBPETokenizer, snap: WevisRelease,
                                  start: ContinuousClock.Instant, cancellation: OpaquePointer) throws -> [String: Any] {
        guard ["presence", "box_score", "box_likelihood", "matte", "training_capture"].contains(name) else { throw WevisError("invalid_request", "Unknown primitive") }
        let labels = try tok.encode(select).map(Int32.init)
        let minPixels = snap.generation.min_pixels
        var error = [CChar](repeating: 0, count: 2048)
        var result: [String: Any]
        var info: [String: Any]
        var forwardMS: Double
        switch name {
        case "presence":
            guard request["box"] == nil, request["candidate_boxes"] == nil else { throw WevisError("invalid_request", "presence takes no boxes") }
            var p = wevis_presence_result()
            let ok = data.withUnsafeBytes { bytes in
                prefixTokens.withUnsafeBufferPointer { prefix in
                    suffix.withUnsafeBufferPointer { suffix in
                        labels.withUnsafeBufferPointer { labels in
                            wevis_session_presence(sess, bytes.bindMemory(to: UInt8.self).baseAddress, data.count,
                                prefix.baseAddress, prefix.count, suffix.baseAddress, suffix.count,
                                labels.baseAddress, labels.count, minPixels, maxPixels, &p, &error, error.count)
                        }
                    }
                }
            }
            guard ok else {
                throw WevisError(wevis_cancel_is_requested(cancellation) ? "cancelled" : "runtime", wevisErrorText(error))
            }
            let probs = withUnsafeBytes(of: p.x1_probs) { Array($0.bindMemory(to: Float.self)) }
            result = ["probability_semantics": "teacher_forced_label_prefix_decomposition_not_calibrated",
                      "p_present": p.p_present, "p_absent": p.p_absent, "residual_mass": p.residual_mass,
                      "p_ref": p.p_ref, "p_box": p.p_box, "coord_mass": p.coord_mass,
                      "p_absent_first": p.p_absent_first, "p_absent_second": p.p_absent_second,
                      "p_absent_third": p.p_absent_third, "x1_probs": probs, "x1_argmax_bin": Int(p.x1_argmax),
                      "x1_expected_norm": p.x1_expected]
            info = vision(p.prefix); forwardMS = p.forward_ms
        case "training_capture":
            guard let root = captureRoot, let id = request["capture_id"] as? String, let raw = request["box"] else {
                throw WevisError("invalid_request", "Training capture inputs missing")
            }
            let box = try wevisBox(raw, width:width, height:height)
            let norm = box.enumerated().map { Float($0.element / Double($0.offset%2 == 0 ? width : height)) }
            let include = try request["capture_features"].map { try wevisBool($0, name:"capture_features") } ?? false
            let binding: [String:Any] = ["model":identity(sess,snap), "image":["bytes":data.count,"width":width,"height":height],
                                       "pixel_budget":["min_pixels":minPixels,"max_pixels":maxPixels],
                                       "select":select, "source_box_px":box,
                                       "prefix_token_ids":prefixTokens, "suffix_token_ids":suffix, "label_token_ids":labels]
            if let retained = try retainedWevisCapture(root:root,id:id,metadata:binding,includeFeatures:include) {
                result = ["capture":retained,"source_box_px":box,"retained_capture":true]
                info = ["capture_reused":true,"max_pixels":maxPixels]
                forwardMS = 0
                break
            }
            var p = wevis_training_capture_result()
            let ok = data.withUnsafeBytes { bytes in
                prefixTokens.withUnsafeBufferPointer { prefix in
                    suffix.withUnsafeBufferPointer { suffix in
                        labels.withUnsafeBufferPointer { labels in
                            norm.withUnsafeBufferPointer { box in
                                wevis_session_capture_training(sess, bytes.bindMemory(to:UInt8.self).baseAddress, data.count,
                                    prefix.baseAddress, prefix.count, suffix.baseAddress, suffix.count,
                                    labels.baseAddress, labels.count, box.baseAddress, minPixels, maxPixels,
                                    &p, &error, error.count)
                            }
                        }
                    }
                }
            }
            guard ok else { throw WevisError(wevis_cancel_is_requested(cancellation) ? "cancelled" : "runtime", wevisErrorText(error)) }
            defer { wevis_free_training_capture_result(&p) }
            guard Int(p.prefix.src_width) == width, Int(p.prefix.src_height) == height else {
                throw WevisError("identity", "Training capture is not source bound")
            }
            info = vision(p.prefix)
            var captureMetadata = binding
            captureMetadata["vision"] = info
            let archive = try writeWevisCapture(p, root:root, id:id, includeFeatures:include, cancellation:cancellation,
                metadata:captureMetadata)
            result = ["capture":archive, "decoder_ms":p.decoder_ms, "source_box_px":box]
            forwardMS = p.vlm_forward_ms
        case "matte":
            guard let raw = request["box"] else { throw WevisError("invalid_request", "matte requires box") }
            let box = try wevisBox(raw, width: width, height: height)
            let normalized = box.enumerated().map { Float($0.element / Double($0.offset % 2 == 0 ? width : height)) }
            var p = wevis_matte_result()
            let ok = data.withUnsafeBytes { bytes in
                prefixTokens.withUnsafeBufferPointer { prefix in
                    suffix.withUnsafeBufferPointer { suffix in
                        labels.withUnsafeBufferPointer { labels in
                            normalized.withUnsafeBufferPointer { box in
                                wevis_session_matte_one_forward(sess, bytes.bindMemory(to: UInt8.self).baseAddress, data.count,
                                    prefix.baseAddress, prefix.count, suffix.baseAddress, suffix.count, labels.baseAddress,
                                    labels.count, box.baseAddress, minPixels, maxPixels, &p, &error, error.count)
                            }
                        }
                    }
                }
            }
            guard ok, let alpha = p.alpha_u8 else {
                throw WevisError(wevis_cancel_is_requested(cancellation) ? "cancelled" : "decoder", wevisErrorText(error))
            }
            defer { wevis_free_matte_result(&p) }
            let png = try wevisGrayPNG(Data(bytes: alpha, count: Int(p.width) * Int(p.height)), width: Int(p.width), height: Int(p.height))
            result = ["alpha_base64": png.base64EncodedString(), "box": box, "alpha_width": Int(p.width),
                      "alpha_height": Int(p.height), "decoder_execution": "Metal-FP32-GPU", "decoder_ms": p.decoder_ms]
            info = vision(p.prefix); forwardMS = p.vlm_forward_ms
        case "box_likelihood":
            guard let rawCandidates = request["candidate_boxes"] as? [Any], !rawCandidates.isEmpty,
                  rawCandidates.count <= Int(Int32.max) else {
                throw WevisError("invalid_request", "box_likelihood needs candidate_boxes")
            }
            let candidates = try rawCandidates.map { try wevisBox($0, width: width, height: height) }
            let coords = candidates.flatMap { $0.enumerated().map { Float($0.element / Double($0.offset % 2 == 0 ? width : height)) } }
            var p = wevis_candidate_likelihood_result()
            let ok = data.withUnsafeBytes { bytes in
                prefixTokens.withUnsafeBufferPointer { prefix in
                    suffix.withUnsafeBufferPointer { suffix in
                        labels.withUnsafeBufferPointer { labels in
                            coords.withUnsafeBufferPointer { boxes in
                                wevis_session_score_candidate_likelihood(sess,
                                    bytes.bindMemory(to: UInt8.self).baseAddress, data.count,
                                    prefix.baseAddress, prefix.count, suffix.baseAddress, suffix.count,
                                    labels.baseAddress, labels.count, boxes.baseAddress, Int32(candidates.count),
                                    minPixels, maxPixels, &p, &error, error.count)
                            }
                        }
                    }
                }
            }
            guard ok else {
                throw WevisError(wevis_cancel_is_requested(cancellation) ? "cancelled" : "runtime", wevisErrorText(error))
            }
            defer { wevis_free_candidate_likelihood_result(&p) }
            let count = Int(p.n_candidates), corners = Int(p.corner_count)
            guard count == candidates.count, corners == 16, count <= Int.max / corners,
                  let joint = p.joint_log_probabilities, let nearest = p.nearest_bin_log_probabilities,
                  let tokens = p.nearest_bin_tokens, let terms = p.nearest_bin_token_log_probs,
                  let weights = p.corner_weights, let choice = p.choice_probabilities else {
                throw WevisError("runtime", "Native box likelihood returned inconsistent arrays")
            }
            let tokenValues = Array(UnsafeBufferPointer(start: tokens, count: count * 4))
            let termValues = Array(UnsafeBufferPointer(start: terms, count: count * 4))
            let weightValues = Array(UnsafeBufferPointer(start: weights, count: count * corners))
            result = ["candidate_boxes": candidates, "best_index": Int(p.best_index),
                      "joint_log_probabilities": Array(UnsafeBufferPointer(start: joint, count: count)),
                      "nearest_bin_log_probabilities": Array(UnsafeBufferPointer(start: nearest, count: count)),
                      "nearest_bin_token_ids": (0..<count).map { Array(tokenValues[($0 * 4)..<($0 * 4 + 4)]) },
                      "nearest_bin_token_log_probabilities": (0..<count).map { Array(termValues[($0 * 4)..<($0 * 4 + 4)]) },
                      "corner_weights": (0..<count).map { Array(weightValues[($0 * corners)..<($0 * corners + corners)]) },
                      "choice_probabilities": Array(UnsafeBufferPointer(start: choice, count: count)),
                      "choice_log_normalizer": p.choice_log_normalizer,
                      "tree_rows": Int(p.tree_rows), "head_rows": Int(p.head_rows),
                      "score_semantics": "joint_coordinate_log_probability_interpolated_over_16_bin_corners",
                      "choice_semantics": "normalized_only_over_supplied_candidates"]
            info = vision(p.prefix); forwardMS = p.forward_ms
        default:
            guard let rawReference = request["box"], let raws = request["candidate_boxes"] as? [Any], !raws.isEmpty else {
                throw WevisError("invalid_request", "box_score needs an explicit reference box and candidate_boxes")
            }
            let box = try wevisBox(rawReference, width: width, height: height)
            let candidates = try raws.map { try wevisBox($0, width: width, height: height) }
            let ref01 = box.enumerated().map { Float($0.element / Double($0.offset % 2 == 0 ? width : height)) }
            let coords = candidates.flatMap { $0.enumerated().map { Float($0.element / Double($0.offset % 2 == 0 ? width : height)) } }
            var p = wevis_box_score_result()
            let ok = data.withUnsafeBytes { bytes in
                prefixTokens.withUnsafeBufferPointer { prefix in
                    suffix.withUnsafeBufferPointer { suffix in
                        labels.withUnsafeBufferPointer { labels in
                            ref01.withUnsafeBufferPointer { ref in
                                coords.withUnsafeBufferPointer { boxes in
                                    wevis_session_score_boxes(sess, bytes.bindMemory(to: UInt8.self).baseAddress, data.count,
                                        prefix.baseAddress, prefix.count, suffix.baseAddress, suffix.count, labels.baseAddress,
                                        labels.count, ref.baseAddress, boxes.baseAddress, Int32(candidates.count),
                                        minPixels, maxPixels, &p, &error, error.count)
                                }
                            }
                        }
                    }
                }
            }
            guard ok else {
                throw WevisError(wevis_cancel_is_requested(cancellation) ? "cancelled" : "decoder", wevisErrorText(error))
            }
            defer { wevis_free_box_score_result(&p) }
            result = ["reference_box": box, "candidate_boxes": candidates, "best_index": Int(p.best_index),
                      "mask_masses": Array(UnsafeBufferPointer(start: p.mask_masses, count: Int(p.n_candidates))),
                      "mass_shares": Array(UnsafeBufferPointer(start: p.mass_shares, count: Int(p.n_candidates))),
                      "score_semantics": "single_reference_mask_mass_share", "decoder_ms": p.decoder_ms]
            info = vision(p.prefix); forwardMS = p.vlm_forward_ms
        }
        return ["schema": "wevisone-primitive/v1", "ok": true, "primitive": name,
                "image": ["bytes": data.count, "width": width, "height": height], "select": select,
                "result": result, "model": identity(sess, snap), "vision": info,
                "timing": ["forward_ms": forwardMS, "request_wall_ms": elapsed(start)]]
    }
}
