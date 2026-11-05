import Foundation
import CryptoKit
import CWevis
import Darwin

func retainedWevisCapture(root: URL, id: String, metadata: [String: Any], includeFeatures: Bool) throws -> [String: Any]? {
    let directory = root.appendingPathComponent(id, isDirectory:true)
    var st = stat()
    if lstat(directory.path, &st) != 0 {
        guard errno == ENOENT else { throw WevisError("capture", "Cannot inspect capture directory") }
        return nil
    }
    guard (st.st_mode & S_IFMT) == S_IFDIR, st.st_uid == getuid(), (st.st_mode & 0o077) == 0 else {
        throw WevisError("capture", "Existing capture is not a private owned directory")
    }
    let manifest = directory.appendingPathComponent("capture.json")
    guard FileManager.default.fileExists(atPath:manifest.path) else {
        throw WevisError("capture_incomplete", "Unsealed capture attempt retained: \(id)")
    }
    let bytes = try Data(contentsOf:manifest)
    guard let record = try JSONSerialization.jsonObject(with:bytes) as? [String:Any],
          record["schema"] as? String == "wevisone-training-capture/v1",
          record["includes_native_features"] as? Bool == includeFeatures,
          let tensors = record["tensors"] as? [String:Any], let file = tensors["path"] as? String,
          let digest = tensors["sha256"] as? String, let count = tensors["bytes"] as? Int else {
        throw WevisError("capture", "Invalid sealed capture manifest")
    }
    for key in ["model", "image", "pixel_budget", "select", "source_box_px", "prefix_token_ids", "suffix_token_ids", "label_token_ids"] {
        guard let actual = record[key], let expected = metadata[key],
              try JSONSerialization.data(withJSONObject:actual, options:[.sortedKeys,.fragmentsAllowed]) ==
                  JSONSerialization.data(withJSONObject:expected, options:[.sortedKeys,.fragmentsAllowed]) else {
            throw WevisError("capture", "Capture identity differs at \(key)")
        }
    }
    guard URL(fileURLWithPath:file).standardizedFileURL == directory.appendingPathComponent("teacher.safetensors").standardizedFileURL else {
        throw WevisError("capture", "Capture tensor path differs from its owning directory")
    }
    let raw = try Data(contentsOf:URL(fileURLWithPath:file), options:.mappedIfSafe)
    guard raw.count == count, wevisSHA256(raw) == digest else { throw WevisError("capture", "Sealed native tensor bytes changed") }
    let fd = open(directory.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
    guard fd >= 0 else { throw WevisError("capture_commit_uncertain", "Cannot reconcile capture directory durability") }
    let synced = fsync(fd)
    close(fd)
    guard synced == 0 else { throw WevisError("capture_commit_uncertain", "Cannot confirm capture directory durability") }
    return ["path":manifest.path, "sha256":wevisSHA256(bytes), "tensors":tensors]
}

// Exact native tensor archive for the Step3 teacher consumer. No pixel changes or
// retokenization. File creation is exclusive and cancellation leaves an unsealed
// partial in its owned directory, never a success reference.
func writeWevisCapture(_ native: wevis_training_capture_result, root: URL, id: String,
                       includeFeatures: Bool, cancellation: OpaquePointer,
                       metadata: [String: Any]) throws -> [String: Any] {
    guard !id.isEmpty, id.utf8.count <= 128,
          id.utf8.allSatisfy({ (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) || [45,95].contains($0) }) else {
        throw WevisError("invalid_request", "capture_id must contain only ASCII letters, digits, underscore or hyphen")
    }
    let fm = FileManager.default
    var st = stat()
    guard lstat(root.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR,
          st.st_uid == getuid(), (st.st_mode & 0o077) == 0 else {
        throw WevisError("capture", "Capture root must be an existing private owned directory")
    }
    let directory = root.appendingPathComponent(id, isDirectory: true)
    guard mkdir(directory.path, 0o700) == 0 else {
        throw WevisError("capture", "Cannot create exclusive capture \(id): \(String(cString: strerror(errno)))")
    }
    let parentFD = open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
    guard parentFD >= 0 else { throw WevisError("capture", "Cannot sync capture parent directory") }
    let parentSync = fsync(parentFD)
    close(parentFD)
    guard parentSync == 0 else { throw WevisError("capture", "Capture parent directory sync failed") }
    let target = directory.appendingPathComponent("teacher.safetensors")
    let fd = open(target.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)
    guard fd >= 0 else { throw WevisError("capture", "Cannot create capture tensor file") }
    defer { close(fd) }
    struct Plane {
        let name: String
        let shape: [Int]
        let pointer: UnsafeRawPointer
        let count: Int
        let dtype: String
        let elementBytes: Int
    }
    guard let tseg = native.t_seg, let logits = native.mask_logits,
          native.t_seg_stride == 2048, native.mask_height == 1024, native.mask_width == 1024 else {
        throw WevisError("capture", "Native teacher tensor geometry differs")
    }
    guard let rgb = native.rgb_canvas, let patches = native.patch_words, native.rgb_canvas_count == 3*1024*1024,
          native.patch_h == native.tap_height, native.patch_w == native.tap_width,
          native.patch_vector == 1536,
          native.patch_word_count == Int(native.patch_h) * Int(native.patch_w) * 1536 else {
        throw WevisError("capture", "Native image inputs differ from the capture geometry")
    }
    var planes = [Plane(name: "teacher_t_seg", shape: [1,2048], pointer: UnsafeRawPointer(tseg), count: 2048, dtype:"F32", elementBytes:4),
                  Plane(name: "teacher_mask_logits", shape: [1,1024,1024], pointer: UnsafeRawPointer(logits), count: 1024*1024, dtype:"F32", elementBytes:4),
                  Plane(name:"decoder_rgb", shape:[1,3,1024,1024], pointer:UnsafeRawPointer(rgb), count:3*1024*1024, dtype:"F32", elementBytes:4),
                  Plane(name:"patch_words", shape:[Int(native.patch_h) * Int(native.patch_w),1536], pointer:UnsafeRawPointer(patches), count:Int(native.patch_word_count), dtype:"BF16", elementBytes:2)]
    if includeFeatures {
        guard let taps = native.taps, native.tap_count == 4, native.tap_channels == 1024,
              native.tap_height > 0, native.tap_width > 0 else {
            throw WevisError("capture", "Native premerge capture geometry differs")
        }
        let planeCount = Int(native.tap_plane_count)
        guard planeCount == 1024 * Int(native.tap_height) * Int(native.tap_width), planeCount <= Int.max/4 else {
            throw WevisError("capture", "Native tap plane count differs from shape")
        }
        planes.append(Plane(name:"premerge_taps", shape:[4,1024,Int(native.tap_height),Int(native.tap_width)],
                            pointer:UnsafeRawPointer(taps), count:4*planeCount, dtype:"F32", elementBytes:4))
    }
    var header: [String: Any] = ["__metadata__": ["format":"wevis-native-training-capture/v1", "endianness":"little"]]
    var offset = 0
    for plane in planes {
        guard plane.count <= (Int.max - offset)/plane.elementBytes else { throw WevisError("capture", "Capture size overflow") }
        let end = offset + plane.count*plane.elementBytes
        header[plane.name] = ["dtype":plane.dtype, "shape":plane.shape, "data_offsets":[offset,end]]
        offset = end
    }
    var json = try JSONSerialization.data(withJSONObject:header, options:[.sortedKeys])
    while json.count % 8 != 0 { json.append(0x20) }
    var prefix = UInt64(json.count).littleEndian
    var hasher = SHA256()
    func append(_ bytes: UnsafeRawBufferPointer) throws {
        let chunkSize = 1 << 20
        for start in stride(from: 0, to: bytes.count, by: chunkSize) {
            if wevis_cancel_is_requested(cancellation) { throw WevisError("cancelled", "Cancelled during teacher capture write") }
            let count = min(chunkSize, bytes.count-start)
            let ptr = bytes.baseAddress!.advanced(by:start)
            var cursor = 0
            while cursor < count {
                let wrote = Darwin.write(fd, ptr.advanced(by:cursor), count-cursor)
                if wrote < 0 && errno == EINTR { continue }
                guard wrote > 0 else { throw WevisError("capture", "Tensor write failed: \(String(cString: strerror(errno)))") }
                cursor += wrote
            }
            hasher.update(data: Data(bytes:ptr, count:count))
        }
    }
    try withUnsafeBytes(of:&prefix) { try append($0) }
    try json.withUnsafeBytes { try append($0) }
    for plane in planes {
        try append(UnsafeRawBufferPointer(start:plane.pointer, count:plane.count*plane.elementBytes))
    }
    guard fsync(fd) == 0 else { throw WevisError("capture", "Capture fsync failed") }
    let sha = hasher.finalize().map { String(format:"%02x", $0) }.joined()
    let tensorRef: [String: Any] = ["path":target.path, "sha256":sha, "bytes":8+json.count+offset]
    var record = metadata
    record["schema"] = "wevisone-training-capture/v1"
    record["tensors"] = tensorRef
    record["includes_native_features"] = includeFeatures
    record["tap_layout"] = "CHW; blocks5,11,17,23, before spatial merge"
    record["obj_boundary"] = "final-layer residual at the position consuming OBJ, before final norm"
    record["query_coordinate_token_ids"] = withUnsafeBytes(of:native.query_box_bins) { Array($0.bindMemory(to:Int32.self)) }
    let manifest = directory.appendingPathComponent("capture.json")
    let encoded = try JSONSerialization.data(withJSONObject:record, options:[.sortedKeys])
    let partial = directory.appendingPathComponent("capture.json.partial")
    try encoded.write(to:partial, options:[.withoutOverwriting])
    try fm.setAttributes([.posixPermissions:0o600], ofItemAtPath:partial.path)
    let mfd = open(partial.path, O_RDONLY | O_NOFOLLOW)
    guard mfd >= 0 else { throw WevisError("capture", "Cannot open capture metadata for sync") }
    let synced = fsync(mfd)
    close(mfd)
    guard synced == 0, link(partial.path, manifest.path) == 0 else { throw WevisError("capture", "Cannot seal capture metadata") }
    if unlink(partial.path) != 0 { fputs("Capture committed; partial metadata cleanup failed: \(partial.path)\n", stderr) }
    let directoryFD = open(directory.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
    guard directoryFD >= 0 else {
        throw WevisError("capture_commit_uncertain", "Capture metadata linked but directory sync unavailable; reconcile this same capture id")
    }
    let directorySync = fsync(directoryFD)
    close(directoryFD)
    guard directorySync == 0 else {
        throw WevisError("capture_commit_uncertain", "Capture metadata linked but durability unconfirmed; reconcile this same capture id")
    }
    return ["path":manifest.path, "sha256":wevisSHA256(encoded), "tensors":tensorRef]
}
