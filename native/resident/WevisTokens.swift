import Foundation

// Parse the released special-token grammar directly. Text outside shapes is kept in
// response, never used to invent geometry, count, absence or a decoder association.
struct WevisShape {
    let label: String
    let kind: String
    let bins: [Int]
    var objectIndex: Int?

    func pixels(width: Int, height: Int) -> [Double] {
        bins.enumerated().map { Double($0.element) / 1000 * Double($0.offset % 2 == 0 ? width : height) }
    }
    func json(width: Int, height: Int) -> [String: Any] {
        var out: [String: Any] = ["ref": label, "bins_1000": bins,
                                 kind == "point" ? "xy_px" : "xyxy_px": pixels(width: width, height: height)]
        if let objectIndex { out["obj_index"] = objectIndex }
        return out
    }
}

struct WevisParsed {
    var shapes: [WevisShape] = []
    var absentRefs: [String] = []
    var objectCount = 0

    init(tokens: [Int], tokenizer: TextBPETokenizer) throws {
        let ref = 152670, endRef = 152671, box = 152672, endBox = 152673
        let point = 152674, endPoint = 152675, obj = 152678
        let full = try tokenizer.decode(tokens, skipSpecialTokens: false).trimmingCharacters(in: .whitespacesAndNewlines)
        if ["none", "null"].contains(full.lowercased()) { absentRefs.append(""); return }
        var i = 0, label = ""
        while i < tokens.count {
            if tokens[i] == ref {
                guard let end = tokens[(i + 1)...].firstIndex(of: endRef) else {
                    throw WevisError("malformed_output", "Unclosed <ref> in model answer")
                }
                label = try tokenizer.decode(Array(tokens[(i + 1)..<end]), skipSpecialTokens: false)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                i = end + 1; continue
            }
            let start = tokens[i]
            guard start == box || start == point else {
                if (151669...152678).contains(start) {
                    throw WevisError("malformed_output", "Unexpected structural token outside a box or point: \(start)")
                }
                i += 1; continue
            }
            let close = start == box ? endBox : endPoint, stride = start == box ? 4 : 2
            guard let end = tokens[(i + 1)...].firstIndex(of: close) else {
                throw WevisError("malformed_output", "Unclosed shape in model answer")
            }
            let body = Array(tokens[(i + 1)..<end])
            let bodyText = try tokenizer.decode(body, skipSpecialTokens: false).trimmingCharacters(in: .whitespacesAndNewlines)
            if ["none", "null"].contains(bodyText.lowercased()) {
                absentRefs.append(label); i = end + 1; continue
            }
            var coords: [Int] = [], lastShape: Int?
            for token in body {
                if (151669...152669).contains(token) {
                    coords.append(token - 151669)
                    if coords.count == stride {
                        if stride == 4, !(coords[0] < coords[2] && coords[1] < coords[3]) {
                            throw WevisError("malformed_output", "Model emitted a degenerate or inverted box")
                        }
                        shapes.append(WevisShape(label: label, kind: stride == 4 ? "box" : "point", bins: coords))
                        lastShape = shapes.count - 1
                        coords.removeAll(keepingCapacity: true)
                    }
                } else if token == obj {
                    guard stride == 4, coords.isEmpty, let lastShape, shapes[lastShape].objectIndex == nil else {
                        throw WevisError("malformed_output", "<OBJ> has no unique preceding box")
                    }
                    shapes[lastShape].objectIndex = objectCount
                    objectCount += 1
                } else {
                    let separator = try tokenizer.decode([token], skipSpecialTokens: false)
                    guard separator.allSatisfy({ $0 == "," || $0.isWhitespace }), coords.isEmpty else {
                        throw WevisError("malformed_output", "Non-coordinate content inside shape: \(separator)")
                    }
                }
            }
            guard coords.isEmpty, lastShape != nil else {
                throw WevisError("malformed_output", "Incomplete or empty model shape")
            }
            i = end + 1
        }
    }
}

// Only the released counting suffix is parsed. Keep the raw model response too;
// never replace a missing or malformed model count with a shape count.
func wevisReportedCount(_ response: String) throws -> Int? {
    let pattern = #"Total number:\s*([0-9]+)(?=\s*\.?(?:\s|$))"#
    let expression = try NSRegularExpression(pattern: pattern)
    let range = NSRange(response.startIndex..<response.endIndex, in: response)
    let matches = expression.matches(in: response, range: range)
    guard matches.count <= 1 else { throw WevisError("malformed_output", "Count response contains multiple totals") }
    guard let match = matches.first, let numberRange = Range(match.range(at: 1), in: response) else { return nil }
    guard let count = Int(response[numberRange]) else { throw WevisError("malformed_output", "Count exceeds integer range") }
    return count
}

func wevisPrompt(task: String, select: String, boxes: [[Double]], width: Int, height: Int) throws -> String {
    let trimmed = select.trimmingCharacters(in: .whitespacesAndNewlines)
    let labels = select.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        .filter { !$0.isEmpty }.joined(separator: ". ")
    let phrase = trimmed.last.map { ".?!".contains($0) } == true ? trimmed : trimmed + "."
    switch task {
    case "referring": return "Locate the instances that match the following description: " + phrase
    case "detection": return "Locate all the instances that match the following description: " + labels + "."
    case "point": return "point to: " + labels
    case "count_box": return "How many \(trimmed.isEmpty ? "objects" : trimmed) in the image? Please count them with boxes."
    case "count_point": return "How many \(trimmed.isEmpty ? "objects" : trimmed) in the image?"
    case "ocr_grounding": return "Locate the following text in the image: " + trimmed
    case "ocr": return "detect all the word in the box format"
    case "segmentation", "matting":
        return "Locate the instances that match the following description and provide the alpha mattes: " + phrase
    case "visual_prompt":
        guard !boxes.isEmpty else { throw WevisError("invalid_request", "visual_prompt needs reference_boxes") }
        let encoded = try boxes.map { box -> String in
            let bins = box.enumerated().map { Int($0.element / Double($0.offset % 2 == 0 ? width : height) * 1000) }
            guard bins[0] < bins[2], bins[1] < bins[3] else {
                throw WevisError("invalid_request", "Reference box collapses on the model coordinate grid")
            }
            return bins.map { "<\($0)>" }.joined()
        }.joined(separator: ",")
        return "Locate all similar objects in the image based on the reference boxes: <ref>object 1</ref><box>\(encoded)</box>"
    case "freeform": return trimmed
    default: throw WevisError("invalid_request", "Unsupported WeVis task \(task)")
    }
}
