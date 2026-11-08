# wevisone-resident/v1

One request per connection, one JSON line each way (64 MiB limit):

```
{"schema":"wevisone-resident/v1","id":"any-id","request":{"image":"<base64 or data URL>","task":"referring","select":"the red apple"}}
```

Reply: `{"schema","id","ok":true,"result":{...}}` or `{"schema","id","ok":false,"error":{"kind","message"}}`.
Keep the write side open until the reply arrives; a write-side EOF before the newline is a
`transport` error, after it a cancellation request.

## Tasks (`task`, default `referring`)

| task | `select` | output |
| --- | --- | --- |
| `referring` | description | boxes of the matching instances, or explicit `none` |
| `detection` | labels, one per line | boxes of every instance |
| `point` | labels | points |
| `count_box`, `count_point` | optional noun | count with boxes or points |
| `ocr_grounding` | text | boxes of that text |
| `ocr` | none | boxes of every word |
| `visual_prompt` | none, plus `reference_boxes` | boxes like the given ones |
| `segmentation`, `matting` | description | boxes plus one decoded alpha PNG per box |

Reply `result.result`: `found`, `response` (raw answer), `box` (first box), `boxes`, `points`,
`absent` when the model answered `none`, `parse` (`stopped_on_eos`, `budget_exhausted`), and
`mattes` (one source-sized grayscale `alpha_base64` PNG per box) for segmentation and matting.
Each box carries `xyxy_px` (source pixels, top-left origin), `xyxy_px_int`, `xyxy_norm` and
`bins_1000`. `request`, `model`, `sampling`, `tokens`
and `timing` are echoed alongside. Timing fields: `request_wall_ms`, `runtime_ms`,
`loaded_session_ms` (the load this process paid once), `vision_encode_ms`,
`prefix_prefill_ms`, `suffix_prefill_ms`, `decode_wall_ms`, `decode_passes`, `decoder_ms`, and
`gpu_lease` (`held`, `lent`, `shared` or `external`; only `held`, `lent` and `external` are timed
under the GPU lock).

## Primitives (`primitive`, with `select`)

All boxes in requests are source pixels `[x1, y1, x2, y2]`.

| primitive | extra fields | result |
| --- | --- | --- |
| `presence` | none | `p_present`, `p_absent`, `residual_mass`, `x1_probs` (1,001 bins) |
| `box_likelihood` | `candidate_boxes` | `best_index`, `choice_probabilities`, `joint_log_probabilities` |
| `box_score` | `box`, `candidate_boxes` | `best_index`, `mask_masses`, `mass_shares` on the alpha of `box` |
| `matte` | `box` | `alpha_base64` (grayscale PNG), `alpha_width`, `alpha_height`, `decoder_ms` |

Primitive replies have schema `wevisone-primitive/v1` with `image {bytes, width, height}`,
`model`, `vision` and `timing {forward_ms, request_wall_ms, gpu_lease}`.

## Identity

`result.model.release` is the store name of the loaded release (for example
`wevisone-vl-2b-resident-20261108c`); `admission` is `manifest_byte_sizes`. The digests in
`model` are copied from `MANIFEST.json`, not computed. The image cache matches repeated
images by their exact encoded bytes; `image.bytes` echoes the encoded size.

Common error kinds: `invalid_request`, `transport`, `cancelled`, `gpu_lock`, `release`, `runtime`,
`decoder`, `malformed_output`. A lost connection is an unknown outcome, not a cancellation.
