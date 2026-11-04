# Native resident WeVis candidate

Producer: `wevisone-vl/native/resident`. Consumers connect to one producer-owned Unix-domain
socket. Eugeny and Imagineer still use their existing measured one-shot path until this
candidate's parity and lifecycle are verified. No installed reference has been changed.

## Build

`nice -n 15 make -C native/resident -j1 all`

`IMAGINEER` selects the existing Imagineer checkout. The Makefile compiles its
`TextBPETokenizer.swift` and Metal kernels by reference, with actual input-file dependencies.
It does not copy or modify Imagineer sources. The added runtime uses the real 2B BF16 model,
1024-wide 24-block vision tower, 2048-wide 28-block language model, untied 152680-row head,
M-RoPE and four pre-merge taps. The host is classic tracked-resource `MTLCommandQueue` with
Metal 4.1 shaders. The released 9,511,460-parameter decoder is native FP32 **Accelerate CPU**;
a Metal decoder implementation is not claimed.

`export_decoder_weights.py` converts the released 296-tensor decoder to safetensors and
checks exact tensor-byte readback. No inference is performed by the exporter.

## Explicit model reference

Start with `wevisone-resident --reference FILE --socket PATH --idle-seconds=300`.
The reference must have schema `wevisone-resident-reference/v1`, model id,
`weights`, `tokenizer`, `generation`, `metallib`, and `decoder` entries, each `{path, sha256}`,
plus `preprocessing_id: wevis-rgb8-bicubic-blockmajor-v1` and `upstream` provenance.
Relative paths resolve beside that reference. Missing paths or incorrect identities fail;
there are no retired-model fallbacks. The exact reference/settings/tokenizer are frozen for
each resident model lifetime. An idle or memory-pressure unload clears weights and caches;
the next load verifies the reference again.

`generation.json` supplies the system prompt, min/max pixels, greedy sampling, repetition
penalty, `exempt_coord_penalty`, stop ids, and `max_new_tokens`. The 1960-token comparison is
`max_pixels=2007040`; the retained 512-token setting is 524288. Upstream engine defaults use
2025 tokens, a distinct value. Explicit request overrides are recorded, not treated as defaults.

## Socket protocol

One newline-delimited JSON request per connection:

```
{"schema":"wevisone-resident/v1","id":"caller-request-id","request":{"image":"BASE64_OR_DATA_URL","task":"referring","select":"the red apple"}}
```

Reply: `{schema, id, ok:true, result:<wevisone-ground/v1>}` or
`{schema, id, ok:false, error:{kind,message}}`.

The socket is mode 0600 in a same-user 0700 directory. Existing sockets are not replaced.
Same-UID clients are admitted serially; a disconnected caller cancels only its operation.
Native GPU command buffers are joined before the queue is reused. The original encoded image
bytes and SHA, model/reference identities, prompt, generated ids, box/point geometry, raw
answer and timings are returned. Invalid shapes fail rather than being silently discarded.
Explicit `none`/`null` is distinct from malformed output.

Task inputs match the released task prompts. All coordinates supplied in `reference_boxes`,
`box`, and `candidate_boxes` are source pixels. OCR and visual prompting take no selector.
`primitive: presence` exposes the prefix-decomposition masses plus all 1001 x1 probabilities;
these are not calibrated semantic confidences. `primitive: matte` teacher-forces an explicit
box through the consumed `<OBJ>` state. `primitive: box_score` takes one explicit reference
`box` and measures every candidate on that same decoded alpha; raw masses and mass shares are
not model likelihoods. The separate `primitive: box_likelihood` accepts candidate boxes without
a reference mask. One shared-prefix, ancestor-masked coordinate tree computes the model's
full-vocabulary conditional log probabilities and near-bin interpolation; choice probabilities
normalize only across the supplied candidate set. This tree path is source-built but numerically
unmeasured. Whole generation and zero-generation masks never substitute SAM2/Mask2Alpha for the
WeVis decoder.

Normal service requests own the shared `/tmp/fornace-gpu.lock` flock while executing.
`--external-gpu-lock` is only for a complete bounded run started by `gpu_lock_run`: the service
checks that the recorded lock child PID matches its process group and that flock is held.
The helper owns that enclosing lifetime. Runtime verification must not start an unguarded job.

## Measured scope, 4 November 2026

Artifacts: `~/works/artifacts/eugeny/l5-ground-20261104/resident-producer/`.

- Attempt 01: actual bottle label, 512-token cap, coordinate-penalty exemption disabled to
  match legacy settings. Generated response and bins `[391,427,609,762]` equal the retained
  one-shot producer. Repeat ids identical; ViT and prefix-KV cache hit. Socket wall 13967.6 ms
  cold including load, 1531.5 ms warm. Warm native runtime 832.9 ms; decode GPU 687.5 ms.
- Attempt 02: same bottle equality. Apple differs at x2: native 938 versus retained 939,
  a 1.024 px difference on the 1024 px source. **Exact cross-image parity failed**; command
  exited 1. The absent school-bus generation returned explicit `none`, `found:false`.
- At the 1960-token budget, the 1024-square label uses 1024 image tokens and changes its box
  to `[391,427,608,763]`. This is a changed configuration, not a matched parity comparison.
- Attempt 03 used the older binary with the corrected lowercase `none` readout. The retained
  bottle response and bins match; warm socket was 1305.5 ms, native runtime 848.1 ms. Two
  same-image presence calls ranked the label present and the bus absent; forwards were 159.3
  and 147.4 ms. These decomposed masses are not calibrated accuracy.
- Attempt 04 failed: the GPU-locked process exited 124 during cold-load cancellation and no
  post-fix parity requests ran. An independent idle shutdown check found blocking `accept()`
  did not wake on macOS listener shutdown; the producer now uses a nonblocking owned listener.
  The retained real-image malformed-request path returns its `invalid_request` without waiting
  for the GPU and an idle service exits with code 143. In-flight cancellation is still unverified.
- Real-image teacher-forced WeVis decoder and shared-mask candidate scoring executed. Decoder
  took about 3.1 seconds on CPU. This is execution evidence, not matte quality or oracle parity.

Not tested: post-bicubic/head64 apple parity, tree likelihood numerics, complete in-flight
cancellation and idle unload, Imagineer app integration, or the trained Eugeny visual bridge.

Historical 3.3-second legacy timing included 2.327 seconds of hashing, 0.467 seconds of load,
0.172 seconds prefill and 0.146 seconds decode. Resident caching avoids repeated hash/load;
its measured decoder-token compute is slower. These timings do not establish fastest execution.
