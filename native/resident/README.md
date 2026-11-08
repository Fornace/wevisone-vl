# Native resident WeVis producer

Producer: `wevisone-vl/native/resident`. One producer process holds the 2B weights, an image
cache (vision taps, mask canvas and prefix KV per image) and the mask decoder, and serves every
consumer over one producer-owned Unix-domain socket. The published reference is
`~/Models/wevisone-vl-2b-resident-current`. Eugeny and Imagineer still call the one-shot
`wevisone-ground` under `~/Models/wevisone-vl-2b-current` until they apply the switch below.

## Build

`nice -n 15 make -C native/resident -j4 all IMAGINEER=<imagineer checkout>`

`IMAGINEER` must be a checkout at a fixed commit (the published reference records it), not a
tree another session is editing: the Makefile compiles its `TextBPETokenizer.swift` and
`Sources/ImagineerMetal/Kernels` by reference. It does not copy or modify Imagineer sources.
The runtime uses the real 2B BF16 model, 1024-wide 24-block vision tower, 2048-wide 28-block
language model, untied 152680-row head, M-RoPE and four pre-merge taps. The host is a classic
tracked-resource `MTLCommandQueue` with Metal 4.1 shaders. The released 9,511,460-parameter
decoder is native FP32 **Accelerate CPU**; a Metal decoder implementation is not claimed.

`export_decoder_weights.py` converts the released 296-tensor decoder to safetensors and
checks exact tensor-byte readback. No inference is performed by the exporter.

## Execution

- Prefill projections (vision tower, mergers, prefix, prompt suffix, primitives), one row or
  many, use a 64x128 MPP GEMM over device tensors (`wevis_bf16_linear_wide`); its output was
  byte-identical to the previous `imagineer_bf16_linear` on every WeVis prefill shape.
- Vision attention (head 64) and causal language prefill attention (head 128, 16 over 8 KV
  heads) are staged flash attention on 16x32x32 TensorOps with FP32 online softmax; the
  probabilities enter P*V as a BF16 high part plus a BF16 residual.
- Decode runs passes of up to 16 rows: the last generated token plus a draft. Projections are
  one GEMV per group (q|k|v, gate/up with SiLU, residual epilogues, FP32 head) whose per-element
  arithmetic does not depend on the row count, so each row is bit-identical to a one-row pass.
  Greedy selection runs on the GPU over the full row; the host applies the released repetition
  penalty to the request's seen ids. A pass keeps the draft prefix the model selects itself, so
  the emitted ids are those of sequential greedy decoding. Drafts are the caller's expected
  answer head (`<ref>{select}</ref><box>` for a selector task) and the closing structure of a
  complete box or point. There is no non-drafting or host-sampling decode path in the tree;
  comparisons use a separately built earlier commit.
- Decode and candidate-lattice attention split keys into 64-key chunks and merge them in order.
- Vision and prefix command buffers are committed back to back and joined once; the mask canvas
  is built on a CPU thread meanwhile. A repeated image reuses the prefix rows the session holds.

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
penalty, `exempt_coord_penalty`, stop ids, and `max_new_tokens`. The published reference uses
the model card settings of `~/Models/wevisone-vl-2b-current/generation.json` (greedy,
repetition penalty 1.05 applied to coordinate tokens too, as upstream `generate` and the
one-shot producer do, 16384..524288 pixels) and the released engine's 4096-token decode budget.
`max_pixels=2007040` is the paper's 1960-token budget. Explicit request overrides are recorded,
not treated as defaults.

## Socket protocol

One newline-delimited JSON request per connection:

```
{"schema":"wevisone-resident/v1","id":"caller-request-id","request":{"image":"BASE64_OR_DATA_URL","task":"referring","select":"the red apple"}}
```

Reply: `{schema, id, ok:true, result:<wevisone-ground/v1>}` or
`{schema, id, ok:false, error:{kind,message}}`.

The socket is mode 0600 in a same-user 0700 directory. Existing sockets are not replaced.
Same-UID clients are admitted serially. One owner starts one producer process with its
explicit `--reference` and `--socket`, waits for the socket, then gives that same socket path
and expected reference SHA-256 to every client. No client starts its own producer.

The request limit is 64 MiB including the NDJSON envelope. Ordinary requests keep the write
side open until one newline-framed reply with matching `id`; do not half-close to signal a
complete ordinary request. To cancel a completely transmitted request, the client calls
`shutdown(SHUT_WR)` and retains the read side. A correlated `error.kind: cancelled` reply
is emitted after the operation unwinds and its GPU lease is released. A completed successful
reply may race with cancellation and represents completion, not a cancellation acknowledgement.
Before the newline, a write-side EOF produces `error.kind: transport`, message `Incomplete request`
and an empty id, because no envelope was admitted; no model execution starts. A lost connection,
EOF without the terminal frame, or timeout is an unknown outcome, not proof of joined cancellation
and not permission for an automatic retry. The service uses its configured idle interval as the
socket read/write timeout; the client must enforce and report its own timeout.

The original encoded image bytes and SHA, model/reference identities, prompt, generated ids,
box/point geometry, raw answer and timings are returned. `model.reference_sha256` is the
snapshot actually loaded and remains unchanged on a warm session even if its reference file
is replaced; clients compare it to their explicitly expected digest. Invalid shapes fail rather
than being silently discarded. Explicit `none`/`null` is distinct from malformed output.

Task inputs match the released task prompts. All coordinates supplied in `reference_boxes`,
`box`, and `candidate_boxes` are source pixels. OCR and visual prompting take no selector.
`primitive: presence` exposes the prefix-decomposition masses plus all 1001 x1 probabilities;
these are not calibrated semantic confidences. `primitive: matte` teacher-forces an explicit
box through the consumed `<OBJ>` state. `primitive: box_score` takes one explicit reference
`box` and measures every candidate on that same decoded alpha; raw masses and mass shares are
not model likelihoods. The separate `primitive: box_likelihood` accepts candidate boxes without
a reference mask. One shared-prefix, ancestor-masked coordinate tree computes the model's
full-vocabulary conditional log probabilities and near-bin interpolation; choice probabilities
normalize only across the supplied candidate set. Attempt 06 measured this tree against its
own presence forward on one real image, not against an independent model oracle. Whole generation
and zero-generation masks never substitute SAM2/Mask2Alpha for the WeVis decoder.

Normal service requests own the shared `/tmp/fornace-gpu.lock` flock while executing.
`--external-gpu-lock` is only for a complete bounded run started by `gpu_lock_run`: the service
checks that the recorded lock child PID matches its process group and that flock is held.
The helper owns that enclosing lifetime. Runtime verification must not start an unguarded job.

## Current state, 8 November 2026

Receipts: `~/works/artifacts/wevisone-vl/consolidation-20261108/`. M5 Max, 48 GB, macOS Low
Power Mode on AC (`pmset powermode 1`) during every run, so absolute times are capped; each
comparison below ran inside one GPU-locked session. Card settings, 512-token pixel budget,
1024 x 1024 bottle label (484 image tokens).

| Phase, ms | Before (185e0a7) | Now | One-shot llama.cpp, same session |
| --- | --- | --- | --- |
| Image decode and preprocessing (CPU) | 67 | 34 | in prefill |
| Vision tower (GPU) | 852 | 62 | prefill 170 to 234 |
| Prefix prefill (GPU) | 744 | 46 | (with vision) |
| Prompt suffix prefill (GPU) | 189 | 26 | (with vision) |
| Decode, 15 tokens (wall) | 914 GPU | 70 in 5 passes; 165 in 15 passes without drafts | 114 to 212 |
| New image, compute | about 2,770 | 200 to 320 | 300 to 450 |
| Repeated image, runtime | about 980 | 80 to 100 | not cached |
| Presence, one forward | 159 | 23 to 31 | none |
| box_likelihood, 4 candidates | 288 | 37 | none |

Every request through the one-shot producer pays its own SHA-256 and load: 4.2 to 4.6 s
end to end in the same session. Through the published reference a new image took 272 to
301 ms and a repeated one 154 to 181 ms at the client, socket and base64 included. The resident pays them once per process lifetime: 2.46 s
of weight SHA-256 with a warm page cache, then about 0.57 s of first-touch work in the first
request. Request transport no longer rescans the request for its newline (quadratic) and
decodes base64 from UTF-8 bytes (53 ms to 1.2 ms on 2.6 MB).

Exactness: the wide GEMM is byte-identical to the previous prefill GEMM on all thirteen
prefill shapes; every GEMV row grouping is byte-identical to a one-row pass; a measurement
build with drafting disabled emitted the same ids as drafting on all 17 retained requests. The MPP attention kernels are not
bit-identical to the previous FP32-probability kernels (vision max abs difference 0.0005,
language prefill 0.004 on random BF16 inputs).

Parity with the one-shot producer at the 512-token budget: the installed producer letterboxes
non-square inputs (llama.cpp 0.7.0, PAD_CEIL), so its boxes on the 1344 x 768 images are
shifted (porch table y 743..983 instead of 751..999). The `fix/coord-map` build now on `main`
hands mtmd the transformers-resized bitmap and is the correct reference; on square images both
one-shot builds agree. Against it, the resident matched moss apple, Imagineer apple, porch table
and the explicit `none` exactly; the bottle label (390, 426, 610, 762 against 391, 427, 609,
762), parked bicycles (x2 217 against 219), palm tree (y1 155 against 154) and barred window
(y2 384 against 387) differ by 1 to 3 bins of 1000. Over those 8 and the 24 owner images
(referring on each question's object phrase), the published resident matched that reference
token for token on 21/32 and the previous resident (185e0a7, built separately) on 22/32, with
the same spread of the rest: 1 bin on 5, 2 on 4 (3 for the previous), 3 on 1 and 10 on the
whole-room `h3_classroom` box for both. Every absence matched.

Accuracy on the 24 owner images behind `systemone-24images-eval.json` (12 present, 12 absent):
- `presence` on the question's object phrase separates every case: present p_present
  0.941 to 1.000, absent at most 0.0055. Any threshold in that gap scores 24/24 (AUC 1.0,
  leave-one-out 24/24); use **p_present > 0.5**. Twenty-four images cannot show the error
  rate near the threshold.
- Scene choice among the eval's four descriptions by highest `presence`: 23/24 (the
  SystemOne Eugeny reader scored 5/24 on the same items).
- Referring generation answered `none` exactly on the 12 absent cases and a box on the 12
  present ones.
- `box_likelihood` chose the generated box over three competitors (shifted by half a side,
  or its central 60%) on 12/12, and the reference-mask box over the same competitors on 5/5
  r15 masks (label, wine glass, cat, dress, hair).

Not measured: Imagineer's app path through the socket, shared residency of both consumers on
one process, idle unload and reload, matte quality, and the 4B model.


## Consumer switch (not applied)

The published reference is `~/Models/wevisone-vl-2b-resident-current` ->
`wevisone-vl-2b-resident-20261108` (`MANIFEST.json`, `reference.json`, `generation.json`,
`bin/wevisone-resident`, `bin/wevis_kernels.metallib`, `mask_decoder.safetensors`, hard-linked
`weights/model.safetensors` and `tokenizer.json`). `~/Models/wevisone-vl-2b-current` and its
one-shot `wevisone-ground` are unchanged. One producer process serves every consumer of a user:
whoever starts it passes the same socket path and the SHA-256 of `reference.json`
(`MANIFEST.json` `entry.reference_sha256`) to both clients; neither client starts a second one.

After both consumers run on the resident producer, the per-request one-shot path is deleted
with its artifacts: `native/wevisone_ground.cpp`, `native/CMakeLists.txt`,
`native/package_runtime_closure.sh` and their README here, Eugeny's process transport in
`WevisGround.swift`, Imagineer's `wevisone-ground` invocation and `native.json` validation, and
the GGUF selection pack (`~/Models/wevisone-vl-2b-selection`, its remote pack and the
`wevisone-vl-2b-current` link). Parity references then come from a separately built earlier
commit or binary, never from slow code kept in the tree.

Start (0700 socket directory, one owner):

```
R=~/Models/wevisone-vl-2b-resident-current
$R/bin/wevisone-resident --reference $R/reference.json --socket <dir>/s --idle-seconds=900
```

### Eugeny (`native/WevisGround.swift`, `native/WevisResidentClient.swift`)

1. Export `WEVISONE_RESIDENT_SOCKET=<dir>/s` and
   `WEVISONE_RESIDENT_REFERENCE_SHA256=$(shasum -a 256 $R/reference.json | cut -d' ' -f1)` for
   the serve host. `WevisGround` then uses the existing `.resident` transport and
   `WevisVisualDecision` (`backend: "wevis"`) the same client; no code change is needed to route.
2. Make the resident transport the default and delete the per-request process transport in
   `WevisGround.swift` (PLAN decision 14: no new consumers of `native/WevisGround.swift`'s process
   path). Keep the client's checks: matched `id`, `model.reference_sha256`, echoed select, image
   SHA and size, `sampling.exempt_coord_penalty`.
3. Timing fields change: the resident reports `timing.request_wall_ms`, `runtime_ms`,
   `vision_encode_ms`, `prefix_prefill_ms`, `suffix_prefill_ms`, `decode_ms` (GPU),
   `decode_wall_ms`, `decode_passes`, `draft_tokens_accepted`, and `loaded_session_ms` (the cold
   load); there is no `weights_digest_ms`/`model_load_ms` per request.
4. Update `docs/native/serving.md` "Default path"/"Resident route" with the measured numbers in
   `~/works/artifacts/wevisone-vl/consolidation-20261108/`.

### Imagineer (`Sources/ImagineerImageRuntime/MacAutoMaskService.swift`, `MacSelectionModels.swift`)

1. `MacSelectionModel.wevis`: reference directory `wevisone-vl-2b-resident-current`; `validate`
   reads `MANIFEST.json` (model `wevisone-vl-2b-resident`) and checks each listed file's `bytes`,
   `bin/wevisone-resident` executable, and `reference.json` schema `wevisone-resident-reference/v1`
   instead of `native.json` `wevis.native.grounding/v2`.
2. Add one app-lifetime owner of the producer process (start lazily on first selection, socket in
   `~/Library/Application Support/Imagineer/wevis/` mode 0700, wait for the socket, SIGTERM and
   join on app shutdown), or connect to the shared socket when the owner exported one.
3. Replace `process.run(grounder, ["--image", ..., "--select", ..., "--model-ref", ...])` with one
   NDJSON envelope `{"schema":"wevisone-resident/v1","id":<uuid>,"request":{"image":<base64 of
   source.png>,"task":"referring","select":<description>}}` and read one newline-framed reply.
   Require `ok`, the same `id`, `model.reference_sha256` equal to the digest read at validation,
   and `result.schema == "wevisone-ground/v1"`; every existing guard on `result` (select echo,
   image width/height/SHA-256, box space/origin/format, non-empty boxes,
   `parse.stopped_on_eos && !parse.budget_exhausted`) applies unchanged.
4. Cancellation: after the request is fully written, `shutdown(SHUT_WR)` asks the producer to
   join the GPU work; it replies `error.kind: "cancelled"`. A lost connection is an unknown
   outcome, not a cancellation.
5. `Timing`: map `groundingPrefillSeconds` to `vision_encode_ms + prefix_prefill_ms +
   suffix_prefill_ms`, `groundingDecodeSeconds` to `decode_wall_ms`, model load to
   `loaded_session_ms` on the cold request only, and drop weight verification per request.
6. Settings download: publish a selection pack for the resident reference (it ships
   `model.safetensors` 4.88 GB instead of the two GGUFs) before switching installed users.
