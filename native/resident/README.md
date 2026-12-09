# Native resident WeVis producer

Producer: `wevisone-vl/native/resident`. One producer process per user holds the 2B weights, an
image cache (vision taps, mask canvas and prefix KV per image) and the mask decoder, and serves
every consumer over one Unix-domain socket. The installed release is
`~/Models/wevisone-vl-2b-current` -> `wevisone-vl-2b-resident-20261113m`. Imagineer's text
selection, Eugeny's `/v1/eugeny/ground` route and its SystemOne `wevis` backend all use it. The
shared agent skill is [`skills/wevis`](../../skills/wevis/SKILL.md).

## Build

`nice -n 15 make -C native/resident -j4 all IMAGINEER=<imagineer checkout>`

`IMAGINEER` must be a checkout at a fixed commit (the published reference records it), not a
tree another session is editing: the Makefile compiles its `TextBPETokenizer.swift` and
`Sources/ImagineerMetal/Kernels` by reference. It does not copy or modify Imagineer sources.
The runtime uses the real 2B BF16 model, 1024-wide 24-block vision tower, 2048-wide 28-block
language model, untied 152680-row head, M-RoPE and four pre-merge taps. The host is a classic
tracked-resource `MTLCommandQueue` with Metal 4.1 shaders. The released 9,511,460-parameter
decoder runs the same way, as FP32 Metal compute in `wevis_decoder_kernels.metal`: a unified
tiled conv / transposed-conv / 1x1-block GEMM plus the norm, activation, resize, shuffle,
attention and deformable-attention kernels, on the runtime's own device and queue. The
Accelerate/vDSP CPU decoder this replaces is deleted.

`export_decoder_weights.py` converts the released 296-tensor decoder to safetensors and
checks exact tensor-byte readback. No inference is performed by the exporter. `parity.mm`
feeds the CPU release's own training captures (rgb canvas, taps, teacher state, box and
reference logits) through the Metal decoder and reports per-pixel logit and alpha
differences; `WEVIS_PARITY_QUERIES=N` decodes the capture N times in one request.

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

## Release

`wevisone-resident --release DIR [--socket PATH] [--idle-seconds=N]`

`DIR/MANIFEST.json` (schema `wevisone-resident-release/v2`) names the store, model id,
`preprocessing_id: wevis-rgb8-bicubic-blockmajor-v1`, upstream provenance, the roles
(`executable`, `weights`, `tokenizer`, `generation`, `metallib`, `decoder`) and every file with
its `bytes`, `blake3` and public R2 `url`. The producer admits a release when the store name
equals the directory name and every listed file has its listed size. It does not ask whether
the store's copy of the executable can run: a sandboxed app starts the producer from its own
bundle, and the copy its installer places in the store cannot be executed there. It computes no
digest at start or per request. The BLAKE3 values are written once by
`publish.sh` and checked once by the installer after a download. The same manifest is the
fornace-models `sources.json` and Imagineer's distribution manifest. An idle or memory-pressure
unload clears weights and caches; the next load admits the release again.

`publish.sh SOURCE_RELEASE BUILD_DIR STORE_DIR IMAGINEER_COMMIT R2_PREFIX` hard-links the model
files of an existing release, copies the binary and metallib built from committed HEAD and writes
`MANIFEST.json`. The store goes to R2 bucket `fornace-models` under its own name;
`~/works/repos/fornace-models/install.sh wevisone-vl-2b` installs it.

Loading includes the first-touch work: after the session opens, one synthetic 1024 x 1024
referring request runs and its image is dropped, so the first real request no longer pays the
pipeline and buffer warm-up. The service log records `WEVIS_LOADED open_ms= warm_ms=`.

`generation.json` supplies the system prompt, min/max pixels, greedy sampling, repetition
penalty, `exempt_coord_penalty`, stop ids, and `max_new_tokens`. The release uses
the model card settings of `~/Models/wevisone-vl-2b/generation.json` (greedy,
repetition penalty 1.05 applied to coordinate tokens too, as upstream `generate` does,
16384..524288 pixels) and the released engine's 4096-token decode budget.
`max_pixels=2007040` is the paper's 1960-token budget. Explicit request overrides are recorded,
not treated as defaults.

## Socket protocol

One newline-delimited JSON request per connection:

```
{"schema":"wevisone-resident/v1","id":"caller-request-id","request":{"image":"BASE64_OR_DATA_URL","task":"referring","select":"the red apple"}}
```

Reply: `{schema, id, ok:true, result:<wevisone-ground/v1>}` or
`{schema, id, ok:false, error:{kind,message}}`.

The default socket is `~/Library/Application Support/WeVis/resident.sock` (directory 0700,
socket 0600). The producer holds an exclusive `flock` on `<socket>.lock` for its lifetime and
records its pid there. A second producer for the same socket exits 0 with
`WEVIS_ALREADY_SERVING`, and only the lock holder replaces a stale socket file. The first client
that finds no listener starts the producer detached (new session, stdio to `/dev/null`, log
`resident.log` beside the socket) and retries `connect` for up to 30 s. Same-UID clients are
read and admitted concurrently, and their requests execute one at a time. The producer exits after `--idle-seconds` without a request
(default 900) and unloads on memory pressure. Clients never signal the producer; the fornace-models
installer stops a producer of the previous release after linking a new one.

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

The encoded image size and dimensions, model and release identity, prompt, generated ids,
box/point geometry, raw answer and timings are returned. `model.release` is the store actually
loaded; clients compare it to the store named by the `MANIFEST.json` they resolved. The image
cache matches a repeated image by its exact encoded bytes. Invalid shapes fail rather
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

GPU admission reads the shared GPU lock (`/tmp/fornace-gpu.lock`, or the absolute path in the
environment variable `FORNACE_GPU_LOCK`, which a sandboxed app sets to its app group container)
as it is at that moment, for each
request, on that request's own thread, so a waiting request never holds up another. A free lock
is taken for the request (`timing.gpu_lease: held`). A held lock whose file's first line is the
pid or process group of the connected client (`LOCAL_PEERPID`) or of one of its ancestors lends
that holder's lock (`lent`): whichever session holds the lock now, not the session that started
the producer. A lock held by anyone else means an untimed run, which goes without the lock while
`kern.memorystatus_level` (the free percentage `memory_pressure` prints) is at least 40
(`shared`); below that the request logs `WEVIS_GPU_WAIT`, re-reads all three every 20 ms and can
be cancelled. Another request of this producer holding the lock is waited for, one execution at
most. The load at process start runs only while the lock is free (`WEVIS_PRELOAD_DEFERRED`
otherwise), and a deferred load happens in the first request. `--external-gpu-lock` is for a complete bounded run started under `lockf`: the lock file's
recorded pid or process group must then belong to the service's process group.

## Current state, 13 November 2026

The mask decoder runs on Metal (release `20261113m`, installed and published 13 November). Every box of a request decodes together: the visual encoder,
pixel fusion and mask predictor run once per image and the alpha cascade runs as
query-batched command buffers, chunked only by a memory budget. The weights stay mmapped
behind one no-copy shared buffer; tensors whose payload offset is not 16-byte aligned get
one staged copy on first use. The BoxFourierEncoder stays on the host: its frequencies
reach 2^31, where one ulp of the argument changes `sinf` completely, so the released libm
result is reproduced exactly rather than a GPU transcendental.

Parity with the released CPU decoder, measured by `parity.mm` on the CPU release's own
training captures of the six comparison pictures (same taps, teacher states, boxes and
reference logits): the S/1 logits match with max absolute difference 6.1e-5 over all
1,048,576 pixels per picture, and the published uint8 alphas differ by at most 1 of 255.
Through the resident socket the matting and segmentation arms return the same boxes and
alphas as the installed CPU release on all twelve requests. `WEVIS_PARITY_QUERIES=4`
decodes each capture four times in one request; every query plane reproduces the CPU
decoder's own four-query result within 8e-5.

M5 Max, 48 GB, powermode 2, GPU lock lent (13 November,
`~/works/artifacts/imagineer/release-20261113/wevis-matte-comparison/summary.json`,
`metal_decoder` entries beside the 13 November CPU numbers):

| Decoder | ms per box |
| --- | --- |
| CPU Accelerate, 13 November, six pictures | 2,614 to 3,206 |
| Metal, same six pictures, same requests | 257 to 263 (first request in a process 355 to 494) |

Earlier receipts, 8 November 2026:
`~/works/artifacts/wevisone-vl/consolidation-20261108/`. M5 Max, 48 GB, macOS Low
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

Shared service without runtime hashing (63bb83c, receipts
`~/works/artifacts/wevisone-vl/wevis-switch-20261108/session1/`, same conditions): from process
start to the first reply took 2,079 ms cold (session open 41 ms, warm-up 744 ms, first request
runtime 286 ms), against 7,767 ms for the previous release, which spent 5,962 ms on weight
SHA-256 and paid about 0.5 s of first-touch work in its first request (runtime 820 ms). A restart
with a warm page cache answered in 1,369 ms. A new image then ran in 218 to 799 ms and a repeated
one in 64 to 193 ms; the client added 60 to 104 ms of socket and base64 for a 1.2 MB PNG.
`presence` and `box_likelihood` took 50 to 57 ms per forward and one `matte` 3,972 ms, of which
3,914 ms was the then-current CPU decoder (the Metal decoder measures 257 to 263 ms). A second producer on the socket exited 0, the idle exit removed the
socket, and all 32 cohort requests emitted the same ids as the previous published release. Request
transport no longer rescans the request for its newline (quadratic) and decodes base64 from UTF-8
bytes (53 ms to 1.2 ms on 2.6 MB).

Per-request GPU admission (fcac0d4, release `20261108c`, receipts
`~/works/artifacts/wevisone-vl/wevis-switch-20261108/lease-fix/`, powermode 2, 8 November). Inside
one `lockf` session the skill client found no producer, started it detached and was served `lent`
(load 1,867 ms; a repeated image 131 ms request wall). After that session ended and another lane
held the lock, unlocked clients were served `shared` with no wait, in 100 to 197 ms. With a partial
request left connected, two further requests completed; two concurrent requests ran one after the
other; SIGTERM joined a still-connected partial request in 0.17 s. Boxes and token ids for "the red
apple" on the FD361949 source matched the previous release.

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

Not measured: matte quality and the 4B model.

## Consumers

- Eugeny `native/WevisResidentClient.swift` reads `~/Models/wevisone-vl-2b-current/MANIFEST.json`,
  connects to the shared socket and starts the producer when none listens. `/v1/eugeny/ground`
  and SystemOne `backend: "wevis"` use it; the per-request process transport is deleted.
- Imagineer `MacAutoMaskService` uses the same socket and release. Settings installs the release
  from R2 and checks BLAKE3 once after the download.
- Both require the matched `id`, `model.release`, the echoed select, image size and dimensions,
  and the reply schema.

The one-shot llama.cpp producer (`native/wevisone_ground.cpp`, deleted in git history after
81152a8), the GGUF selection pack and its R2 objects are deleted. Parity references come from a separately built earlier commit or binary.
