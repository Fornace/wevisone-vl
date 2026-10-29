# Native WeVis text grounding producer

`wevisone-ground` is the native producer for one job: **image + free text -> the
referring box, in source-image pixels**. It is not a mask producer and it does not
touch the alpha/Mask2Alpha path; downstream sampling (SAM2 + Mask2Alpha) consumes
the box exactly as it consumes any other bbox.

The model is the released **WeVisOne-VL-2B** checkpoint (Qwen3-VL 2B text tower,
its vision tower and the three deepstack mergers), converted losslessly to GGUF
BF16 and executed by the installed llama.cpp runtime (`libllama` + `libmtmd`).
No stock Qwen weights, no Python inference, no new kernels, no mock path.

## Interface

```
wevisone-ground --image SOURCE --select TEXT --model-ref DIR [options]
```

One shot, one process, no daemon. Machine JSON on stdout, logs on stderr,
nonzero exit on any failure. `--cpu` forces CPU execution, `--gpu-layers N`
controls Metal offload, `--dry-run` prints the request without loading weights.

```json
{
  "schema": "wevisone-ground/v1",
  "ok": true,
  "request": {
    "task": "referring",
    "select": "the front paper label on the bottle",
    "image": {"path": "...", "width": 1024, "height": 1024, "sha256": "..."},
    "prompt": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n..."
  },
  "result": {
    "box": {
      "space": "source_image_pixels", "origin": "top_left", "format": "xyxy",
      "xyxy_px": [400.384, 437.248, 623.616, 780.288],
      "xyxy_px_int": [400, 437, 624, 780],
      "xyxy_norm": [0.391, 0.427, 0.609, 0.762],
      "bins_1000": [391, 427, 609, 762],
      "ref": "the front paper label on the bottle"
    },
    "boxes": [...], "points": [...],
    "response": "<ref>the front paper label on the bottle</ref><box><391><427><609><762></box>",
    "parse": {"method": "ref_shape", "n_boxes": 1, "n_points": 0,
              "stopped_on_eos": true, "budget_exhausted": false}
  },
  "model": {"model_id": "tencent/WeVisOne-VL-2B", "model_ref": "...", "architecture": "qwen3vl",
            "dtype": "bfloat16", "text_gguf": {"path": "...", "size_bytes": 4075786496, "sha256": "..."},
            "mmproj_gguf": {...}, "digests_verified": true,
            "digests": {"policy": "hashed",
                        "text": {"expected": "c7ec...", "actual": "c7ec...", "hashed": true, "matched": true},
                        "mmproj": {...}},
            "params": 2034787328, "seg_token_id": 152678},
  "config": {"generation_json": {"path": "...", "sha256": "..."},
             "native_json": {...}, "processor_config_json": {...}},
  "runtime": {"library": "llama.cpp", "version": "0.7.0", "pinned_version": "0.7.0",
              "commit": "620d2225cc436ab0b001e3200e590e3b286ef9ab", "build": 11669,
              "version_match": true, "gpu_layers": 999, "n_threads": 6, "n_ctx": 4096,
              "closure": {"manifest": "<ref>/lib/closure.json", "sha256": "...",
                          "files_verified": 11, "digest_ms": 10.4,
                          "backends": [{"name": "MTL", "path": "<ref>/bin/libggml-metal.so"}, ...]},
              "vision": {"source": "generation.json", "min_pixels": 16384, "max_pixels": 524288,
                         "image_min_tokens": 16, "image_max_tokens": 512, "image_tokens": 484,
                         "token_grid": [22, 22], "processed_px": [704, 704]}},
  "sampling": {"greedy": true, "source": "generation.json", "do_sample": false, "temperature": 0,
               "repetition_penalty": 1.05, "max_new_tokens": 64, "stop_token_ids": [151645, 151643]},
  "tokens": {"prompt": 523, "prompt_positions": 61, "generated": 15},
  "timing": {"total_ms": 80905.7, "model_load_ms": 348.9, "weights_digest_ms": 3237.9,
             "prefill_ms": 72824.8, "decode_ms": 2736.7}
}
```

Failure envelope (same stdout stream, nonzero exit):

```json
{"schema": "wevisone-ground/v1", "ok": false,
 "error": {"kind": "no_shape", "message": "...", "exit_code": 6}}
```

| exit | meaning |
| --- | --- |
| 0 | a box or point was decoded |
| 2 | usage error |
| 3 | image, model reference or weight file problem |
| 4 | runtime initialisation (load, context, mmproj, version pin) |
| 5 | tokenize, prefill or decode failure |
| 6 | the answer contained no usable coordinates |

The binary resolves its weights through `native.json` in the model reference

Most calls: `wevisone-ground --image SRC --select TEXT --model-ref ~/Models/wevisone-vl-2b-current`.
There is no shell interpolation, no stdout scraping, and no path baked into the
consumer: the consumer passes a model reference and receives one JSON object.

## What is pinned, and why

| Item | Value | Source |
| --- | --- | --- |
| system prompt | `You are a helpful assistant.` | released `engine.py` |
| referring prompt | `Locate the instances that match the following description: <phrase>.` | released `prompts.py` |
| turn layout | ChatML, image marker before the text, generation prompt appended | released `chat_template.jinja` |
| decoding | greedy, `temperature 0`, repetition penalty `1.05` over seen ids | `generation.json` |
| vision budget | `min_pixels 16384`, `max_pixels 524288` -> 16..512 image tokens | `generation.json` |
| stop tokens | `151645` `<\|im_end\|>`, `151643` `<\|endoftext\|>` | `native.json` `decode` (`generation_config.json` eos ids) |
| decode budget | `max_new_tokens 64` | `native.json` `decode` |
| patch / merge | `16` / `2` | `native.json` `processor`, checked against `processor_config.json` |
| token ids | `<|image_pad|>` 151655, `<OBJ>` 152678 | `native.json` `tokenizer`, checked against the loaded GGUF vocab |
| coordinate space | bins `0..1000` of the image the model saw, `bin/1000*dim` | released `parser.py` |
| answer grammar | `<ref>label</ref><box><x1><y1><x2><y2>,...</box>` | released `parser.py` |
| runtime | llama.cpp `0.7.0`, build 11669, commit `620d2225c` | installed runtime, packaged in the reference closure |

Run settings are read from the released `generation.json` in the reference, not
from a private copy. `temperature`, `do_sample`, `repetition_penalty`, `min_pixels`
and `max_pixels` must be present there; a missing key, `do_sample true`, a pixel
budget that is not a whole number of 1024-pixel image tokens, or a value that
contradicts a legacy `native.json` copy fails with `config_missing`,
`config_unsupported` or `config_conflict` instead of being reinterpreted.

The repetition penalty is applied exactly like `transformers.RepetitionPenaltyLogitsProcessor`
(`score < 0 ? score * p : score / p`) over every id present in prompt + generated
tokens, which is what the released full-sequence `model.generate(...,
repetition_penalty=1.05, do_sample=False)` does.

`--task referring` is the default. `detection`, `ocr_grounding`, `point` and
`freeform` reuse the same released prompt family. `matting` and `segmentation`
are rejected: they need the alpha decoder, which is not this producer.

## Build

```sh
cmake -S native -B <build-dir> -DCMAKE_PREFIX_PATH="$(brew --prefix llama.cpp)"
cmake --build <build-dir> -j
native/package_runtime_closure.sh --ref ~/Models/wevisone-vl-2b-current \
    --binary <build-dir>/wevisone-ground
```

`libllama`, `libmtmd` and `libggml` come from the installed runtime at build time.
The committed CMake discovers them through `CMAKE_PREFIX_PATH`, `LLAMA_RUNTIME_ROOT`
or the Homebrew prefix; no absolute machine path is written into the source. The
built binary is installed into the model reference (`bin/wevisone-ground`) so the
reference, not the app, owns the executable.

## Runtime closure

`package_runtime_closure.sh` turns the build-time runtime into a self-contained
closure inside the reference, so the producer never resolves a Homebrew path at
run time:

```
<ref>/bin/wevisone-ground              @rpath/lib{,mtmd,llama,ggml,ggml-base}
<ref>/bin/libggml-{metal,blas,cpu-apple_m1,cpu-apple_m2_m3,cpu-apple_m4}.so
<ref>/lib/libmtmd.0.dylib              @rpath/libllama.0.dylib
<ref>/lib/libllama.0.dylib             @rpath/libggml{,-base}.0.dylib
<ref>/lib/libggml.0.dylib              @rpath/libggml-base.0.dylib
<ref>/lib/libggml-base.0.dylib         @rpath/libomp.dylib
<ref>/lib/libomp.dylib                 OpenMP runtimes (libomp)
<ref>/lib/closure.json                 digests, install names, relocations
<ref>/lib/licenses/                    ggml MIT, llama.cpp MIT, libomp Apache-2.0
```

Every dependent image carries `@loader_path/../lib` (producer and plugins) or
`@loader_path` (libraries); the plugins live next to the producer binary because
that is the directory ggml's backend registry searches. The script also retargets
the `GGML_BACKEND_DIR` literal compiled into `libggml` from the Homebrew cellar
path to `/nonexistent/wevis-ggml-backend`, so a backend can only come from the
packaged `bin/` on any machine, and re-signs every rewritten Mach-O file ad-hoc.

At run time the producer hashes every file in `lib/closure.json`, checks that
`libllama`, `libmtmd`, `libggml` and `libggml-base` were actually loaded from the
reference, and checks each ggml backend path reported by the loader. A closure
hash, a mislocated image or a plugin outside `bin/` fails with `runtime_closure`
before any weights are decoded. The Metal shader library is embedded in
`libggml-metal.so`; there is no separate `.metallib` to ship.

## Conversion (offline, one time)

```sh
python3 convert_hf_to_gguf.py ~/Models/wevisone-vl-2b-current \
    --outtype bf16 --outfile <bulk>/gguf/wevisone-vl-2b-bf16.gguf
python3 convert_hf_to_gguf.py ~/Models/wevisone-vl-2b-current --mmproj \
    --outtype bf16 --outfile <bulk>/gguf/mmproj-wevisone-vl-2b-bf16.gguf
```

The converter is llama.cpp `convert_hf_to_gguf.py` at commit `620d2225c`, the same
commit as the installed runtime. Inference is never performed in Python. The text
GGUF is 4075786496 bytes, the mmproj 822540928; both digests are recorded in the
reference's `native.json`. The original safetensors checkpoint is untouched.

Conversion preserves what the release needs: `qwen3vl` architecture with
`n_deepstack_layers 3`, mRoPE sections `[24, 20, 20, 0]`, `rope_theta 5000000`,
image mean/std `0.5`, patch `16`, spatial merge `2`, and the extended vocabulary
including `<OBJ>` (152678) and the 1000 coordinate bins.

## Model reference

`native.json` (schema `wevis.native.grounding/v2`) lives in the model reference
directory (`~/Models/wevisone-vl-2b-current`) and carries only the producer
contract: weights and their digests, the runtime pin and closure manifest, the
prompt family, the decode budget and stop ids, the processor patch/merge sizes and
the tokenizer ids and token texts. It also carries a `producer` entry naming the
installed binary. Run settings are not duplicated there: they come from the
released `generation.json` in the same directory. A legacy `generation`/`vision`
block in `native.json` is compared against `generation.json` and any difference
aborts with `config_conflict`.

Both GGUF files are hashed on every run by default and the output reports
`digests.policy`, each expected and actual digest, and `digests_verified` only
when both matched. `--no-verify-digests` skips the read and the output then says
`"policy": "skipped"` with `digests_verified: false`; the producer never claims
verification it did not perform. Hashing the 4.9 GB pair costs about 3.2 s on this
machine and is reported as `timing.weights_digest_ms`.

## Verification performed

With the released image `.../r15/src/label.png` (1024x1024), selector
`the front paper label on the bottle`, CPU only:

* prompt, token ids and image token count match the HF processor exactly:
  chat template text identical, `input_ids` length 523, 484 `<|image_pad|>` tokens,
  `image_grid_thw [1, 44, 44]` -> 22x22 merged grid, 704x704 resize under
  `max_pixels 524288` (the runtime logged the same 22x22 grid and 704x704 encode);
* answer `<ref>the front paper label on the bottle</ref><box><391><427><609><762></box>`,
  parsed to `[400, 437, 624, 780]` source pixels, identical on a repeat run;
* an independent vision check of the same image places the front paper label at
  `389, 425, 609, 763`, i.e. within about 15 px of the native box.

The same request through the packaged closure, run from a copy of the reference at
a different path with an empty environment (`env -i`), produced the identical box
`[400.384, 437.248, 623.616, 780.288]`, `digests_verified: true` with both GGUF
digests hashed and matched, `files_verified: 11` closure files, and backends
loaded from the copy's own `bin/` (`libggml-blas.so`, `libggml-metal.so`,
`libggml-cpu-apple_m4.so`). Failure paths were exercised on the real reference:
a tampered closure file, a missing closure manifest, a conflicting legacy
`native.json` value, `do_sample true`, an unaligned pixel budget and a declared
token text that disagrees with the loaded GGUF each abort with their documented
kind and a nonzero exit.

Not measured here: Metal execution. The CPU runs above are correctness checks, not
latency measurements, and they ran on a machine busy with another job. The closure
verification adds about 10 ms for the runtime files and about 3.2 s for the GGUF
pair; both are reported in the output.

## Differences worth knowing

* llama.cpp interpolates the learned vision position embedding with bilinear
  `align_corners=true`, which is what HF Qwen3-VL 3.x sets
  (`interpolation_align_corners = True`); the interpolation kernels are different
  implementations, so values are close but not bit-identical.
* CPU execution computes in f32 over bf16 weights; Metal executes bf16 matmuls.
  Argmax can differ on near-ties only.
* llama.cpp flags the base-vocabulary token `</s>` (128247) as a control token.
  It is not an EOG for this checkpoint and never appears in generated answers.
