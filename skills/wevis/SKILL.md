---
name: wevis
description: "Find things in a picture on Apple Silicon with WeVisOne-VL-2B: referring and detection boxes, points, counting, OCR and OCR grounding, visual prompts, a presence probability, choosing or scoring candidate boxes, and alpha mattes from the WeVis mask decoder. One shared resident producer per user serves Imagineer, Eugeny and agents over a local socket."
universal: true
runtimes: [claude-code, opencode, pi.dev, cursor, manual]
metadata:
  tags: [vision, grounding, segmentation, matting, ocr, apple-silicon, metal]
---

# WeVis

`wevisone-resident` runs tencent/WeVisOne-VL-2B on Metal 4, the mask decoder included. One process per user keeps the weights and a per-image cache, and answers newline-delimited
JSON on `~/Library/Application Support/WeVis/resident.sock`. Imagineer's text selection and
Eugeny's `/v1/eugeny/ground` and SystemOne `wevis` backend use this same process.

Source: `github.com/Fornace/wevisone-vl` (`native/resident`). Installed release:
`~/Models/wevisone-vl-2b-current` -> `wevisone-vl-2b-resident-20261108c` (CPU decoder); the
Metal-decoder release is staged beside it at `~/Models/wevisone-vl-2b-resident-20261113m`.

## Install

```
~/works/repos/fornace-models/install.sh wevisone-vl-2b
```

It downloads the 7 release files (4,934,611,390 bytes) from R2 `fornace-models/wevisone-vl-2b-resident-20261108c/`,
checks each file's BLAKE3 against `MANIFEST.json` once after the transfer, links
`~/Models/wevisone-vl-2b-current`, and stops a running producer of an older release. Nothing
hashes at runtime: the producer admits the release by the byte sizes in `MANIFEST.json`.

## Start or connect

Connect to the socket. If nothing is listening, start the producer detached and retry the
connect for up to 30 s:

```
R=~/Models/wevisone-vl-2b-current
$R/bin/wevisone-resident --release $R          # optional: --socket PATH --idle-seconds=N
```

`scripts/wevis.py` does both and prints the reply:

```
scripts/wevis.py photo.png --select "the red apple"
scripts/wevis.py photo.png --select "the red apple" --primitive presence
scripts/wevis.py photo.png --select "the red apple" --primitive matte --box 120,80,640,560 --alpha-out apple.png
```

- A second producer on the same socket exits 0 (`WEVIS_ALREADY_SERVING`).
- The producer exits after 900 idle seconds and unloads on memory pressure. The next request
  reloads it.
- Requests execute one at a time. A request takes `/tmp/fornace-gpu.lock` when it is free,
  runs under it when the lock file's first line is the pid or process group of the client
  or an ancestor (a timed run), and otherwise runs without it while at least 40 percent of
  memory is free. `timing.gpu_lease` reports `held`, `lent` or `shared`.
- Never kill the shared producer from a client. To cancel a request, call `shutdown(SHUT_WR)`
  after writing it and read the `cancelled` reply.

The full request and reply fields are in [docs/protocol.md](docs/protocol.md).

## Settings

- Use the card settings in the release's `generation.json`: greedy decoding, repetition
  penalty 1.05 including coordinate tokens, 16,384 to 524,288 pixels, 4,096-token decode
  budget. Overrides (`max_pixels`, `max_new_tokens`, `exempt_coord_penalty`) are echoed in
  the reply and are not defaults.
- Presence: treat `p_present > 0.5` as present. On 24 owner images (12 present, 12 absent),
  present scored 0.941 to 1.000 and absent at most 0.0055. Twenty-four images cannot show the
  error rate near the threshold.
- `box_likelihood` choice probabilities are normalized over the supplied candidates only.
  `box_score` mass shares are not likelihoods.

## Measured

Metal decoder, M5 Max 48 GB, powermode 2, GPU lock lent, 13 November
(`~/works/artifacts/imagineer/release-20261113/wevis-matte-comparison/summary.json`):
same boxes as the CPU release on all six pictures, alphas within 1 of 255 per pixel,
257 to 263 ms per box (the CPU decoder of the installed release takes 2,614 to 3,206).

CPU-era figures, M5 Max 48 GB, Low Power Mode on AC (`pmset powermode 1`), GPU lock held,
8 November 2026 (`~/works/artifacts/wevisone-vl/wevis-switch-20261108/`):

| | ms |
| --- | --- |
| Process start to first reply, cold | 2,079 (load 785: open 41, warm-up 744) |
| Same, previous release that hashed its weights | 7,767 (SHA-256 5,962) |
| Restart with a warm page cache, to first reply | 1,369 |
| Referring, new image (runtime) | 218 to 799; once 2,342 when decoding the PNG took 1.3 s |
| Referring, repeated image (runtime) | 64 to 193 |
| `presence` / `box_likelihood` (4 candidates), one forward | 50 to 57 |
| `matte`, one box (CPU decoder, 8 November release) | 3,972 |
| `matte`/`segmentation` decoder, Metal (13 November) | 257 to 263 per box; several boxes decode in one request |

The socket, base64 and JSON added 60 to 104 ms at the client for a 1.2 MB PNG. Over 32 cohort
requests the ids were token-identical to the previous published release.
