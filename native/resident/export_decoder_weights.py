#!/usr/bin/env python3
"""Losslessly export WeVisOne-VL mask_decoder.pt (296 FP32 tensors) to safetensors."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import torch

EXPECTED_SOURCE_SHA256 = "5d42d641f5c493e1d3f48869d36f9d74ac2ba2fbd5146db8de513f19084a469f"
EXPECTED_TENSORS = 296
EXPECTED_PARAMS = 9511460


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(64 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_safetensors(source: Path, target: Path) -> dict:
    actual_sha = sha256_file(source)
    if actual_sha != EXPECTED_SOURCE_SHA256:
        raise ValueError(
            f"source mask_decoder.pt sha256 {actual_sha} != expected {EXPECTED_SOURCE_SHA256}"
        )
    payload = torch.load(source, map_location="cpu", weights_only=True)
    state = payload.get("state_dict")
    if not isinstance(state, dict) or len(state) != EXPECTED_TENSORS:
        raise ValueError(f"expected {EXPECTED_TENSORS} tensors, got {len(state) if isinstance(state, dict) else None}")
    total_params = sum(int(t.numel()) for t in state.values())
    if total_params != EXPECTED_PARAMS:
        raise ValueError(f"expected {EXPECTED_PARAMS} params, got {total_params}")

    if payload.get("seg_token_id") != 152678 or payload.get("spatial_merge_size") != 2:
        raise ValueError("released decoder token or spatial merge identity differs")
    if any(t.dtype != torch.float32 for t in state.values()):
        raise ValueError("released decoder tensors must already be FP32")
    keys = sorted(state.keys())
    header: dict = {
        "__metadata__": {
            "format": "wevisone_mask_decoder",
            "architecture_version": "wevisone_vl_v1",
            "source_sha256": actual_sha,
            "seg_token_id": str(payload.get("seg_token_id", 152678)),
            "spatial_merge_size": str(payload.get("spatial_merge_size", 2)),
            "tensor_count": str(EXPECTED_TENSORS),
            "parameter_count": str(EXPECTED_PARAMS),
        }
    }
    blobs = []
    offset = 0
    for key in keys:
        t = state[key].detach().cpu().contiguous()
        raw = t.numpy().tobytes()
        header[key] = {
            "dtype": "F32",
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for raw in blobs:
            f.write(raw)

    # Verify byte-for-byte readback
    with target.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        read_hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len
        for key, raw in zip(keys, blobs):
            entry = read_hdr[key]
            f.seek(data_base + entry["data_offsets"][0])
            read_bytes = f.read(entry["data_offsets"][1] - entry["data_offsets"][0])
            if read_bytes != raw:
                raise RuntimeError(f"readback mismatch for tensor {key}")

    out_sha = sha256_file(target)
    return {
        "source_path": str(source),
        "source_sha256": actual_sha,
        "target_path": str(target),
        "target_sha256": out_sha,
        "target_bytes": target.stat().st_size,
        "tensor_count": EXPECTED_TENSORS,
        "parameter_count": EXPECTED_PARAMS,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    receipt = export_safetensors(args.source.expanduser(), args.out.expanduser())
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
