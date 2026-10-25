"""Low-overhead Qwen3-VL prefill, greedy decode and reusable image prefixes.

``engine.py`` pays the vision tower and the image-token prefill again for every
task it runs on the same picture, then teacher-forces the produced answer a
second time just to read the final hidden state at ``<OBJ>``.  This module
removes both costs on the real inference path:

* :func:`encode_image_prefix` runs the vision tower and the image-token prefill
  once per image and keeps the resulting past-key-values together with the four
  pre-merger ViT feature maps and the decoder RGB canvas in an
  :class:`ImagePrefixEntry`.  The system prompt plus the vision tokens are
  byte-identical for every released task prompt, so a task that starts from the
  cached prefix is decoding exactly the sequence a fresh prefill would produce.
* :func:`fast_greedy_generate` decodes greedily and hooks only the last
  language-model decoder layer, keeping the hidden state at the ``<OBJ>``
  position while the token is produced.  In autoregressive decoding the hidden
  state *at* an emitted token is the one written by the step that receives that
  token as input, which is what the teacher-forced path reads as well.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from transformers.cache_utils import DynamicCache

from .feature_bridge import (
    VisualFeatureCapture,
    assert_cnn_rgb,
    per_sample_premerge_feature_maps,
    premerge_grid_hw,
)

SYSTEM_PROMPT = "You are a helpful assistant."
SEG_TOKEN = "<OBJ>"
VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"
IM_END_TOKEN = "<|im_end|>"
ENDOFTEXT_TOKEN = "<|endoftext|>"

DEFAULT_FEATURE_LAYERS: Tuple[int, ...] = (5, 11, 17, 23)
DEFAULT_CNN_SIZE = 1024

_PREFILL_INPUT_KEYS = (
    "input_ids",
    "attention_mask",
    "mm_token_type_ids",
    "pixel_values",
    "image_grid_thw",
)


# --------------------------------------------------------------------------- #
# PIL -> decoder canvas
# --------------------------------------------------------------------------- #


def fast_cnn_rgb(
    image: Image.Image,
    cnn_size: int,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Decoder RGB canvas ``[1, 3, cnn_size, cnn_size]`` without a float CPU copy.

    The resize happens on the PIL image, the RGB bytes travel to ``device`` as
    ``uint8`` and the ``/255`` rescale happens there in the target dtype.  This
    avoids materialising a float32 HWC array on the host and then copying it to
    the device, which is what the naive ``numpy / 255 -> from_numpy -> to()``
    path does for a 3 MiB canvas.
    """
    if not isinstance(image, Image.Image):
        raise TypeError(f"fast_cnn_rgb expects a PIL image, got {type(image).__name__}")
    size = int(cnn_size)
    if size <= 0:
        raise ValueError(f"cnn_size must be positive, got {cnn_size}")
    target_device = torch.device("cpu") if device is None else torch.device(device)
    target_dtype = torch.float32 if dtype is None else dtype
    if not target_dtype.is_floating_point:
        raise TypeError(f"cnn canvas dtype must be floating point, got {target_dtype}")

    resized = image.convert("RGB").resize((size, size), resample=Image.Resampling.BICUBIC)
    # np.array makes a writable host copy, so torch.from_numpy does not warn
    # about a read-only buffer and never aliases the PIL allocation.
    rgb = np.array(resized, dtype=np.uint8)
    canvas = torch.from_numpy(rgb).to(device=target_device, non_blocking=True)
    canvas = canvas.permute(2, 0, 1).unsqueeze(0).contiguous()
    return canvas.to(dtype=target_dtype).div_(255.0)


# --------------------------------------------------------------------------- #
# Model introspection helpers
# --------------------------------------------------------------------------- #


def _model_device_dtype(model: Any) -> Tuple[torch.device, torch.dtype]:
    embeddings = model.get_input_embeddings()
    if embeddings is None:
        raise RuntimeError("model exposes no input embeddings, cannot infer device/dtype")
    weight = embeddings.weight
    if not weight.dtype.is_floating_point:
        raise RuntimeError(
            f"embedding dtype {weight.dtype} is not floating point; "
            "fast_vlm needs a floating point backbone"
        )
    return weight.device, weight.dtype


def _text_config(model: Any) -> Any:
    return getattr(model.config, "text_config", model.config)


def _lm_decoder_layers(model: Any) -> torch.nn.ModuleList:
    """Locate the language-model decoder layer list for the last-layer hook."""
    candidates = []
    base = getattr(model, "model", model)
    candidates.append(getattr(getattr(base, "language_model", None), "layers", None))
    candidates.append(getattr(base, "layers", None))
    inner = getattr(base, "model", None)
    if inner is not None:
        candidates.append(getattr(getattr(inner, "language_model", None), "layers", None))
        candidates.append(getattr(inner, "layers", None))
    for layers in candidates:
        if layers is not None and len(layers) > 0:
            return layers
    raise RuntimeError("cannot locate the language model decoder layers")


def _model_rope_deltas(model: Any) -> torch.Tensor:
    """Snapshot the M-RoPE delta the model cached during the last prefill."""
    base = getattr(model, "model", None)
    value = getattr(base, "rope_deltas", None) if base is not None else None
    if value is None:
        value = getattr(model, "rope_deltas", None)
    if value is None:
        raise RuntimeError(
            "model has no rope_deltas; the multimodal prefill did not run or the "
            "architecture is not Qwen3-VL"
        )
    if not isinstance(value, torch.Tensor):
        raise RuntimeError(f"unexpected rope_deltas type {type(value).__name__}")
    return value.detach().clone()


def _set_model_rope_deltas(model: Any, rope_deltas: torch.Tensor) -> None:
    """Restore the prefill M-RoPE delta so cached-prefix decoding stays positioned."""
    if not isinstance(rope_deltas, torch.Tensor):
        raise TypeError(f"rope_deltas must be a tensor, got {type(rope_deltas).__name__}")
    targets = []
    base = getattr(model, "model", None)
    if base is not None and hasattr(base, "rope_deltas"):
        targets.append(base)
    if hasattr(model, "rope_deltas"):
        targets.append(model)
    if not targets:
        raise RuntimeError("model exposes no rope_deltas attribute to restore")
    for target in targets:
        target.rope_deltas = rope_deltas.clone()


def _sync(device: torch.device) -> None:
    """Wait for queued work so the reported prefill/decode times are real."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _token_id(tokenizer: Any, token: str, *, require: bool = True) -> Optional[int]:
    token_id = int(tokenizer.convert_tokens_to_ids(token))
    unk = getattr(tokenizer, "unk_token_id", None)
    if token_id < 0 or (unk is not None and token_id == int(unk)):
        if require:
            raise RuntimeError(f"tokenizer does not know the special token {token!r}")
        return None
    return token_id


# --------------------------------------------------------------------------- #
# Image prefix entry and cache
# --------------------------------------------------------------------------- #


@dataclass
class ImagePrefixEntry:
    """Vision tower output plus the image-token KV state for one image.

    ``prefix_input_ids`` is the system prompt and the image turn truncated right
    after ``<|vision_end|>``; it is identical for every task prompt asked about
    the same image.  ``prefix_key_values`` holds the matching per-layer
    ``(keys, values)`` snapshots taken from a single ``use_cache=True`` prefill.
    """

    image_key: str
    prefix_len: int
    prefix_input_ids: torch.Tensor
    prefix_key_values: List[Tuple[torch.Tensor, torch.Tensor]]
    rope_deltas: torch.Tensor
    visual_maps: List[torch.Tensor]
    grid_hw: Tuple[int, int]
    cnn_image: torch.Tensor
    feature_layers: Tuple[int, ...] = DEFAULT_FEATURE_LAYERS
    device: torch.device = torch.device("cpu")
    dtype: torch.dtype = torch.float32
    encode_s: float = 0.0

    def __post_init__(self) -> None:
        if self.prefix_input_ids.dim() != 2 or self.prefix_input_ids.shape[0] != 1:
            raise ValueError(
                "prefix_input_ids must be [1, prefix_len], got "
                f"{tuple(self.prefix_input_ids.shape)}"
            )
        if int(self.prefix_input_ids.shape[1]) != int(self.prefix_len):
            raise ValueError(
                f"prefix_len={self.prefix_len} does not match prefix_input_ids "
                f"length {int(self.prefix_input_ids.shape[1])}"
            )
        if not self.prefix_key_values:
            raise ValueError("prefix_key_values is empty")
        for layer_idx, (keys, values) in enumerate(self.prefix_key_values):
            if keys.dim() != 4 or values.shape != keys.shape:
                raise ValueError(
                    f"layer {layer_idx}: expected matching [B, H, L, D] keys/values, "
                    f"got {tuple(keys.shape)} / {tuple(values.shape)}"
                )
            if int(keys.shape[2]) != int(self.prefix_len):
                raise ValueError(
                    f"layer {layer_idx}: cached length {int(keys.shape[2])} != "
                    f"prefix_len {int(self.prefix_len)}"
                )
        if self.rope_deltas.numel() != 1:
            raise ValueError(
                f"rope_deltas must hold one value per sample, got {tuple(self.rope_deltas.shape)}"
            )
        if len(self.visual_maps) != len(self.feature_layers):
            raise ValueError(
                f"expected {len(self.feature_layers)} visual maps, got {len(self.visual_maps)}"
            )
        if self.cnn_image.dim() != 4 or int(self.cnn_image.shape[0]) != 1:
            raise ValueError(
                f"cnn_image must be [1, 3, S, S], got {tuple(self.cnn_image.shape)}"
            )
        grid_hw = (int(self.grid_hw[0]), int(self.grid_hw[1]))
        if grid_hw[0] <= 0 or grid_hw[1] <= 0:
            raise ValueError(f"invalid pre-merge grid {grid_hw}")
        for level, feature in enumerate(self.visual_maps):
            if feature.dim() != 4 or int(feature.shape[0]) != 1:
                raise ValueError(
                    f"visual map {level} must be [1, C, H, W], got {tuple(feature.shape)}"
                )
            if (int(feature.shape[-2]), int(feature.shape[-1])) != grid_hw:
                raise ValueError(
                    f"visual map {level} HW {(int(feature.shape[-2]), int(feature.shape[-1]))} "
                    f"!= grid {grid_hw}"
                )

    @property
    def num_layers(self) -> int:
        return len(self.prefix_key_values)

    def kv_nbytes(self) -> int:
        """Bytes held by the cached keys and values."""
        return sum(
            keys.numel() * keys.element_size() + values.numel() * values.element_size()
            for keys, values in self.prefix_key_values
        )

    def kv_shape(self) -> Tuple[int, int, int]:
        """``(layers, batch * kv_heads, prefix_len)`` of the cached state."""
        keys = self.prefix_key_values[0][0]
        return (self.num_layers, int(keys.shape[1]), int(keys.shape[2]))


def image_key(image: Image.Image) -> str:
    """Content digest of the RGB pixels, stable across re-encodes of one picture."""
    if not isinstance(image, Image.Image):
        raise TypeError(f"image_key expects a PIL image, got {type(image).__name__}")
    rgb = image.convert("RGB")
    digest = hashlib.blake2b(rgb.tobytes(), digest_size=16)
    digest.update(f"{rgb.width}x{rgb.height}".encode("ascii"))
    return digest.hexdigest()


def _snapshot_cache(cache: Any) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Detached copies of every layer's keys and values in a ``DynamicCache``."""
    layers = getattr(cache, "layers", None)
    if layers is None:
        raise RuntimeError(
            f"expected a transformers DynamicCache with per-layer state, got {type(cache).__name__}"
        )
    snapshot: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx, layer in enumerate(layers):
        keys, values = getattr(layer, "keys", None), getattr(layer, "values", None)
        if keys is None or values is None:
            raise RuntimeError(f"cache layer {layer_idx} holds no key/value state")
        snapshot.append((keys.detach().clone(), values.detach().clone()))
    if not snapshot:
        raise RuntimeError("prefill produced an empty key/value cache")
    return snapshot


def _slice_optional(tensor: Optional[torch.Tensor], length: int) -> Optional[torch.Tensor]:
    if tensor is None:
        return None
    return tensor[:, :length]


def encode_image_prefix(
    model: Any,
    processor: Any,
    image: Image.Image,
    feature_layers: Sequence[int] = DEFAULT_FEATURE_LAYERS,
    *,
    cnn_size: int = DEFAULT_CNN_SIZE,
    image_key_override: Optional[str] = None,
) -> ImagePrefixEntry:
    """Run the vision tower and the image-token prefill once for one image.

    Returns everything a task needs to decode from this image without touching
    the vision tower again: the pre-merge ViT maps used by the alpha decoder,
    the decoder RGB canvas, the M-RoPE delta, and a snapshot of the key/value
    state of the tokens up to and including ``<|vision_end|>``.
    """
    if not isinstance(image, Image.Image):
        raise TypeError(f"encode_image_prefix expects a PIL image, got {type(image).__name__}")
    device, dtype = _model_device_dtype(model)
    tokenizer = processor.tokenizer
    vision_end_id = _token_id(tokenizer, VISION_END_TOKEN)
    started = time.perf_counter()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image", "image": image}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    inputs = {
        name: tensor.to(device=device, non_blocking=True) if torch.is_tensor(tensor) else tensor
        for name, tensor in inputs.items()
    }
    input_ids = inputs["input_ids"]
    if input_ids.dim() != 2 or int(input_ids.shape[0]) != 1:
        raise ValueError(f"expected a single unpadded prompt, got {tuple(input_ids.shape)}")
    vision_end_positions = (input_ids[0] == int(vision_end_id)).nonzero(as_tuple=False).flatten()
    if int(vision_end_positions.numel()) != 1:
        raise RuntimeError(
            "expected exactly one <|vision_end|> in the image turn, found "
            f"{int(vision_end_positions.numel())}"
        )
    prefix_len = int(vision_end_positions[0]) + 1
    prefix_input_ids = input_ids[:, :prefix_len].contiguous()

    grid_thw = inputs.get("image_grid_thw")
    if grid_thw is None:
        raise RuntimeError("processor returned no image_grid_thw for the image prefix")
    if int(grid_thw.shape[0]) != 1:
        raise RuntimeError(
            f"image prefix cache handles exactly one image, processor returned {int(grid_thw.shape[0])}"
        )
    spatial_merge_size = int(model.config.vision_config.spatial_merge_size)

    with torch.inference_mode():
        with VisualFeatureCapture(model, feature_layers=feature_layers) as capture:
            output = model(
                input_ids=prefix_input_ids,
                attention_mask=inputs["attention_mask"][:, :prefix_len],
                mm_token_type_ids=_slice_optional(inputs.get("mm_token_type_ids"), prefix_len),
                pixel_values=inputs.get("pixel_values"),
                image_grid_thw=grid_thw,
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
            )
        if output.past_key_values is None:
            raise RuntimeError("prefill with use_cache=True returned no key/value cache")
        snapshot = _snapshot_cache(output.past_key_values)
        rope_deltas = _model_rope_deltas(model)
        premerge = per_sample_premerge_feature_maps(
            capture.premerge_features,
            feature_layers,
            grid_thw,
            spatial_merge_size,
        )[0]
        visual_maps = [feature.to(device=device, dtype=dtype) for feature in premerge]
        grid_hw = premerge_grid_hw(grid_thw)[0]
        cnn_image = assert_cnn_rgb(fast_cnn_rgb(image, cnn_size, device, dtype), cnn_size)

    return ImagePrefixEntry(
        image_key=str(image_key_override or image_key(image)),
        prefix_len=prefix_len,
        prefix_input_ids=prefix_input_ids,
        prefix_key_values=snapshot,
        rope_deltas=rope_deltas,
        visual_maps=visual_maps,
        grid_hw=grid_hw,
        cnn_image=cnn_image,
        feature_layers=tuple(int(x) for x in feature_layers),
        device=device,
        dtype=dtype,
        encode_s=time.perf_counter() - started,
    )


def clone_prefix_kv(entry: ImagePrefixEntry, model: Any) -> DynamicCache:
    """Fresh ``DynamicCache`` holding only a copy of ``entry.prefix_key_values``.

    The keys and values are cloned so decoding appends into a private cache and
    the entry stays reusable for the next task on the same image.  The entry's
    M-RoPE delta is restored on the model, which is what positions the suffix
    tokens after the image exactly as a fresh full-prompt prefill would.
    """
    device, dtype = _model_device_dtype(model)
    if torch.device(entry.device) != device:
        raise RuntimeError(
            f"prefix entry lives on {entry.device} but the model runs on {device}; "
            "re-encode the prefix on the model device"
        )
    if entry.dtype != dtype:
        raise RuntimeError(
            f"prefix entry holds {entry.dtype} state but the model runs in {dtype}; "
            "re-encode the prefix in the model dtype"
        )
    text_config = _text_config(model)
    expected_layers = int(getattr(text_config, "num_hidden_layers", entry.num_layers))
    if entry.num_layers != expected_layers:
        raise RuntimeError(
            f"prefix entry cached {entry.num_layers} layers but the model has {expected_layers}"
        )
    cache = DynamicCache(config=text_config)
    for layer_idx, (keys, values) in enumerate(entry.prefix_key_values):
        if keys.device != device or values.device != device:
            raise RuntimeError(
                f"layer {layer_idx} cache tensors live on {keys.device}/{values.device}, "
                f"model runs on {device}"
            )
        cache.update(keys.clone(), values.clone(), layer_idx)
    _set_model_rope_deltas(model, entry.rope_deltas)
    return cache


class ImagePrefixCache:
    """Bounded store of image prefixes, keyed by image content.

    Five tasks asked about one picture pay for the vision tower once.  Entries
    are detached tensors, so a cache never keeps an autograd graph or a
    generation-owned cache alive.
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        capacity: int = 4,
        feature_layers: Sequence[int] = DEFAULT_FEATURE_LAYERS,
        cnn_size: int = DEFAULT_CNN_SIZE,
    ) -> None:
        if int(capacity) <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.model = model
        self.processor = processor
        self.capacity = int(capacity)
        self.feature_layers = tuple(int(x) for x in feature_layers)
        self.cnn_size = int(cnn_size)
        self._entries: "OrderedDict[str, ImagePrefixEntry]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, image: Image.Image) -> bool:
        return image_key(image) in self._entries

    @property
    def image_keys(self) -> List[str]:
        return list(self._entries.keys())

    def get(self, image: Image.Image) -> Optional[ImagePrefixEntry]:
        key = image_key(image)
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry

    def put(self, image: Image.Image, entry: ImagePrefixEntry) -> ImagePrefixEntry:
        key = image_key(image)
        if entry.image_key != key:
            raise ValueError(
                f"prefix entry was encoded for image {entry.image_key}, not {key}"
            )
        self._entries[key] = entry
        self._entries.move_to_end(key)
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
        return entry

    def encode(self, image: Image.Image) -> ImagePrefixEntry:
        """Return the cached prefix for ``image``, encoding and storing it if absent."""
        entry = self.get(image)
        if entry is not None:
            return entry
        entry = encode_image_prefix(
            self.model,
            self.processor,
            image,
            self.feature_layers,
            cnn_size=self.cnn_size,
        )
        return self.put(image, entry)

    def discard(self, image: Image.Image) -> bool:
        key = image_key(image)
        return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        self._entries.clear()


def build_suffix_input_ids(
    processor: Any,
    image: Image.Image,
    prefix: ImagePrefixEntry,
    prompt: str,
    *,
    add_generation_prompt: bool = True,
) -> torch.Tensor:
    """Tokens that follow the cached prefix for one task prompt (text-only fast path)."""
    del image
    tail = "<|im_end|>\n<|im_start|>assistant\n" if add_generation_prompt else "<|im_end|>\n"
    suffix_text = f"{prompt}{tail}"
    encoded = processor.tokenizer(
        suffix_text,
        add_special_tokens=False,
        return_tensors="pt",
    )
    suffix_ids = encoded["input_ids"]
    if suffix_ids.dim() == 1:
        suffix_ids = suffix_ids.unsqueeze(0)
    if int(suffix_ids.shape[1]) <= 0:
        raise RuntimeError("tokenized suffix_input_ids is empty")
    return suffix_ids.to(device=prefix.prefix_input_ids.device, dtype=torch.long).contiguous()


# --------------------------------------------------------------------------- #
# Decode helpers
# --------------------------------------------------------------------------- #


class LastLayerStepHook:
    """Capture ``output[:, -1:, :]`` of the last LM layer for selected input tokens.

    Only the last position is read, and only on steps whose input token is the
    watched id, so no full-sequence hidden state is materialised on any step.
    """

    def __init__(self, model: Any, watched_token_id: int) -> None:
        self.layer = _lm_decoder_layers(model)[-1]
        self.watched_token_id = int(watched_token_id)
        self.captures: List[torch.Tensor] = []
        self._armed: Optional[int] = None
        self._handle = None

    def arm(self, input_token_id: int) -> None:
        """Declare the token this step feeds; the hook fires when it is the watched id."""
        self._armed = int(input_token_id)

    def _hook(self, _module: Any, _inputs: Any, output: Any) -> None:
        armed = self._armed
        self._armed = None
        if armed is None or armed != self.watched_token_id:
            return
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        if hidden.dim() != 3:
            raise RuntimeError(f"unexpected decoder layer output {tuple(hidden.shape)}")
        self.captures.append(hidden[:, -1:, :])

    def __enter__(self) -> "LastLayerStepHook":
        self._handle = self.layer.register_forward_hook(self._hook)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._armed = None
        return False


class SeenTokenPenalty:
    """Repetition penalty restricted to the ids that actually occurred.

    ``transformers`` gathers over the whole ``input_ids`` row, repeating work for
    every duplicate id.  Only unique ids change a score, so this keeps the unique
    set and rebuilds one small device index tensor when a new id appears; the
    152,680-entry logits row is never cloned.
    """

    def __init__(self, penalty: float, device: torch.device) -> None:
        penalty = float(penalty)
        if penalty <= 0.0:
            raise ValueError(f"repetition penalty must be positive, got {penalty}")
        if penalty == 1.0:
            raise ValueError("repetition penalty 1.0 is a no-op; omit the penalty instead")
        self.penalty = penalty
        self.device = torch.device(device)
        self._seen: set[int] = set()
        self._buf: torch.Tensor = torch.empty(4096, dtype=torch.long, device=self.device)
        self._len: int = 0

    def __len__(self) -> int:
        return len(self._seen)

    @property
    def seen_ids(self) -> List[int]:
        return sorted(self._seen)

    def _ensure_capacity(self, extra: int) -> None:
        needed = self._len + extra
        if needed <= int(self._buf.shape[0]):
            return
        new_cap = max(int(self._buf.shape[0]) * 2, needed + 256)
        new_buf = torch.empty(new_cap, dtype=torch.long, device=self.device)
        if self._len > 0:
            new_buf[: self._len].copy_(self._buf[: self._len])
        self._buf = new_buf

    def add(self, token_id: int) -> None:
        tid = int(token_id)
        if tid not in self._seen:
            self._seen.add(tid)
            self._ensure_capacity(1)
            self._buf[self._len] = tid
            self._len += 1

    def add_many(self, token_ids: Iterable[int] | torch.Tensor) -> None:
        if torch.is_tensor(token_ids):
            raw = [int(value) for value in token_ids.reshape(-1).tolist()]
        else:
            raw = [int(value) for value in token_ids]
        new_ids = []
        for tid in raw:
            if tid not in self._seen:
                self._seen.add(tid)
                new_ids.append(tid)
        if new_ids:
            self._ensure_capacity(len(new_ids))
            self._buf[self._len : self._len + len(new_ids)] = torch.tensor(
                new_ids, dtype=torch.long, device=self.device
            )
            self._len += len(new_ids)

    def _index_tensor(self) -> Optional[torch.Tensor]:
        if self._len == 0:
            return None
        return self._buf[: self._len]

    def apply(self, logits_row: torch.Tensor) -> torch.Tensor:
        """Penalise the seen ids of one ``[vocab]`` row in place and return it."""
        index = self._index_tensor()
        if index is None:
            return logits_row
        values = logits_row.index_select(0, index)
        values = torch.where(values > 0, values / self.penalty, values * self.penalty)
        logits_row.index_copy_(0, index, values)
        return logits_row


# --------------------------------------------------------------------------- #
# Greedy generation
# --------------------------------------------------------------------------- #


@dataclass
class FastGreedyResult:
    """One greedy answer plus the decoder inputs captured while producing it."""

    tokens: List[int] = field(default_factory=list)
    text: str = ""
    t_seg: torch.Tensor = field(default_factory=lambda: torch.zeros((0, 0)))
    visual_maps: List[torch.Tensor] = field(default_factory=list)
    grid_hw: Optional[Tuple[int, int]] = None
    cnn_image: Optional[torch.Tensor] = None
    prefix: Optional[ImagePrefixEntry] = None
    prompt_len: int = 0
    reused_prefix_len: int = 0
    steps: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0

    @property
    def total_s(self) -> float:
        return self.prefill_s + self.decode_s

    @property
    def num_seg(self) -> int:
        return int(self.t_seg.shape[0])


def _resolve_stop_ids(
    model: Any,
    tokenizer: Any,
    stop_token_ids: Optional[Sequence[int]],
    seg_token_id: int,
) -> set:
    stop_ids = {_token_id(tokenizer, IM_END_TOKEN)}
    for candidate in (
        getattr(model.config, "eos_token_id", None),
        getattr(_text_config(model), "eos_token_id", None),
    ):
        if candidate is None:
            continue
        if isinstance(candidate, (list, tuple)):
            stop_ids.update(int(value) for value in candidate)
        else:
            stop_ids.add(int(candidate))
    if stop_token_ids:
        stop_ids.update(int(value) for value in stop_token_ids)
    stop_ids.discard(int(seg_token_id))
    return stop_ids


def _decode_tokens(processor: Any, tokens: Sequence[int]) -> str:
    if not tokens:
        return ""
    raw = processor.batch_decode(
        [list(tokens)],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )[0]
    for marker in (IM_END_TOKEN, ENDOFTEXT_TOKEN):
        raw = raw.split(marker, 1)[0]
    return raw.strip()


def fast_greedy_generate(
    model: Any,
    processor: Any,
    *,
    inputs: Optional[Mapping[str, torch.Tensor]] = None,
    prefix: Optional[ImagePrefixEntry] = None,
    suffix_input_ids: Optional[torch.Tensor] = None,
    image: Optional[Image.Image] = None,
    cnn_size: int = DEFAULT_CNN_SIZE,
    max_new_tokens: int = 512,
    repetition_penalty: float = 1.05,
    seg_token_id: Optional[int] = None,
    stop_token_ids: Optional[Sequence[int]] = None,
    feature_layers: Sequence[int] = DEFAULT_FEATURE_LAYERS,
    return_prefix: bool = False,
) -> FastGreedyResult:
    """Tight greedy decode that captures ``t_seg`` as ``<OBJ>`` tokens are emitted.

    Two entry points on the same path:

    * ``inputs=`` -- a full processor batch (``input_ids`` plus, for the first
      call on an image, ``pixel_values`` / ``image_grid_thw``).  The prefill runs
      the vision tower under :class:`VisualFeatureCapture`, so the decoder inputs
      are collected on the same forward.
    * ``prefix=`` with ``suffix_input_ids=`` -- the vision tower and image tokens
      come from an :class:`ImagePrefixEntry`; the prefill only covers the
      instruction and the assistant header.

    ``t_seg`` holds one row per emitted ``<OBJ>`` token, in emission order.  It is
    the last decoder layer output at that token's position, taken before the
    final norm, which is exactly what the teacher-forced path reads.
    """
    if int(max_new_tokens) <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
    if (inputs is None) == (prefix is None):
        raise ValueError(
            "pass exactly one of inputs= (full generation) or prefix= (cached-prefix generation)"
        )
    if prefix is not None and suffix_input_ids is None:
        raise ValueError("cached-prefix generation requires suffix_input_ids")
    if inputs is not None and suffix_input_ids is not None:
        raise ValueError("suffix_input_ids only applies together with prefix=")
    if return_prefix and prefix is not None:
        raise ValueError("return_prefix applies to full generation; the given prefix is reused as is")

    device, dtype = _model_device_dtype(model)
    # Input-contract errors surface before any tokenizer or model work.
    prepared = _prepare_prefill_inputs(inputs, device) if inputs is not None else None
    tokenizer = processor.tokenizer
    resolved_seg_id = (
        _token_id(tokenizer, SEG_TOKEN) if seg_token_id is None else int(seg_token_id)
    )
    stop_ids = _resolve_stop_ids(model, tokenizer, stop_token_ids, resolved_seg_id)

    penalty = (
        SeenTokenPenalty(repetition_penalty, device)
        if float(repetition_penalty) != 1.0
        else None
    )
    hidden_size = int(model.get_input_embeddings().weight.shape[1])

    tokens: List[int] = []
    visual_maps: List[torch.Tensor] = []
    grid_hw: Optional[Tuple[int, int]] = None
    cnn_image: Optional[torch.Tensor] = None
    entry: Optional[ImagePrefixEntry] = prefix
    reused_prefix_len = 0
    prompt_len = 0
    prefill_s = 0.0
    decode_s = 0.0
    steps = 0

    hook = LastLayerStepHook(model, watched_token_id=resolved_seg_id)
    with torch.inference_mode(), hook:
        # ---------------- prefill ----------------
        if prefix is not None:
            cache = clone_prefix_kv(prefix, model)
            current_ids = suffix_input_ids.to(device=device, dtype=torch.long)
            if current_ids.dim() == 1:
                current_ids = current_ids.unsqueeze(0)
            if current_ids.dim() != 2 or int(current_ids.shape[0]) != 1:
                raise ValueError(
                    f"suffix_input_ids must be [1, suffix_len] or [suffix_len], got "
                    f"{tuple(current_ids.shape)}"
                )
            suffix_len = int(current_ids.shape[1])
            if suffix_len <= 0:
                raise ValueError("suffix_input_ids is empty")
            reused_prefix_len = int(prefix.prefix_len)
            prompt_len = reused_prefix_len + suffix_len
            visual_maps = list(prefix.visual_maps)
            grid_hw = (int(prefix.grid_hw[0]), int(prefix.grid_hw[1]))
            cnn_image = prefix.cnn_image
            if penalty is not None:
                penalty.add_many(prefix.prefix_input_ids[0])
                penalty.add_many(current_ids[0])
            # rope_deltas were restored by clone_prefix_kv, so the model derives
            # the suffix positions from them; cache_position states the offsets.
            cache_position = torch.arange(
                reused_prefix_len,
                reused_prefix_len + suffix_len,
                dtype=torch.long,
                device=device,
            )
            hook.arm(int(current_ids[0, -1]))
            started = time.perf_counter()
            output = model(
                input_ids=current_ids,
                past_key_values=cache,
                cache_position=cache_position,
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
            )
            _sync(device)
            prefill_s = time.perf_counter() - started
        else:
            input_ids = prepared["input_ids"]
            prompt_len = int(input_ids.shape[1])
            if penalty is not None:
                penalty.add_many(input_ids[0])
            pixel_values = prepared.get("pixel_values")
            grid_thw = prepared.get("image_grid_thw")
            capture_visual = pixel_values is not None
            if capture_visual and grid_thw is None:
                raise RuntimeError("pixel_values without image_grid_thw cannot be decoded")
            hook.arm(int(input_ids[0, -1]))
            started = time.perf_counter()
            with (
                VisualFeatureCapture(model, feature_layers=feature_layers)
                if capture_visual
                else nullcontext()
            ) as capture:
                output = model(
                    input_ids=input_ids,
                    attention_mask=prepared.get("attention_mask"),
                    mm_token_type_ids=prepared.get("mm_token_type_ids"),
                    pixel_values=pixel_values,
                    image_grid_thw=grid_thw,
                    use_cache=True,
                    return_dict=True,
                    logits_to_keep=1,
                )
            _sync(device)
            prefill_s = time.perf_counter() - started
            if capture_visual:
                spatial_merge_size = int(model.config.vision_config.spatial_merge_size)
                premerge = per_sample_premerge_feature_maps(
                    capture.premerge_features,
                    feature_layers,
                    grid_thw,
                    spatial_merge_size,
                )[0]
                visual_maps = [feature.to(device=device, dtype=dtype) for feature in premerge]
                grid_hw = premerge_grid_hw(grid_thw)[0]
                if return_prefix and image is None:
                    raise ValueError(
                        "return_prefix needs image= to build the decoder RGB canvas"
                    )
            elif return_prefix:
                raise ValueError("return_prefix needs a prefill with pixel_values")
            if image is not None:
                cnn_image = assert_cnn_rgb(
                    fast_cnn_rgb(image, cnn_size, device, dtype), cnn_size
                )

        if output.past_key_values is None:
            raise RuntimeError("prefill with use_cache=True returned no key/value cache")
        cache = output.past_key_values
        logits_row = output.logits[0, -1]

        if return_prefix:
            vision_end_id = _token_id(tokenizer, VISION_END_TOKEN)
            positions = (input_ids[0] == int(vision_end_id)).nonzero(as_tuple=False).flatten()
            if int(positions.numel()) != 1:
                raise RuntimeError(
                    "return_prefix expects exactly one <|vision_end|> in the prompt, found "
                    f"{int(positions.numel())}"
                )
            prefix_end = int(positions[0]) + 1
            entry = ImagePrefixEntry(
                image_key=image_key(image),
                prefix_len=prefix_end,
                prefix_input_ids=input_ids[:, :prefix_end].contiguous().clone(),
                prefix_key_values=[
                    (
                        layer.keys[:, :, :prefix_end, :].detach().clone(),
                        layer.values[:, :, :prefix_end, :].detach().clone(),
                    )
                    for layer in cache.layers
                ],
                rope_deltas=_model_rope_deltas(model),
                visual_maps=visual_maps,
                grid_hw=grid_hw,
                cnn_image=cnn_image,
                feature_layers=tuple(int(x) for x in feature_layers),
                device=device,
                dtype=dtype,
                encode_s=prefill_s,
            )

        # ---------------- decode ----------------
        next_token = _pick_token(logits_row, penalty)
        while True:
            tokens.append(next_token)
            if len(tokens) >= int(max_new_tokens):
                break
            if next_token in stop_ids:
                break
            if penalty is not None:
                penalty.add(next_token)
            feed = torch.tensor([[next_token]], dtype=torch.long, device=device)
            hook.arm(next_token)
            started = time.perf_counter()
            output = model(
                input_ids=feed,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
            )
            decode_s += time.perf_counter() - started
            cache = output.past_key_values
            steps += 1
            next_token = _pick_token(output.logits[0, -1], penalty)

        # A <OBJ> emitted as the very last token has not been fed yet, so its
        # hidden state would be missing; feed it and capture without emitting.
        emitted_seg = sum(1 for token in tokens if token == resolved_seg_id)
        missing = emitted_seg - len(hook.captures)
        if missing == 1 and tokens[-1] == resolved_seg_id:
            hook.arm(tokens[-1])
            feed = torch.tensor([[tokens[-1]]], dtype=torch.long, device=device)
            started = time.perf_counter()
            model(
                input_ids=feed,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
            )
            _sync(device)
            decode_s += time.perf_counter() - started
        elif missing != 0:
            raise RuntimeError(
                f"captured {len(hook.captures)} <OBJ> hidden states for {emitted_seg} emitted "
                "tokens; the decode loop lost alignment with the model"
            )

        if hook.captures:
            t_seg = torch.cat([capture.reshape(1, -1) for capture in hook.captures], dim=0)
        else:
            t_seg = torch.empty((0, hidden_size), device=device, dtype=dtype)

        result = FastGreedyResult(
            tokens=list(tokens),
            text=_decode_tokens(processor, tokens),
            t_seg=t_seg,
            visual_maps=visual_maps,
            grid_hw=grid_hw,
            cnn_image=cnn_image,
            prefix=entry if (return_prefix or prefix is not None) else None,
            prompt_len=prompt_len,
            reused_prefix_len=reused_prefix_len,
            steps=steps,
            prefill_s=prefill_s,
            decode_s=decode_s,
        )
    return result


def _pick_token(logits_row: torch.Tensor, penalty: Optional[SeenTokenPenalty]) -> int:
    if penalty is not None:
        penalty.apply(logits_row)
    return int(torch.argmax(logits_row).item())


def _prepare_prefill_inputs(
    inputs: Mapping[str, torch.Tensor], device: torch.device
) -> Dict[str, Optional[torch.Tensor]]:
    """Validate a processor batch and move it onto the model device."""
    video_keys = sorted(set(inputs) & {"video_grid_thw", "pixel_values_videos"})
    if video_keys:
        raise ValueError(
            f"fast_vlm decodes images only; got video inputs {video_keys}"
        )
    unexpected = sorted(set(inputs) - set(_PREFILL_INPUT_KEYS))
    if unexpected:
        raise ValueError(
            f"unsupported inputs for the fast prefill: {unexpected}; "
            f"supported keys are {list(_PREFILL_INPUT_KEYS)}"
        )
    if "input_ids" not in inputs:
        raise ValueError("inputs must contain input_ids")
    prepared: Dict[str, Optional[torch.Tensor]] = {}
    for name in _PREFILL_INPUT_KEYS:
        value = inputs.get(name)
        if value is None:
            prepared[name] = None
            continue
        if not torch.is_tensor(value):
            raise TypeError(f"inputs[{name!r}] must be a tensor, got {type(value).__name__}")
        prepared[name] = value.to(device=device, non_blocking=True)
    input_ids = prepared["input_ids"]
    if input_ids.dim() != 2 or int(input_ids.shape[0]) != 1:
        raise ValueError(
            f"fast_vlm decodes a single unpadded prompt, got input_ids {tuple(input_ids.shape)}"
        )
    return prepared
