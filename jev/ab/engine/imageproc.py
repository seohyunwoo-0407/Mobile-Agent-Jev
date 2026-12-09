"""Screenshot -> pixel_values with the S0-identical preprocessing (contract 5.3, D15).

'ma3_client' (default) reproduces what the S0 Operator saw:
  1. the client (UP android_world/agents/infer_ma3.py:35-43, image_to_base64) opens the PNG,
     resizes it with qwen_vl_utils.smart_resize(h, w, factor=28, min_pixels=3136,
     max_pixels=10035200) and PIL's default resample, and sends it as PNG (lossless);
  2. the dense server (jev/server/dense_server.py) decodes it to RGB and the processor's
     image processor (default limits) resizes to 1088x2400 -> grid [1,150,68] -> 2,550 pads.
Here, in the same order: open PNG -> smart_resize + PIL resize (in the file's own mode, as the
client) -> RGB (as the server) -> processor.image_processor(images=[img]).

'raw' skips step 1 (processor only).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from jev.ab.engine.segments import ImageInputs

MA3_RESIZE = dict(factor=28, min_pixels=3136, max_pixels=10035200)
EXPECTED_PADS_1080x2400 = 2550


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_image(path):
    """The image in its own mode (not converted: the client resized before RGB conversion)."""
    from PIL import Image

    with Image.open(path) as im:
        im.load()
        img = im.copy()
    return img, img.mode


def preprocess(processor, img, mode: str = "ma3_client", info: dict | None = None) -> ImageInputs:
    """img: PIL image (any mode). Returns ImageInputs with CPU tensors."""
    info = dict(info or {})
    info["received_size"] = [img.width, img.height]
    if mode == "ma3_client":
        from qwen_vl_utils import smart_resize

        h, w = smart_resize(img.height, img.width, **MA3_RESIZE)
        if (w, h) != (img.width, img.height):
            img = img.resize((w, h))
        info["resized_size"] = [img.width, img.height]
    elif mode == "raw":
        info["resized_size"] = [img.width, img.height]
    else:
        raise ValueError(f"unknown image_preproc {mode!r}")
    if img.mode != "RGB":
        img = img.convert("RGB")
    ip = processor.image_processor(images=[img], return_tensors="pt")
    grid = ip["image_grid_thw"]
    merge = int(getattr(processor.image_processor, "merge_size", 2))
    patch = int(getattr(processor.image_processor, "patch_size", 16))
    g = [int(x) for x in grid[0].tolist()]
    n_pad = int(g[0] * g[1] * g[2]) // (merge * merge)
    info["processed_size"] = [g[2] * patch, g[1] * patch]
    info["grid_thw"] = g
    info["preproc"] = mode
    return ImageInputs(pixel_values=ip["pixel_values"], image_grid_thw=grid, n_pad=n_pad, info=info)


def preprocess_path(processor, path: str, mode: str = "ma3_client") -> ImageInputs:
    img, pil_mode = load_image(path)
    info = {"path": str(path), "sha256": sha256_file(path), "pil_mode": pil_mode}
    return preprocess(processor, img, mode, info)


def check_image_path(image_path, allowed_root) -> Path:
    """Absolute path that resolves under allowed_root and exists. Raises ValueError with a code
    prefix 'path_not_allowed:' or 'image_not_found:'."""
    if not isinstance(image_path, str) or not image_path:
        raise ValueError("path_not_allowed: image_path must be a non-empty string")
    if not os.path.isabs(image_path):
        raise ValueError(f"path_not_allowed: image_path must be absolute: {image_path}")
    p = Path(image_path).resolve()
    root = Path(allowed_root).resolve()
    if p != root and root not in p.parents:
        raise ValueError(f"path_not_allowed: {p} is not under {root}")
    if not p.is_file():
        raise ValueError(f"image_not_found: {p}")
    return p
