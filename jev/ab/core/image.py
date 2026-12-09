"""Pure-math port of ``qwen_vl_utils.smart_resize`` (qwen_vl_utils 0.0.14, vision_process.py).

The upstream client (UP android_world/agents/infer_ma3.py:35-43, ``image_to_base64``) resizes every
screenshot with factor=28, min_pixels=3136, max_pixels=10035200 before sending it; 2400x1080 -> 2408x1092.
"""
from __future__ import annotations

import math

MAX_RATIO = 200
MA3_CLIENT_RESIZE = dict(factor=28, min_pixels=3136, max_pixels=10035200)
_IMAGE_MIN_TOKEN_NUM = 4
_IMAGE_MAX_TOKEN_NUM = 16384


def _round_by_factor(number, factor):
  return round(number / factor) * factor


def _ceil_by_factor(number, factor):
  return math.ceil(number / factor) * factor


def _floor_by_factor(number, factor):
  return math.floor(number / factor) * factor


def smart_resize(height: int, width: int, factor: int = 28, min_pixels: int = 3136,
                 max_pixels: int = 10035200) -> tuple:
  """Returns (h, w), both divisible by factor, pixel count within [min_pixels, max_pixels]."""
  max_pixels = max_pixels if max_pixels is not None else (_IMAGE_MAX_TOKEN_NUM * factor ** 2)
  min_pixels = min_pixels if min_pixels is not None else (_IMAGE_MIN_TOKEN_NUM * factor ** 2)
  assert max_pixels >= min_pixels, "The max_pixels of image must be greater than or equal to min_pixels."
  if max(height, width) / min(height, width) > MAX_RATIO:
    raise ValueError(f"absolute aspect ratio must be smaller than {MAX_RATIO}, "
                     f"got {max(height, width) / min(height, width)}")
  h_bar = max(factor, _round_by_factor(height, factor))
  w_bar = max(factor, _round_by_factor(width, factor))
  if h_bar * w_bar > max_pixels:
    beta = math.sqrt((height * width) / max_pixels)
    h_bar = _floor_by_factor(height / beta, factor)
    w_bar = _floor_by_factor(width / beta, factor)
  elif h_bar * w_bar < min_pixels:
    beta = math.sqrt(min_pixels / (height * width))
    h_bar = _ceil_by_factor(height * beta, factor)
    w_bar = _ceil_by_factor(width * beta, factor)
  return h_bar, w_bar
