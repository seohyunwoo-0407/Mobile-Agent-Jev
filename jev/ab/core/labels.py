"""Option label alphabets and group plans (contract ab-contract-v4, section 3.3).

Every label is a single token of the GUI-Owl / Qwen3-VL tokenizer, also right after the assistant tail
(label-tokens.json): A-Z = ids 32..57, a-z = 64..89, 0-9 = 15..24.
"""
from __future__ import annotations

import math

ALPHABETS = {"AZ26": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
             "AZaz09_62": "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"}
EXPECTED_IDS = {"AZ26": list(range(32, 58)),
                "AZaz09_62": list(range(32, 58)) + list(range(64, 90)) + list(range(15, 25))}
Q1_LETTERS = {"upper": "ABCDEFGHIJKL", "lower": "abcdefghijkl"}
Q1_LETTER_IDS = {"upper": list(range(32, 44)), "lower": list(range(64, 76))}


def alphabet_size(alphabet: str) -> int:
  return len(ALPHABETS[alphabet])


def labels_for(n: int, alphabet: str) -> list:
  """First n labels of the alphabet; ValueError if n exceeds its size."""
  if alphabet not in ALPHABETS:
    raise ValueError(f"unknown alphabet {alphabet!r}")
  letters = ALPHABETS[alphabet]
  if n < 0 or n > len(letters):
    raise ValueError(f"{n} labels requested, alphabet {alphabet} has {len(letters)}")
  return list(letters[:n])


def plan_groups(n: int, size: int) -> list:
  """[(offset, length)]: G = ceil(n / size) contiguous groups in list order, balanced
  (base = n // G; the first n % G groups get base + 1). n == 0 -> []."""
  if size <= 0:
    raise ValueError("size must be positive")
  if n <= 0:
    return []
  g = math.ceil(n / size)
  base, extra = divmod(n, g)
  out, off = [], 0
  for i in range(g):
    ln = base + (1 if i < extra else 0)
    out.append((off, ln))
    off += ln
  return out
