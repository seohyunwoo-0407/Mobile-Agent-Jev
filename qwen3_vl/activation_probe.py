# coding=utf-8
"""
Activation probing / 3D-plotting utility for Qwen3-VL.

This module is intentionally decoupled from the model definition. The model
(`modeling_qwen3_vl.py`) only sprinkles cheap `tap(...)` calls at strategic
points; when the global recorder is disabled every call returns immediately, so
there is essentially zero overhead in normal use.

Typical usage
-------------
    from qwen3_vl.activation_probe import RECORDER

    RECORDER.configure(save_dir="./act_dumps", enabled=True,
                       components=("vit", "llm"),      # which stacks to record
                       layers=None,                     # None = all layers
                       max_tokens=192, max_channels=192,
                       max_heads=8,                     # per-head plots to draw
                       save_npy=True)                   # also dump raw arrays

    with torch.no_grad():
        model(**inputs)          # a single (prefill) forward pass

    RECORDER.save_all()          # write every collected 3D plot
    RECORDER.reset()

Layout hints passed to `tap`
----------------------------
    "BTC"   (batch, tokens, channels)          -> one surface (channels x tokens)
    "TC"    (tokens, channels)                 -> one surface
    "BHTD"  (batch, heads, tokens, head_dim)   -> per-head surfaces + head-average
    "THD"   (tokens, heads, head_dim)          -> per-head surfaces + head-average
    "BHQK"  (batch, heads, query, key)         -> per-head attn heatmaps + head-average

Each captured 2D matrix M[token, channel] is rendered as a 3D surface with
    X = channel index, Y = token index, Z = |activation|
using a red-blue diverging colormap. The raw (signed) matrix is what gets
written to the .npy dump when save_npy=True.

Attention scores (`BHQK`) are rendered as 2D heatmaps (query=y, key=x) with
optional token-region bands (sys / vision / user / output) on both axes.
"""

from __future__ import annotations

import os
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

# (label, start, end) with end exclusive; used for attn-score axis bands
TokenRegion = Tuple[str, int, int]

REGION_COLORS = {
    "sys": "#4C72B0",
    "vision": "#55A868",
    "user": "#C44E52",
    "output": "#8172B3",
    "other": "#CCB974",
}


class ActivationRecorder:
    """Global singleton that collects activations and renders them as 3D plots."""

    def __init__(self) -> None:
        self.enabled: bool = False
        self.save_dir: str = "./activation_dumps"
        self.components: Optional[tuple] = None          # e.g. ("vit", "llm"); None = all
        self.layers: Optional[set] = None                # which layer indices; None = all
        self.min_tokens: int = 2                         # skip decode steps (T==1)
        self.max_tokens: int = 2048                      # downsample cap along token axis
        self.max_channels: int = 8192                    # downsample cap along channel axis
        self.max_heads: int = 16                         # how many per-head plots to draw
        self.batch_index: int = 0                        # which batch element to visualize
        self.save_npy: bool = False                      # also dump raw .npy matrices
        self.dpi: int = 150
        self.cmap: str = "coolwarm"                       # red-blue diverging (low=blue, high=red)
        self.attn_cmap: str = "viridis"                  # colormap for attention-score heatmaps
        self.attn_vmax: Optional[float] = None           # fixed colorbar max; None -> percentile
        self.attn_vmax_percentile: float = 99.0          # used when attn_vmax is None
        self.max_facets: int = 400                       # surface facets per axis (visual resolution)
        self.points: Optional[tuple] = None              # e.g. ("attn.score",); None = all taps

        # current context, set by the model's forward loops
        self._component: str = ""
        self._layer: int = -1

        # collected data: name -> dict(matrix=2D np.array, kind=...) entries
        self._store: dict = {}

        # optional token-region spans for attention-score axis annotations
        self._token_regions: List[TokenRegion] = []

    # ------------------------------------------------------------------ config
    def configure(
        self,
        save_dir: Optional[str] = None,
        enabled: Optional[bool] = None,
        components: Optional[Iterable[str]] = None,
        layers: Optional[Iterable[int]] = None,
        min_tokens: Optional[int] = None,
        max_tokens: Optional[int] = None,
        max_channels: Optional[int] = None,
        max_heads: Optional[int] = None,
        batch_index: Optional[int] = None,
        save_npy: Optional[bool] = None,
        dpi: Optional[int] = None,
        cmap: Optional[str] = None,
        attn_cmap: Optional[str] = None,
        attn_vmax: Optional[float] = None,
        attn_vmax_percentile: Optional[float] = None,
        max_facets: Optional[int] = None,
        points: Optional[Iterable[str]] = None,
    ) -> "ActivationRecorder":
        if save_dir is not None:
            self.save_dir = save_dir
        if enabled is not None:
            self.enabled = enabled
        if components is not None:
            self.components = tuple(components)
        if layers is not None:
            self.layers = set(layers)
        if min_tokens is not None:
            self.min_tokens = min_tokens
        if max_tokens is not None:
            self.max_tokens = max_tokens
        if max_channels is not None:
            self.max_channels = max_channels
        if max_heads is not None:
            self.max_heads = max_heads
        if batch_index is not None:
            self.batch_index = batch_index
        if save_npy is not None:
            self.save_npy = save_npy
        if dpi is not None:
            self.dpi = dpi
        if cmap is not None:
            self.cmap = cmap
        if attn_cmap is not None:
            self.attn_cmap = attn_cmap
        if attn_vmax is not None:
            self.attn_vmax = float(attn_vmax)
        if attn_vmax_percentile is not None:
            self.attn_vmax_percentile = float(attn_vmax_percentile)
        if max_facets is not None:
            self.max_facets = max_facets
        if points is not None:
            self.points = tuple(points)
        return self

    def reset(self) -> None:
        self._store.clear()
        self._component = ""
        self._layer = -1
        self._token_regions = []

    def set_token_regions(self, regions: Sequence[TokenRegion]) -> None:
        """Set (label, start, end) spans drawn on attention-score query/key axes."""
        self._token_regions = [(str(n), int(s), int(e)) for n, s, e in regions]

    # ------------------------------------------------------ context management
    def set_context(self, component: str, layer: int) -> None:
        """Called by the model forward loops just before running a block/layer."""
        self._component = component
        self._layer = layer

    def _active_for_current_context(self, point: Optional[str] = None) -> bool:
        if not self.enabled:
            return False
        if self.components is not None and self._component not in self.components:
            return False
        if self.layers is not None and self._layer not in self.layers:
            return False
        if point is not None and self.points is not None and point not in self.points:
            return False
        return True

    # ------------------------------------------------------------------- tap
    def tap(self, point: str, tensor, layout: str = "BTC") -> None:
        """Record an activation tensor. No-op unless enabled for the context.

        Args:
            point:   short name of the location, e.g. "attn.q" or "mlp.down".
            tensor:  a torch.Tensor.
            layout:  one of "BTC", "TC", "BHTD", "THD", "BHQK".
        """
        if not self._active_for_current_context(point):
            return
        try:
            self._tap_impl(point, tensor, layout)
        except Exception as exc:  # never let probing break a forward pass
            print(f"[activation_probe] skipped {point} ({layout}): {exc}")

    def _tap_impl(self, point: str, tensor, layout: str) -> None:
        import torch

        if not isinstance(tensor, torch.Tensor):
            return
        x = tensor.detach()
        # promote to float32 on cpu for plotting
        x = x.to(dtype=torch.float32, device="cpu")

        base = f"{self._component}/layer{self._layer:02d}/{point}"

        if layout == "TC":
            arr = x.numpy()
            if arr.shape[0] < self.min_tokens:
                return
            self._store[base] = {"matrix": arr, "kind": "activation"}

        elif layout == "BTC":
            b = min(self.batch_index, x.shape[0] - 1)
            arr = x[b].numpy()
            if arr.shape[0] < self.min_tokens:
                return
            self._store[base] = {"matrix": arr, "kind": "activation"}

        elif layout == "BHTD":
            b = min(self.batch_index, x.shape[0] - 1)
            heads = x[b].numpy()  # (H, T, D)
            if heads.shape[1] < self.min_tokens:
                return
            self._store_per_head(base, heads, kind="activation")

        elif layout == "THD":
            heads = x.numpy().transpose(1, 0, 2)  # (T,H,D) -> (H,T,D)
            if heads.shape[1] < self.min_tokens:
                return
            self._store_per_head(base, heads, kind="activation")

        elif layout == "BHQK":
            # Attention scores: (batch, heads, query_len, key_len).
            # Overwrites previous values for the same key so a generate() loop
            # naturally keeps only the last decoding step.
            if x.ndim != 4:
                raise ValueError(f"BHQK expects 4D tensor, got {tuple(x.shape)}")
            b = min(self.batch_index, x.shape[0] - 1)
            heads = x[b].numpy()  # (H, Q, K)
            # Keep decode-step captures (Q==1) when key side is long enough.
            if heads.shape[-1] < self.min_tokens and heads.shape[-2] < self.min_tokens:
                return
            self._store_per_head(base, heads, kind="attn_score")

        else:
            raise ValueError(f"unknown layout {layout!r}")

    def _store_per_head(self, base: str, heads: np.ndarray, kind: str = "activation") -> None:
        # heads: (H, T, D) for activations, or (H, Q, K) for attn scores
        H = heads.shape[0]
        n = min(self.max_heads, H)
        for h in range(n):
            self._store[f"{base}/head{h:02d}"] = {"matrix": heads[h], "kind": kind}
        self._store[f"{base}/head_avg"] = {"matrix": heads.mean(axis=0), "kind": kind}

    # -------------------------------------------------------------- plotting
    @staticmethod
    def _downsample(mat: np.ndarray, max_rows: int, max_cols: int) -> np.ndarray:
        r, c = mat.shape
        rs = max(1, r // max_rows)
        cs = max(1, c // max_cols)
        return mat[::rs, ::cs]

    def _plot_matrix(self, name: str, mat: np.ndarray) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        # Raw analytical matrix: kept at up to (max_tokens x max_channels).
        raw = self._downsample(mat, self.max_tokens, self.max_channels)
        if self.save_npy:
            npy_path = os.path.join(self.save_dir, name + ".npy")
            os.makedirs(os.path.dirname(npy_path), exist_ok=True)
            np.save(npy_path, raw)

        # Plot matrix: downsample to at most `max_facets` per axis so the
        # rendered surface stays fast regardless of channel width. `raw` keeps
        # coordinates in original units so the axes still read true indices.
        r0, c0 = raw.shape
        rs = max(1, r0 // self.max_facets)
        cs = max(1, c0 // self.max_facets)
        pmat = np.abs(raw[::rs, ::cs])  # plot the absolute value of the activation
        T, C = pmat.shape
        y_idx = np.arange(0, r0, rs)[:T]
        x_idx = np.arange(0, c0, cs)[:C]
        yy, xx = np.meshgrid(y_idx, x_idx, indexing="ij")

        fig = plt.figure(figsize=(9, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(xx, yy, pmat, cmap=self.cmap, linewidth=0, antialiased=False)
        ax.set_xlabel("channel")
        ax.set_ylabel("token")
        ax.set_zlabel("|activation|")
        ax.set_title(name, fontsize=8)

        out_path = os.path.join(self.save_dir, name + ".png")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

    def _plot_attn_score(
        self,
        name: str,
        mat: np.ndarray,
        query_offset: int = 0,
    ) -> None:
        """Render a (query, key) attention-score heatmap with region bands."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        raw = self._downsample(mat, self.max_tokens, self.max_tokens)
        if self.save_npy:
            npy_path = os.path.join(self.save_dir, name + ".npy")
            os.makedirs(os.path.dirname(npy_path), exist_ok=True)
            np.save(npy_path, raw)

        q_len, k_len = raw.shape
        fig_w = max(9.0, min(16.0, 6.5 + k_len / 80.0))
        # Short query slices (post-vision) get a shorter figure height.
        fig_h = max(4.5, min(16.0, 3.5 + max(q_len, 1) / 40.0))
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        finite = raw[np.isfinite(raw)]
        if self.attn_vmax is not None:
            vmax = max(float(self.attn_vmax), 1e-12)
            vmax_note = f"vmax={vmax:g}"
        elif finite.size > 0:
            vmax = float(np.percentile(finite, self.attn_vmax_percentile))
            vmax = max(vmax, 1e-12)
            vmax_note = f"vmax=p{self.attn_vmax_percentile:g} ({vmax:.4g})"
        else:
            vmax = 1.0
            vmax_note = "vmax=1"

        im = ax.imshow(
            raw,
            aspect="auto",
            origin="upper",
            interpolation="nearest",
            cmap=self.attn_cmap,
            vmin=0.0,
            vmax=vmax,
            extent=(-0.5, k_len - 0.5, q_len - 0.5, -0.5),
        )
        ax.set_xlabel("key token index")
        ylab = "query token index"
        if query_offset > 0:
            ylab = f"query token index (global = local + {query_offset})"
        ax.set_ylabel(ylab)
        ax.set_title(f"{name}  [{vmax_note}]", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="attn score")

        self._annotate_token_regions(
            ax,
            fig,
            self._token_regions,
            q_len,
            k_len,
            query_offset=query_offset,
        )

        out_path = os.path.join(self.save_dir, name + ".png")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def _merged_regions(regions: Sequence[TokenRegion]) -> List[TokenRegion]:
        """Collapse adjacent spans that share the same label."""
        merged: List[TokenRegion] = []
        for label, start, end in regions:
            if merged and merged[-1][0] == label and merged[-1][2] == start:
                merged[-1] = (label, merged[-1][1], end)
            else:
                merged.append((label, start, end))
        return merged

    def _annotate_token_regions(
        self,
        ax,
        fig,
        regions: Sequence[TokenRegion],
        q_len: int,
        k_len: int,
        query_offset: int = 0,
    ) -> None:
        """Draw region boundary lines on the heatmap; put labels in a footer."""
        regions = self._merged_regions(regions)
        if not regions:
            return

        # Key bounds use global indices; query bounds are shifted when cropped.
        q_global_end = query_offset + q_len
        for _label, start, end in regions:
            for b in (start, end):
                if 0 < b < k_len:
                    ax.axvline(b - 0.5, color="white", lw=1.0, alpha=0.85, zorder=3)
                    ax.axvline(b - 0.5, color="black", lw=0.4, alpha=0.5, zorder=3)
                if query_offset < b < q_global_end:
                    y = b - query_offset
                    ax.axhline(y - 0.5, color="white", lw=1.0, alpha=0.85, zorder=3)
                    ax.axhline(y - 0.5, color="black", lw=0.4, alpha=0.5, zorder=3)

        # Footer keeps global token indices.
        parts = []
        for label, start, end in regions:
            s = max(0, start)
            e = end
            if e > s:
                parts.append(f"{label} [{s}:{e})")
        footer = "  |  ".join(parts)
        if query_offset > 0:
            footer = f"query [{query_offset}:{q_global_end})   " + footer

        fig.subplots_adjust(bottom=0.12)
        fig.text(
            0.5,
            0.015,
            footer,
            ha="center",
            va="bottom",
            fontsize=8,
            family="monospace",
        )

    def save_all(self, verbose: bool = True, kind: Optional[str] = None) -> None:
        """Render collected tensors under save_dir.

        Args:
            kind: if set (e.g. "attn_score" / "activation"), only save matching entries.
        """
        os.makedirs(self.save_dir, exist_ok=True)
        items = [
            (name, entry)
            for name, entry in sorted(self._store.items())
            if kind is None or entry.get("kind", "activation") == kind
        ]
        total = len(items)
        for i, (name, entry) in enumerate(items, 1):
            if entry.get("kind") == "attn_score":
                self._plot_attn_score(name, entry["matrix"])
            else:
                self._plot_matrix(name, entry["matrix"])
            if verbose:
                print(f"[activation_probe] ({i}/{total}) saved {name}.png")
        if verbose:
            print(f"[activation_probe] done -> {os.path.abspath(self.save_dir)}")

    def save_attn_query_slice(
        self,
        save_dir: str,
        query_start: int,
        verbose: bool = True,
    ) -> None:
        """Save attn heatmaps using only query rows [query_start:], keys unchanged."""
        old_dir = self.save_dir
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        items = [
            (name, entry)
            for name, entry in sorted(self._store.items())
            if entry.get("kind") == "attn_score"
        ]
        total = len(items)
        for i, (name, entry) in enumerate(items, 1):
            mat = entry["matrix"]
            if mat.ndim != 2 or mat.shape[0] <= query_start:
                if verbose:
                    print(f"[activation_probe] skip {name}: query_start={query_start} shape={mat.shape}")
                continue
            cropped = mat[query_start:, :]
            self._plot_attn_score(name, cropped, query_offset=query_start)
            if verbose:
                print(
                    f"[activation_probe] ({i}/{total}) saved {name}.png  "
                    f"query[{query_start}:{mat.shape[0]}) x key[{mat.shape[1]}]"
                )
        if verbose:
            print(f"[activation_probe] post-vision done -> {os.path.abspath(self.save_dir)}")
        self.save_dir = old_dir


# global singleton + convenience alias
RECORDER = ActivationRecorder()


def tap(point: str, tensor, layout: str = "BTC") -> None:
    RECORDER.tap(point, tensor, layout)
