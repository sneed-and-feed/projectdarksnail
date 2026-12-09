# SPDX-License-Identifier: CC0-1.0
"""
darksnail.debias: Zero-PyTorch Pure-NumPy All-but-the-Top Anisotropic Cone Debiasing.

Standalone, dependency-minimal (`numpy` only, zero `torch` import) implementation of
Proposition 5.1 anisotropic cone debiasing (Mu & Viswanath, ICLR 2018; Project DarkSnail
`AllButTheTopGramHook.debias_anisotropic_cone`), designed for general sentence/token
embeddings (e.g. 384-D MiniLM or arbitrary `D`-dimensional representations):

  1. `fit_anisotropic_cone_np(embeddings, num_pcs=1, ...)` -> `(mu, V_k)`:
     Computes empirical mean `mu` and top-`k` principal directions `V_k` via deterministic
     highest-energy-initialized power iteration with sequential rank-1 deflation.
  2. `transform_anisotropic_cone_np(embeddings, mu, V_k, ...)` -> `h_sphere`:
     Subtracts `mu`, projects out `V_k`, and retracts onto the unit sphere `S^{D-1}`.
  3. `debias_anisotropic_cone_np(embeddings, num_pcs=1, ...)` -> `(h_sphere, stats)`:
     Drop-in NumPy mirror of `AllButTheTopGramHook.debias_anisotropic_cone`, also exposing
     `.fit` and `.transform` attributes.
  4. `AnisotropicConeDebiaser`:
     Stateful `fit` / `transform` / `fit_transform` helper caching `(mu, V_k)`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _mean_off_diagonal_cosine_np(h_tokens: np.ndarray, eps: float = 1e-8) -> float:
    """Computes mean off-diagonal pairwise cosine similarity on 2D `(T, D)` embeddings."""
    t_len = int(h_tokens.shape[0])
    if t_len <= 1:
        return 0.0
    norms = np.linalg.norm(h_tokens, axis=-1, keepdims=True)
    h_unit = h_tokens / np.maximum(norms, np.asarray(eps, dtype=h_tokens.dtype))
    sim = h_unit @ h_unit.T
    mask = ~np.eye(t_len, dtype=bool)
    return float(sim[mask].mean())


def fit_anisotropic_cone_np(
    embeddings: Any,
    num_pcs: int = 1,
    *,
    power_iter_steps: int = 8,
    eps: float = 1e-8,
    dtype: Any = np.float32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fits All-but-the-Top anisotropic cone parameters `(mu, V_k)` on 2D `(N, D)` embeddings.

    Uses the exact deterministic initialization (highest-L2-norm centered row) and
    sequential rank-1 power-iteration deflation of `AllButTheTopGramHook.debias_anisotropic_cone`.

    Args:
        embeddings: Array-like of shape `(N, D)` (or `(..., D)` reshaped to `(-1, D)`).
        num_pcs: Number of top principal components `k >= 0` to extract.
        power_iter_steps: Number of power-iteration steps per principal component.
        eps: Numerical stability floor matching `F.normalize(..., eps=eps)`.
        dtype: Floating-point dtype for computation (`np.float32` default for PyTorch parity).

    Returns:
        `(mu, V_k)` where:
          - `mu` has shape `(D,)` (empirical mean vector),
          - `V_k` has shape `(k_eff, D)` (unit-norm principal component rows, `k_eff = min(num_pcs, N-1)`
            when `N >= 3` and `num_pcs > 0`, else `(0, D)`).
    """
    arr = np.asarray(embeddings, dtype=dtype)
    if arr.ndim < 2:
        raise ValueError(f"Expected >= 2D embeddings (N, D), got shape {arr.shape}")
    if arr.ndim > 2:
        arr = arr.reshape(-1, arr.shape[-1])

    n_samples, dim = int(arr.shape[0]), int(arr.shape[1])
    if n_samples == 0 or dim == 0:
        return np.zeros((dim,), dtype=dtype), np.zeros((0, dim), dtype=dtype)

    k_pcs = max(0, int(num_pcs))
    n_steps = max(1, int(power_iter_steps))
    eps_f = float(eps)
    eps_dt = np.asarray(eps_f, dtype=dtype)

    mu = arr.mean(axis=0)
    h_centered = arr - mu[None, :]

    pcs: List[np.ndarray] = []
    if n_samples >= 3 and k_pcs > 0:
        for _ in range(min(k_pcs, n_samples - 1)):
            row_norms = np.linalg.norm(h_centered, axis=-1)
            max_idx = int(np.argmax(row_norms))
            v = h_centered[max_idx].copy()
            v_norm = np.linalg.norm(v)
            v = v / np.maximum(v_norm, eps_dt)
            for _ in range(n_steps):
                v_next = h_centered.T @ (h_centered @ v)
                n_next = np.linalg.norm(v_next)
                if float(n_next) <= eps_f:
                    break
                v = v_next / np.maximum(n_next, eps_dt)
            proj = h_centered @ v
            h_centered = h_centered - np.outer(proj, v)
            pcs.append(v)

    if pcs:
        v_k = np.stack(pcs, axis=0).astype(dtype, copy=False)
    else:
        v_k = np.zeros((0, dim), dtype=dtype)
    return mu.astype(dtype, copy=False), v_k


def transform_anisotropic_cone_np(
    embeddings: Any,
    mu: np.ndarray,
    components: Optional[np.ndarray] = None,
    *,
    normalize: bool = True,
    eps: float = 1e-8,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Applies fitted `(mu, V_k)` cone debiasing to 1D `(D,)`, 2D `(N, D)`, or 3D `(B, T, D)` embeddings.

    Subtracts `mu`, sequentially projects out each row of `components` (`V_k`), and when
    `normalize=True` projects onto the unit sphere `S^{D-1}` via `x / (||x||_2 + eps)`.
    """
    x = np.asarray(embeddings, dtype=dtype)
    if x.ndim < 1:
        raise ValueError(f"Expected >= 1D embeddings, got shape {x.shape}")
    mu_arr = np.asarray(mu, dtype=dtype).reshape(-1)
    dim = int(x.shape[-1])
    if mu_arr.shape[0] != dim:
        raise ValueError(f"mu dim {mu_arr.shape[0]} != embeddings dim {dim}")

    h_centered = x - mu_arr
    if components is not None:
        v_k = np.asarray(components, dtype=dtype)
        if v_k.ndim == 1:
            v_k = v_k[None, :]
        if v_k.ndim != 2 or v_k.shape[1] != dim:
            raise ValueError(f"components must have shape (k, {dim}), got {v_k.shape}")
        for r_idx in range(v_k.shape[0]):
            v = v_k[r_idx]
            if float(np.linalg.norm(v)) <= 0.0:
                continue
            proj = np.tensordot(h_centered, v, axes=([-1], [0]))
            h_centered = h_centered - proj[..., None] * v

    if not normalize:
        return h_centered.astype(dtype, copy=False)

    norms = np.linalg.norm(h_centered, axis=-1, keepdims=True)
    h_sphere = h_centered / (norms + np.asarray(float(eps), dtype=dtype))
    return h_sphere.astype(dtype, copy=False)


def debias_anisotropic_cone_np(
    embeddings: Any,
    num_pcs: int = 1,
    *,
    power_iter_steps: int = 8,
    eps: float = 1e-8,
    mu: Optional[np.ndarray] = None,
    components: Optional[np.ndarray] = None,
    normalize: bool = True,
    dtype: Any = np.float32,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Pure-NumPy Proposition 5.1 All-but-the-Top anisotropic cone debiasing.

    Matches `AllButTheTopGramHook.debias_anisotropic_cone` on `(T, D)` or `(B, T, D)` inputs
    without importing PyTorch. When `mu` (and optional `components`) are supplied, applies
    those pre-fitted parameters instead of re-fitting per batch.

    Returns `(h_sphere, stats)` where `stats` contains:
      - `mu`: `(D,)` for 2D input or `(B, D)` for 3D input
      - `V_k`: `(k_eff, D)` for 2D input or `(B, k_eff, D)` for 3D input
      - `principal_components`: `(B, max(1, k_eff), D)` matching `AllButTheTopGramHook`
      - `raw_mean_cosine`, `debiased_mean_cosine`, `unit_sphere_norm_error`,
        `debiased_centroid_norm`
    """
    arr = np.asarray(embeddings, dtype=dtype)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (T, D) or 3D (B, T, D) embeddings, got shape {arr.shape}")

    is_2d = arr.ndim == 2
    h_in = arr[None, :, :] if is_2d else arr
    batch_size, _t_len, dim = h_in.shape

    raw_cos_list: List[float] = []
    debiased_cos_list: List[float] = []
    out_batches: List[np.ndarray] = []
    mu_batches: List[np.ndarray] = []
    vk_batches: List[np.ndarray] = []
    top_pcs_batches: List[np.ndarray] = []

    for b_idx in range(batch_size):
        h_tok = h_in[b_idx]  # (T, D)
        raw_cos_list.append(_mean_off_diagonal_cosine_np(h_tok, eps=eps))

        if mu is None:
            mu_b, vk_b = fit_anisotropic_cone_np(
                h_tok,
                num_pcs=num_pcs,
                power_iter_steps=power_iter_steps,
                eps=eps,
                dtype=dtype,
            )
        else:
            mu_arr = np.asarray(mu, dtype=dtype)
            mu_b = mu_arr[b_idx] if (mu_arr.ndim == 2 and mu_arr.shape[0] == batch_size) else mu_arr.reshape(-1)
            if components is None:
                vk_b = np.zeros((0, dim), dtype=dtype)
            else:
                comp_arr = np.asarray(components, dtype=dtype)
                if comp_arr.ndim == 3 and comp_arr.shape[0] == batch_size:
                    vk_b = comp_arr[b_idx]
                elif comp_arr.ndim == 1:
                    vk_b = comp_arr[None, :]
                else:
                    vk_b = comp_arr

        h_sphere = transform_anisotropic_cone_np(
            h_tok, mu_b, vk_b, normalize=normalize, eps=eps, dtype=dtype
        )
        debiased_cos_list.append(_mean_off_diagonal_cosine_np(h_sphere, eps=eps))

        out_batches.append(h_sphere)
        mu_batches.append(mu_b)
        vk_batches.append(vk_b)
        if vk_b.shape[0] > 0:
            top_pcs_batches.append(vk_b)
        else:
            top_pcs_batches.append(np.zeros((1, dim), dtype=dtype))

    h_sphere_all = np.stack(out_batches, axis=0)
    sphere_norms = np.linalg.norm(h_sphere_all, axis=-1)
    unit_sphere_err = float(np.abs(sphere_norms - 1.0).max()) if sphere_norms.size > 0 else 0.0
    mean_vec_norm = (
        float(np.linalg.norm(h_sphere_all.mean(axis=1), axis=-1).mean())
        if h_sphere_all.size > 0
        else 0.0
    )

    mu_out = mu_batches[0] if is_2d else np.stack(mu_batches, axis=0)
    vk_out = vk_batches[0] if is_2d else np.stack(vk_batches, axis=0)

    stats: Dict[str, Any] = {
        "raw_mean_cosine": float(sum(raw_cos_list) / max(1, len(raw_cos_list))),
        "debiased_mean_cosine": float(sum(debiased_cos_list) / max(1, len(debiased_cos_list))),
        "unit_sphere_norm_error": unit_sphere_err,
        "debiased_centroid_norm": mean_vec_norm,
        "mu": mu_out,
        "V_k": vk_out,
        "principal_components": np.stack(top_pcs_batches, axis=0),
    }
    return (h_sphere_all[0] if is_2d else h_sphere_all), stats


# Attach convenient `.fit` and `.transform` accessors directly on the function object
debias_anisotropic_cone_np.fit = fit_anisotropic_cone_np  # type: ignore[attr-defined]
debias_anisotropic_cone_np.transform = transform_anisotropic_cone_np  # type: ignore[attr-defined]


class AnisotropicConeDebiaser:
    """Reusable zero-PyTorch `fit`/`transform` anisotropic cone debiaser (e.g., 384-D MiniLM)."""

    def __init__(
        self,
        num_pcs: int = 1,
        power_iter_steps: int = 8,
        eps: float = 1e-8,
        dtype: Any = np.float32,
    ) -> None:
        self.num_pcs = max(0, int(num_pcs))
        self.power_iter_steps = max(1, int(power_iter_steps))
        self.eps = float(eps)
        self.dtype = dtype
        self.mu: Optional[np.ndarray] = None
        self.V_k: Optional[np.ndarray] = None

    @property
    def is_fitted(self) -> bool:
        return self.mu is not None and self.V_k is not None

    def fit(self, embeddings: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Fits `(mu, V_k)` on `embeddings`, stores them on `self`, and returns `(mu, V_k)`."""
        mu, v_k = fit_anisotropic_cone_np(
            embeddings,
            num_pcs=self.num_pcs,
            power_iter_steps=self.power_iter_steps,
            eps=self.eps,
            dtype=self.dtype,
        )
        self.mu = mu
        self.V_k = v_k
        return mu, v_k

    def transform(self, embeddings: Any, *, normalize: bool = True) -> np.ndarray:
        """Applies stored `(mu, V_k)` to `embeddings`."""
        if not self.is_fitted or self.mu is None or self.V_k is None:
            raise RuntimeError("AnisotropicConeDebiaser must be fitted before calling transform().")
        return transform_anisotropic_cone_np(
            embeddings,
            self.mu,
            self.V_k,
            normalize=normalize,
            eps=self.eps,
            dtype=self.dtype,
        )

    def fit_transform(
        self,
        embeddings: Any,
        *,
        normalize: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fits `(mu, V_k)` and returns `(debiased_embeddings, mu, V_k)`."""
        mu, v_k = self.fit(embeddings)
        debiased = self.transform(embeddings, normalize=normalize)
        return debiased, mu, v_k


__all__ = [
    "AnisotropicConeDebiaser",
    "debias_anisotropic_cone_np",
    "fit_anisotropic_cone_np",
    "transform_anisotropic_cone_np",
]
