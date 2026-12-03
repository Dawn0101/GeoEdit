"""Q1 analysis helpers: the unbiased SNR split, region statistics and the high-frequency metric."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F


def snr_split(vec_sum: torch.Tensor, sq_sum: torch.Tensor, k: int) -> Dict[str, torch.Tensor]:
    """Per-pixel unbiased S/V from accumulators.

    ``vec_sum`` = sum_k F_k, shape (C,H,W);  ``sq_sum`` = sum_k ||F_k||^2, shape (H,W).
    Returns per-pixel maps: ``S_raw`` (may be negative), ``V``, ``SNR``, ``rho``.
    """
    mean = vec_sum / k
    mean_sq = (mean ** 2).sum(dim=0)
    var = (sq_sum - k * mean_sq) / (k - 1)
    sig = mean_sq - var / k
    sig_p = sig.clamp_min(0.0)
    var_p = var.clamp_min(0.0)
    return {"S_raw": sig, "V": var, "SNR": sig_p / (var_p + 1e-8),
            "rho": sig_p / (sig_p + var_p + 1e-12)}


def region_mean(x: torch.Tensor, region: torch.Tensor) -> float:
    """Mean of a per-pixel map over a boolean region (NaN when the region is empty)."""
    if region.sum() < 1:
        return float("nan")
    return float(x[region].float().mean())


def mask_regions(mask64: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {"in": mask64 > 0.5, "out": mask64 <= 0.5}


def image_delta_clip(out_clip: float, recon_clip: float) -> float:
    """The definition used everywhere: CLIP_edit(output, c_tar) - CLIP_edit(recon, c_tar)."""
    return float(out_clip) - float(recon_clip)


def laplacian_var_in(image: np.ndarray, mask512: np.ndarray) -> float:
    """Variance of the Laplacian inside the edit region -- the high-frequency sharpness metric."""
    g = np.asarray(image, dtype=np.float32).mean(axis=2)
    if g.shape[0] != mask512.shape[0]:
        g = np.asarray(torch.nn.functional.interpolate(
            torch.from_numpy(g)[None, None], size=mask512.shape, mode="bilinear",
            align_corners=False)[0, 0])
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    t = torch.from_numpy(g)[None, None]
    lap = F.conv2d(t, torch.from_numpy(k)[None, None], padding=1)[0, 0].numpy()
    region = mask512 > 0.5
    if region.sum() < 16:
        return float("nan")
    return float(lap[region].var())


def accum_field(acc: Dict[str, torch.Tensor], field: torch.Tensor) -> None:
    """Add one seed's field to the running accumulators."""
    if "vec" not in acc:
        acc["vec"] = torch.zeros_like(field)
        acc["sq"] = torch.zeros(field.shape[-2], field.shape[-1], device=field.device)
    acc["vec"] += field
    acc["sq"] += (field.float() ** 2).sum(dim=0)
