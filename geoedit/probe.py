"""P14 probes: capture the three internal pathways of the distilled SD-Turbo UNet and inject
spatial CFG into them.

The UNet's three candidate edit pathways are
  * ``attn2``  -- cross-attention outputs (16 layers: 64/32/16 encoder, 8 bottleneck, 16/32/64 decoder)
  * ``h-space`` -- the bottleneck ``mid_block`` output (8x8) and the decoder backbone ``up_blocks``
  * ``skip``    -- the 12 ``down_block`` residual samples (64/32/16/8)

``Capture`` records the module outputs of a **batched (src, tar) forward** so that ``h_tar - h_src``
is available for every layer at the cost of one forward per noise draw.

``BatchCFG`` does the injection in the same batched forward: at a chosen location the target half is
replaced by ``h_tar + alpha * m * (h_tar - h_src)`` (or the skip rebalancing variant
``(1-m) h_src + s m h_tar``).  Because both branches ride in one batch, this costs **no extra forward**.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .masks import gaussian_blur


# --------------------------------------------------------------------------------------- #
# capture
# --------------------------------------------------------------------------------------- #
ATTN2_PREFIX = "down_blocks"
SKIP_PREFIX = "skip"


def layer_groups() -> List[str]:
    return ["attn2_enc64", "attn2_enc32", "attn2_enc16", "attn2_mid8",
            "attn2_dec16", "attn2_dec32", "attn2_dec64"]


class Capture:
    """Record attn2 / mid_block / up_blocks / down_block-skips of one batched forward."""

    def __init__(self, unet) -> None:
        self.unet = unet
        self.store: Dict[str, torch.Tensor] = {}
        self._handles: List = []

    def _put(self, key: str, tensor: torch.Tensor) -> None:
        self.store[key] = tensor.detach()

    def __enter__(self) -> "Capture":
        for name, module in self.unet.named_modules():
            if module.__class__.__name__ == "Attention" and getattr(module, "is_cross_attention", False):
                self._handles.append(module.register_forward_hook(self._attn_hook(name)))
        self._handles.append(self.unet.mid_block.register_forward_hook(
            lambda m, i, o: self._put("mid8", o)))
        for i, block in enumerate(self.unet.up_blocks):
            self._handles.append(block.register_forward_hook(
                lambda m, inp, o, i=i: self._put(f"up{i}", o)))
        for i, block in enumerate(self.unet.down_blocks):
            self._handles.append(block.register_forward_hook(
                lambda m, inp, o, i=i: self._down_hook(i, o)))
        return self

    def _attn_hook(self, name: str):
        def hook(module, inputs, output):
            self._put(name, output)
        return hook

    def _down_hook(self, index: int, out) -> None:
        # down blocks return (hidden, res_samples); the skips are res_samples
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], (list, tuple)):
            for k, tensor in enumerate(out[1]):
                self._put(f"skip_d{index}_{k}", tensor)
        else:
            self._put(f"down{index}", out)

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


# --------------------------------------------------------------------------------------- #
# inject
# --------------------------------------------------------------------------------------- #
class BatchCFG:
    """Spatial CFG inside the UNet, applied to the target half of a (src, tar) batch.

    ``mode``: ``"mid"`` | ``"up"`` | ``"skip"``
    ``skip_scope``: ``"all"`` (all 12) or ``"deep"`` (the 16x16 / 32x32 groups)
    """

    def __init__(self, unet, mode: str, mask: torch.Tensor, alpha: float = 1.0,
                 skip_scope: str = "all", rebal: Optional[float] = None) -> None:
        self.unet = unet
        self.mode = mode
        self.mask = mask.detach().float()
        self.alpha = float(alpha)
        self.skip_scope = skip_scope
        self.rebal = rebal  # if not None -> skip_rebal with gain s
        self._handles: List = []

    def _m(self, hw_grid: int, device, dtype) -> torch.Tensor:
        m = F.interpolate(self.mask[None, None].to(device), size=(hw_grid, hw_grid),
                          mode="bilinear", align_corners=False)[0, 0]
        return m.to(dtype)

    def _mix(self, out: torch.Tensor) -> torch.Tensor:
        """Apply the CFG to the tar half (index 1) using the src half (index 0)."""
        if out.shape[0] < 2:
            return out
        src, tar = out[0:1], out[1:2]
        hw = int(round(out.shape[-1] * out.shape[-2]) ** 0.5)
        m = self._m(hw, out.device, out.dtype)[None, None]
        if self.rebal is not None:
            new = (1.0 - m) * src + float(self.rebal) * m * tar
        else:
            new = tar + self.alpha * m * (tar - src)
        return torch.cat([src, new], dim=0)

    def __enter__(self) -> "BatchCFG":
        if self.mode == "mid":
            self._handles.append(self.unet.mid_block.register_forward_hook(
                lambda m, i, o: self._mix(o)))
        elif self.mode == "up":
            for block in self.unet.up_blocks:
                self._handles.append(block.register_forward_hook(
                    lambda m, i, o: self._mix(o)))
        elif self.mode == "skip":
            for block in self.unet.up_blocks:
                self._handles.append(block.register_forward_pre_hook(self._skip_pre_hook(),
                                                                     with_kwargs=True))
        return self

    def _skip_pre_hook(self):
        def hook(module, args, kwargs):
            res = kwargs.get("res_hidden_states_tuple", args[1] if len(args) > 1 else None)
            if not isinstance(res, (list, tuple)) or len(res) == 0:
                return None
            new = []
            for tensor in res:
                if torch.is_tensor(tensor) and tensor.ndim == 4 and tensor.shape[0] >= 2:
                    size = tensor.shape[-1]
                    keep = (self.skip_scope == "all") or (size >= 16)
                    new.append(self._mix(tensor) if keep else tensor)
                else:
                    new.append(tensor)
            if "res_hidden_states_tuple" in kwargs:
                kwargs["res_hidden_states_tuple"] = tuple(new)
                return (args, kwargs)
            return ((args[0], tuple(new)) + tuple(args[2:]), kwargs)
        return hook

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


# --------------------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------------------- #
def seed_statistics(acc_vec: Dict[str, torch.Tensor], acc_sq: Dict[str, torch.Tensor], k: int,
                    mask64: torch.Tensor) -> Dict[str, Dict[str, float]]:
    """Unbiased signal/noise split of ``dh = h_tar - h_src`` across ``k`` noise draws.

    Per pixel ``S = ||mean(dh)||^2 - V/k`` and ``V = (sum ||dh_i||^2 - k ||mean||^2)/(k-1)``,
    averaged over the ground-truth object.
    """
    out: Dict[str, Dict[str, float]] = {}
    for key, vec_sum in acc_vec.items():
        sq_sum = acc_sq[key]
        mean = vec_sum / k
        mean_sq = (mean.float() ** 2).sum(dim=0)                    # (H, W)
        var = (sq_sum.float() - k * mean_sq) / max(k - 1, 1)
        sig = mean_sq - var / k
        hw = mean_sq.shape[-1]
        m = F.interpolate(mask64[None, None].float(), size=(hw, hw), mode="area")[0, 0] > 0.5
        if m.sum() < 16:
            continue
        s_val = float(sig[m].mean())
        v_val = float(var[m].clamp_min(0).mean())
        snr = s_val / (v_val + 1e-8)
        rho = s_val / (s_val + v_val + 1e-8)
        energy = F.interpolate(mean_sq[None, None].float(), size=(64, 64), mode="bilinear",
                               align_corners=False)[0, 0]
        energy = gaussian_blur(energy, 2.0)
        out[key] = {"S": s_val, "V": v_val, "SNR": snr, "rho_sig": rho,
                    "auroc": _auroc(energy, mask64), "hw": hw}
    return out


def _auroc(scores: torch.Tensor, mask64: torch.Tensor) -> float:
    from .masks import auroc
    return float(auroc(scores.flatten().float().cpu(), mask64.flatten().float().cpu()))
