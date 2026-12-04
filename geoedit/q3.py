"""Q3 anatomical probes: every UNet module, its region/stage/block type and its read-only hook.

The inventory follows the task spec -- 4 regions (down / mid / up / skip) x 6 block types
(res / att_self / att_cross / att_block / conv / skip) -- and is ordered by the actual forward
execution order (``topo_idx`` is assigned the first time a module fires), so the "topological
profile" figures cannot drift from the real data flow.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .q1 import snr_split


# --------------------------------------------------------------------------------------- #
# inventory
# --------------------------------------------------------------------------------------- #
def build_inventory(unet) -> List[Dict]:
    """Return the ordered list of modules to hook: name, region, stage, block_type, hw."""
    items: List[Dict] = []

    def add(name: str, region: str, stage: str, block: str, hw: int) -> None:
        items.append({"name": name, "region": region, "stage": stage, "block_type": block,
                      "hw": hw})

    add("conv_in", "down", "down.in", "conv", 64)
    for blk, hw in ((0, 64), (1, 32), (2, 16)):
        for j in (0, 1):
            add(f"down_blocks.{blk}.resnets.{j}", "down", f"down.{blk}", "res", hw)
        for a in (0, 1):
            base = f"down_blocks.{blk}.attentions.{a}"
            add(f"{base}.transformer_blocks.0.attn1", "down", f"down.{blk}", "att_self", hw)
            add(f"{base}.transformer_blocks.0.attn2", "down", f"down.{blk}", "att_cross", hw)
            add(base, "down", f"down.{blk}", "att_block", hw)
        add(f"down_blocks.{blk}.downsamplers.0", "down", f"down.{blk}", "conv", hw // 2)
    for j in (0, 1):
        add(f"down_blocks.3.resnets.{j}", "down", "down.3", "res", 8)
    for j in (0, 1):
        add(f"mid_block.resnets.{j}", "mid", "mid", "res", 8)
    add("mid_block.attentions.0.transformer_blocks.0.attn1", "mid", "mid", "att_self", 8)
    add("mid_block.attentions.0.transformer_blocks.0.attn2", "mid", "mid", "att_cross", 8)
    add("mid_block.attentions.0", "mid", "mid", "att_block", 8)
    for blk, hw in ((0, 8), (1, 16), (2, 32), (3, 64)):
        for j in (0, 1, 2):
            add(f"up_blocks.{blk}.resnets.{j}", "up", f"up.{blk}", "res", hw)
        if blk >= 1:
            for a in (0, 1, 2):
                base = f"up_blocks.{blk}.attentions.{a}"
                add(f"{base}.transformer_blocks.0.attn1", "up", f"up.{blk}", "att_self", hw)
                add(f"{base}.transformer_blocks.0.attn2", "up", f"up.{blk}", "att_cross", hw)
                add(base, "up", f"up.{blk}", "att_block", hw)
        if blk <= 2:
            add(f"up_blocks.{blk}.upsamplers.0", "up", f"up.{blk}", "conv", hw * 2)
    add("conv_out", "up", "up.out", "conv", 64)
    return items


def resolve(unet, name: str):
    node = unet
    for part in name.split("."):
        node = getattr(node, part) if not part.isdigit() else node[int(part)]
    return node


def to_spatial(t: torch.Tensor) -> torch.Tensor:
    """(B, HW, C) -> (B, C, h, w); (B, C, H, W) unchanged."""
    if t.ndim == 3:
        b, hw, c = t.shape
        g = int(round(hw ** 0.5))
        return t.transpose(1, 2).reshape(b, c, g, g)
    return t


# --------------------------------------------------------------------------------------- #
# capture + accumulate
# --------------------------------------------------------------------------------------- #
class Anatomy:
    """Accumulate the per-module statistics of one image across K noise draws."""

    def __init__(self, unet, mask512: torch.Tensor) -> None:
        self.unet = unet
        self.items = build_inventory(unet)
        self.name2item = {it["name"]: it for it in self.items}
        self.order: Dict[str, int] = {}
        self.mask512 = mask512
        self.k = 0
        self.acc: Dict[str, Dict[str, torch.Tensor]] = {}
        self.handles: List = []
        self._skips: List[str] = []
        self.skip_sources: List[str] = []

    # -- hooks --
    def __enter__(self) -> "Anatomy":
        for it in self.items:
            module = resolve(self.unet, it["name"])
            self.handles.append(module.register_forward_hook(self._hook(it)))
        for i, block in enumerate(self.unet.down_blocks):
            self.handles.append(block.register_forward_hook(self._down_hook(i)))
        return self

    def _assign(self, key: str) -> int:
        if key not in self.order:
            self.order[key] = len(self.order)
        return self.order[key]

    def _hook(self, it: Dict):
        def hook(module, inputs, output):
            key = it["name"]
            self._assign(key)
            t = output[0] if isinstance(output, tuple) else output
            self._accumulate(key, to_spatial(t))
        return hook

    def _down_hook(self, index: int):
        def hook(module, inputs, output):
            if isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], (list, tuple)):
                for k, tensor in enumerate(output[1]):
                    key = f"skip_d{index}_{k}"
                    self._assign(key)
                    self._accumulate(key, tensor)
        return hook

    def _accumulate(self, key: str, t: torch.Tensor) -> None:
        # batch layout is [z_s src, z_s tar, z_prev src, z_prev tar]
        for tag, i_tar, i_src in (("t090", 1, 0), ("t075", 3, 2)):
            fk = f"{key}@{tag}"
            h_tar = t[i_tar].float()
            dh = h_tar - t[i_src].float()
            if fk not in self.acc:
                self.acc[fk] = {"vec": torch.zeros_like(dh), "sq": torch.zeros(
                    dh.shape[-2], dh.shape[-1], device=dh.device),
                    "tar": torch.zeros((), device=dh.device)}
            self.acc[fk]["vec"] += dh
            self.acc[fk]["sq"] += (dh ** 2).sum(dim=0)
            self.acc[fk]["tar"] += (h_tar ** 2).sum()

    def __exit__(self, *exc) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    # -- statistics --
    def finalize(self, mask64: torch.Tensor, category: int) -> List[Dict]:
        k = self.k
        rows = []
        for fk, acc in self.acc.items():
            key, tag = fk.split("@")
            mean = acc["vec"] / k
            mean_sq = (mean ** 2).sum(dim=0)
            var = (acc["sq"] - k * mean_sq) / max(k - 1, 1)
            sig = mean_sq - var / k
            sig_p, var_p = sig.clamp_min(0), var.clamp_min(0)
            c = mean.shape[0]
            hw = mean.shape[-1]
            region_mask, empty = mask_at(mask64, hw)
            s_in = float(sig_p[region_mask].mean()) / c
            v_in = float(var_p[region_mask].mean()) / c
            e_act = float(acc["tar"]) / (k * float(region_mask.sum()) * c) + 1e-12
            auroc = float("nan")
            if category < 8:
                e = F.interpolate(mean_sq[None, None].float(), size=(64, 64), mode="bilinear",
                                  align_corners=False)[0, 0]
                from .masks import gaussian_blur, auroc as _auc
                auroc = float(_auc(gaussian_blur(e, 2.0).flatten().cpu(), mask64.flatten().cpu()))
            ratio_p = (sig_p / (var_p + 1e-12))
            rho_p = sig_p / (sig_p + var_p + 1e-12)
            rows.append({"module": key, "t": tag, "hw": hw, "channels": c,
                         "SNR_mor": float(ratio_p[region_mask].mean()),
                         "rho_mor": float(rho_p[region_mask].mean()),
                         "S_in": s_in, "V_in": v_in, "E_act": e_act,
                         "rel_S": max(s_in, 0) / e_act, "rel_V": v_in / e_act,
                         "SNR": max(s_in, 0) / (v_in + 1e-12),
                         "rho_sig": max(s_in, 0) / (max(s_in, 0) + v_in + 1e-12),
                         "auroc": auroc, "topo_idx": self.order.get(key, -1),
                         "empty_mask": empty})
        return rows


def mask_at(mask64: torch.Tensor, hw: int) -> Tuple[torch.Tensor, bool]:
    """Binary foreground mask at resolution ``hw``; falls back to the peak pixel when empty."""
    if hw == 64:
        m = mask64 > 0.5
        return m, False
    s = 64 // hw
    pooled = F.avg_pool2d(mask64.float()[None, None], s, s)[0, 0]
    m = pooled > 0.5
    if m.sum() < 1:
        flat = pooled.flatten()
        m = torch.zeros_like(pooled, dtype=torch.bool)
        m.view(-1)[int(flat.argmax())] = True
        return m, True
    return m, False
