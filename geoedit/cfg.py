"""Q3-Step2: pseudo-CFG on the Cross-Attention (attn2) output, plus per-token std rescale.

Only ``attn2`` modules are ever touched; every Res / Conv / attn1 / Skip stays stock, and the prox
step always runs with the hook disabled.  The CFG is applied on the **module output** (after ``to_out``)
of the target rows of a batched forward:

    O_raw = O_tar + alpha * m * (O_tar - O_src)
    r     = std_C(O_tar) / std_C(O_raw)
    O     = O_raw * (phi * r + (1 - phi))

``O_tar`` is produced by the stock processor, so ``alpha = 0`` and ``m = 0`` are bit-exact.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn.functional as F


class CFGState:
    def __init__(self) -> None:
        self.active = False
        self.alpha = 0.0
        self.phi = 0.0
        self.rows: Sequence[int] = ()
        self.mask: Optional[torch.Tensor] = None      # (64,64) in [0,1] or None for m == 1
        self.src_ctx: Optional[torch.Tensor] = None
        self.layers: set = set()


def _heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    b, n, d = x.shape
    return x.view(b, n, heads, d // heads).permute(0, 2, 1, 3).reshape(b * heads, n, d // heads)


def _merge(x: torch.Tensor, heads: int, b: int) -> torch.Tensor:
    n, d = x.shape[1], x.shape[2]
    return x.view(b, heads, n, d).permute(0, 2, 1, 3).reshape(b, n, heads * d)


class CFGProcessor:
    """Replaces ``attn.processor`` on the selected attn2 modules only."""

    def __init__(self, state: CFGState, name: str) -> None:
        self.state = state
        self.name = name

    @staticmethod
    def _stock(attn, hidden, enc, mask=None, **kw):
        from diffusers.models.attention_processor import AttnProcessor2_0
        return AttnProcessor2_0()(attn, hidden, enc, mask, **kw)

    @torch.no_grad()
    def _attn_with(self, attn, hidden: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """Stock attention output (incl. to_out) for one row of hidden states, with ctx."""
        b, hw, _ = hidden.shape
        heads = attn.heads
        if attn.norm_cross is not None:
            ctx = attn.norm_encoder_hidden_states(ctx)
        q = _heads(attn.to_q(hidden), heads)
        k = _heads(attn.to_k(ctx), heads)
        v = _heads(attn.to_v(ctx), heads)
        logits = torch.bmm(q.float(), k.float().transpose(1, 2)) * float(attn.scale)
        out = torch.bmm(torch.softmax(logits, dim=-1).to(q.dtype), v)
        out = _merge(out, heads, b)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out / attn.rescale_output_factor

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, **kw):
        st = self.state
        stock = self._stock(attn, hidden_states, encoder_hidden_states, attention_mask, **kw)
        if (not st.active or self.name not in st.layers or st.alpha == 0.0
                or encoder_hidden_states is None or attention_mask is not None):
            return stock
        o = stock.clone()
        for row in st.rows:
            if row >= o.shape[0]:
                continue
            h_row = hidden_states[row:row + 1] if hidden_states.ndim == 3 else None
            if h_row is None:                      # (B,C,H,W) -> (1,HW,C)
                x = hidden_states[row:row + 1]
                b, c, h, w = x.shape
                h_row = x.view(b, c, h * w).transpose(1, 2)
            o_tar = stock[row:row + 1]
            o_src = self._attn_with(attn, h_row, st.src_ctx)
            delta = o_tar - o_src
            if st.mask is not None:
                hw = o_tar.shape[1]
                g = int(round(hw ** 0.5))
                m = F.interpolate(st.mask[None, None].to(o_tar.device, o_tar.dtype),
                                  size=(g, g), mode="bilinear", align_corners=False)[0, 0]
                m = m.reshape(1, hw, 1)
            else:
                m = 1.0
            raw = o_tar + float(st.alpha) * m * delta
            if float(st.phi) > 0.0:
                std_tar = o_tar.float().std(dim=-1, keepdim=True)
                std_raw = raw.float().std(dim=-1, keepdim=True) + 1e-8
                r = std_tar / std_raw
                scale = float(st.phi) * r + (1.0 - float(st.phi))
                raw = raw * scale.to(raw.dtype)
            o[row:row + 1] = raw
        return o


def install(unet, state: CFGState) -> None:
    for name, module in unet.named_modules():
        if module.__class__.__name__ == "Attention" and getattr(module, "is_cross_attention", False):
            module.processor = CFGProcessor(state, name)


def set_layers(state: CFGState, names: Iterable[str]) -> None:
    state.layers = set(names)


def attn2_names(unet) -> List[str]:
    out = []
    for name, module in unet.named_modules():
        if module.__class__.__name__ == "Attention" and getattr(module, "is_cross_attention", False):
            out.append(name)
    return out


def layer_group(unet, group: str) -> List[str]:
    """``all16`` / ``drop_up3`` (13 layers) / ``drop_up23`` (10 layers) by module prefix."""
    names = attn2_names(unet)
    if group == "all16":
        return names
    if group == "drop_up3":
        return [n for n in names if not n.startswith("up_blocks.3")]
    if group == "drop_up23":
        return [n for n in names if not (n.startswith("up_blocks.2") or n.startswith("up_blocks.3"))]
    raise ValueError(group)
