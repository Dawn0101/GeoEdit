"""Token-free layer-internal masks: attn2 difference seeds + 32x32 self-attention graph Laplacian.

Nothing here ever sees a token index or a prompt string: the seeds come from the *image features*
inside the cross-attention layers of the target branch at t=0.75, and the smoothing comes from the
self-attention affinity of the decoder's 32x32 layers.  Both are read off the same 4-element forward
that computes the chord field, so the mask costs zero extra UNet forwards.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F

POS_SETS = {
    "pos1_down2": ("down_blocks.2",),
    "pos2_16x16": ("down_blocks.2", "up_blocks.1"),
    "pos3_ms_16_32": ("down_blocks.2", "up_blocks.1", "down_blocks.1"),
}
KINDS = ("branch_diff", "cfg_diff")
SELF_LAYERS = ("up_blocks.2.attentions.0.transformer_blocks.0.attn1",
               "up_blocks.2.attentions.1.transformer_blocks.0.attn1",
               "up_blocks.2.attentions.2.transformer_blocks.0.attn1")


def _heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    b, n, d = x.shape
    return x.view(b, n, heads, d // heads).permute(0, 2, 1, 3).reshape(b * heads, n, d // heads)


def _merge(x: torch.Tensor, heads: int, b: int) -> torch.Tensor:
    n, d = x.shape[1], x.shape[2]
    return x.view(b, heads, n, d).permute(0, 2, 1, 3).reshape(b, n, heads * d)


class TFState:
    def __init__(self) -> None:
        self.active = False
        self.src_ctx: Optional[torch.Tensor] = None
        self.acc: Dict[Tuple[str, str], List[torch.Tensor]] = {}
        self.self_mats: List[torch.Tensor] = []
        self.alpha = 0.0                     # optional CFG applied while extracting (for the IoU test)
        self.layers: Dict[str, str] = {}     # attn2 name -> "down_blocks.2" etc.
        self.rows = (3, 2)                   # (tar_row, src_row) of the current batch
        self.cfg_mask: Optional[torch.Tensor] = None   # (32,32) fixed mask for arch3

    def reset(self) -> None:
        self.acc = {}
        self.self_mats = []


class TFProcessor:
    """Records the token-free seeds and optionally applies the CFG (mask-free) in the same pass."""

    def __init__(self, state: TFState, name: str) -> None:
        self.state = state
        self.name = name

    @staticmethod
    def _stock(attn, hidden, enc, mask=None, **kw):
        from diffusers.models.attention_processor import AttnProcessor2_0
        return AttnProcessor2_0()(attn, hidden, enc, mask, **kw)

    @torch.no_grad()
    def _attn_with(self, attn, hidden: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        b, hw, _ = hidden.shape
        heads = attn.heads
        if ctx.shape[0] != b:
            ctx = ctx.expand(b, -1, -1)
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
        if not st.active or self.name not in st.layers or encoder_hidden_states is None:
            return stock
        tr, sr = st.rows
        if stock.shape[0] <= max(tr, sr):
            return stock
        canon = lambda t: t if t.ndim == 3 else t.flatten(2).transpose(1, 2)
        hs = canon(hidden_states)
        # both differences are computed with the *same* manual attention so that identical prompts
        # give exactly zero (the stock SDPA path differs by ~1e-3 across batch sizes)
        o_txt = self._attn_with(attn, hs, encoder_hidden_states)
        o_src = self._attn_with(attn, hs, st.src_ctx)
        b_tar = o_txt[tr:tr + 1]
        a_src = o_txt[sr:sr + 1]
        b_src = o_src[tr:tr + 1]
        group = st.layers[self.name]
        for kind, d in (("branch_diff", (b_tar - a_src).norm(dim=-1)),
                        ("cfg_diff", (b_tar - b_src).norm(dim=-1))):
            hw = d.shape[1]
            g = int(round(hw ** 0.5))
            img = d.reshape(1, 1, g, g)
            img = F.interpolate(img.float(), size=(32, 32), mode="bilinear", align_corners=False)[0, 0]
            mean = img.mean()
            if float(mean) > 1e-6:
                img = img / (mean + 1e-8)
            else:
                img = torch.zeros_like(img)
            for set_name, prefixes in POS_SETS.items():
                if any(group.startswith(p) for p in prefixes):
                    st.acc.setdefault((set_name, kind), []).append(img.detach())
        if st.alpha and st.alpha > 0:
            o = stock.clone()
            delta = stock[tr:tr + 1] - b_src
            if st.cfg_mask is not None:
                hw = delta.shape[1]
                g = int(round(hw ** 0.5))
                mm = torch.nn.functional.interpolate(st.cfg_mask[None, None].to(delta.device),
                                                     size=(g, g), mode="bilinear",
                                                     align_corners=False)[0, 0]
                mm = mm.reshape(1, hw, 1)
            else:
                mm = 1.0
            o[tr:tr + 1] = stock[tr:tr + 1] + float(st.alpha) * mm * delta
            return o
        return stock


class SelfAttnCapture:
    """Reads the head-averaged 32x32 self-attention of the decoder's attn1 (src + tar averaged)."""

    def __init__(self, state: TFState, unet) -> None:
        self.state = state
        self.unet = unet
        self.handles: List = []

    def __enter__(self) -> "SelfAttnCapture":
        for name in SELF_LAYERS:
            node = self.unet
            for part in name.split("."):
                node = getattr(node, part) if not part.isdigit() else node[int(part)]
            self.handles.append(node.register_forward_hook(self._hook()))
        return self

    def _hook(self):
        @torch.no_grad()
        def hook(module, inputs, output):
            hs = inputs[0]
            if hs.ndim == 3 and hs.shape[1] == 1024 and len(self.state.self_mats) < 3:
                heads = module.heads
                q = _heads(module.to_q(hs), heads)
                k = _heads(module.to_k(hs), heads)
                logits = torch.bmm(q.float(), k.float().transpose(1, 2)) * float(module.scale)
                probs = torch.softmax(logits, dim=-1)          # (B*H, 1024, 1024)
                h_b = probs.shape[0] // hs.shape[0]
                probs = probs.view(hs.shape[0], h_b, 1024, 1024).mean(dim=1)
                self.state.self_mats.append(((probs[2] + probs[3]) * 0.5).detach())
        return hook

    def __exit__(self, *exc) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []


def install(unet, state: TFState) -> None:
    for name, module in unet.named_modules():
        if module.__class__.__name__ == "Attention" and getattr(module, "is_cross_attention", False):
            module.processor = TFProcessor(state, name)
            for prefix in ("down_blocks.0", "down_blocks.1", "down_blocks.2", "mid_block",
                           "up_blocks.1", "up_blocks.2", "up_blocks.3"):
                if name.startswith(prefix):
                    state.layers[name] = prefix


def seeds(state: TFState) -> Dict[Tuple[str, str], torch.Tensor]:
    return {k: torch.stack(v).mean(0) for k, v in state.acc.items() if v}


def smooth_laplacian(m0: torch.Tensor, A_self: Optional[torch.Tensor], mu: float = 1.0) -> torch.Tensor:
    """``m* = (I + mu L)^{-1} m0`` with the symmetric normalised affinity of the self-attention."""
    if A_self is None:
        return m0
    W = 0.5 * (A_self + A_self.transpose(0, 1))
    d = W.sum(dim=1) + 1e-8
    dinv = d.rsqrt()
    Wn = W * dinv[:, None] * dinv[None, :]
    L = torch.eye(Wn.shape[0], device=Wn.device, dtype=Wn.dtype) - Wn
    rhs = m0.reshape(-1, 1)
    sol = torch.linalg.solve(torch.eye(L.shape[0], device=L.device, dtype=L.dtype) + mu * L, rhs)
    return sol.reshape(m0.shape)


def to_mask(m64: torch.Tensor, mode: str) -> torch.Tensor:
    m = (m64 - m64.min()) / (m64.max() - m64.min() + 1e-8)
    if mode == "norm_peak":
        return m
    lo = torch.quantile(m.flatten(), 0.40)
    hi = torch.quantile(m.flatten(), 0.65)
    return ((m - lo) / (hi - lo + 1e-8)).clamp(0, 1)


# --------------------------------------------------------------------------------------- #
# live in-layer gating (arch2): early layers gate themselves, then Down.2's mask is relayed
# --------------------------------------------------------------------------------------- #
EARLY = ("down_blocks.0", "down_blocks.1")
RELAY = ("mid_block", "up_blocks.1", "up_blocks.2", "up_blocks.3")


class LiveState(TFState):
    def __init__(self) -> None:
        super().__init__()
        self.relay_mask: Optional[torch.Tensor] = None      # 32x32 relayed from Down.2
        self.relay_hw = 32


class LiveProcessor(TFProcessor):
    """``B + alpha * m_l * (B - B_src)`` where ``m_l`` comes from the layer itself (early) or from
    the Down.2 relay (decoder).  Returns the stock output whenever the layer is not selected."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, **kw):
        st = self.state
        stock = self._stock(attn, hidden_states, encoder_hidden_states, attention_mask, **kw)
        if not st.active or self.name not in st.layers or encoder_hidden_states is None:
            return stock
        if stock.shape[0] < 4:
            return stock
        canon = lambda t: t if t.ndim == 3 else t.flatten(2).transpose(1, 2)
        hs = canon(hidden_states)
        b_tar = stock[3:4]
        with torch.no_grad():
            b_src = self._attn_with(attn, hs, st.src_ctx)[3:4]
            _src_row = self._attn_with(attn, hs, encoder_hidden_states)[2:3]
            d = (b_tar - b_src).norm(dim=-1)                     # (1, HW)
            hw = d.shape[1]
            g = int(round(hw ** 0.5))
            img = d.reshape(1, 1, g, g).float()
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            lo = torch.quantile(img.flatten(), 0.40)
            hi = torch.quantile(img.flatten(), 0.65)
            own = ((img - lo) / (hi - lo + 1e-8)).clamp(0, 1)
        group = st.layers[self.name]
        # also accumulate the seeds, so the final output mask M_TF* is available after this pass
        for kind, dmap in (("branch_diff", (b_tar - _src_row).norm(dim=-1)),
                           ("cfg_diff", (b_tar - b_src).norm(dim=-1))):
            hw_ = dmap.shape[1]
            g_ = int(round(hw_ ** 0.5))
            img_ = dmap.reshape(1, 1, g_, g_).float()
            img_ = torch.nn.functional.interpolate(img_, size=(32, 32), mode="bilinear",
                                                   align_corners=False)[0, 0]
            mu_ = img_.mean()
            img_ = img_ / (mu_ + 1e-8) if float(mu_) > 1e-6 else torch.zeros_like(img_)
            for set_name, prefixes in POS_SETS.items():
                if any(group.startswith(p) for p in prefixes):
                    st.acc.setdefault((set_name, kind), []).append(img_.detach())
        if any(group.startswith(p) for p in EARLY) or group == "down_blocks.2":
            m = own.reshape(1, hw, 1)          # own is already at this layer's grid
            if group == "down_blocks.2" and g == 16 and st.relay_mask is None:
                st.relay_mask = own.detach()
        else:
            if st.relay_mask is None:
                return stock
            m = torch.nn.functional.interpolate(st.relay_mask, size=(g, g), mode="bilinear",
                                                align_corners=False)
            m = m.reshape(1, g * g, 1)
        if not st.alpha:
            return stock
        o = stock.clone()
        o[3:4] = b_tar + float(st.alpha) * m * (b_tar - b_src)
        return o


def install_live(unet, state: LiveState) -> None:
    for name, module in unet.named_modules():
        if module.__class__.__name__ == "Attention" and getattr(module, "is_cross_attention", False):
            module.processor = LiveProcessor(state, name)
            for prefix in ("down_blocks.0", "down_blocks.1", "down_blocks.2", "mid_block",
                           "up_blocks.1", "up_blocks.2", "up_blocks.3"):
                if name.startswith(prefix):
                    state.layers[name] = prefix
