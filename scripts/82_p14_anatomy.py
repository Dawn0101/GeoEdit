"""P14 / experiment 1: layer-by-layer anatomy of the SD-Turbo UNet's three pathways.

For 50 images and K=4 noise draws (seeds 42..45) we run the *unguided* t=0.75 forward with the source
and target prompts batched together, capture every internal feature, and split the seed-to-seed
variation of ``dh = h_tar - h_src`` into an unbiased signal and noise part:

    V = (sum_i ||dh_i||^2 - K ||mean||^2) / (K-1),   S = ||mean||^2 - V/K

Two diagnostics per layer, both averaged inside the ground-truth object: ``SNR = S/V``,
``rho_sig = S/(S+V)``, plus the localisation AUROC of ``Gaussian(||mean dh||, 2)`` against the mask.

``theta0`` is the cosine between the **pure text difference** -- ``O(Q_tar, c_tar) - O(Q_tar, c_src)``,
computed from two forwards that share the same image latent so that Q is identical -- and the layer's
actual ``dh``; ``theta_scad`` is the same angle when SCAD is switched on, which is the direct test of
the claim that SCAD rotates the layer's change towards pure text semantics.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geoedit import inlayer, probe  # noqa: E402
from geoedit.chord import ChordEditor  # noqa: E402
from geoedit.data import PIEDataset  # noqa: E402
from geoedit.io_utils import append_rows, load_yaml, now  # noqa: E402
from geoedit.masks import gaussian_blur  # noqa: E402

FIELDS = ["image_id", "category", "layer", "group", "hw", "kind", "S", "V", "SNR", "rho_sig",
          "auroc", "theta0", "theta_scad"]
T_L = 0.75
SEEDS = [42, 43, 44, 45]


def to_chw(t: torch.Tensor) -> torch.Tensor:
    """(B,HW,C) -> (B,C,h,w), or (B,C,H,W) unchanged."""
    if t.ndim == 3:
        b, hw, c = t.shape
        g = int(round(hw ** 0.5))
        return t.transpose(1, 2).reshape(b, c, g, g)
    return t


def group_of(key: str, hw: int) -> str:
    if "attn2" in key:
        side = "enc" if key.startswith("down_blocks") else ("mid" if key.startswith("mid_block")
                                                            else "dec")
        return f"attn2_{side}{hw}"
    if key.startswith("skip"):
        return f"skip{hw}"
    if key.startswith("up"):
        return f"up{hw}"
    if key == "mid_block_out" or key == "mid8":
        return "mid8"
    return f"other{hw}"


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    dataset = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    pool = list(range(len(dataset)))
    eval_idx = [pool[i] for i in np.linspace(0, len(pool) - 1, 200).round().astype(int).tolist()]
    indices = eval_idx[: args.n]
    if args.limit:
        indices = indices[: args.limit]

    out_dir = ROOT / base["output_root"] / "p14"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "anatomy_layers.csv"
    ed = ChordEditor(device=args.device)
    state = inlayer.install(ed.pipe.unet)
    unet = ed.pipe.unet
    print(f"[p14 anatomy] {len(indices)} images x {len(SEEDS)} seeds on {args.device}", flush=True)

    for position, index in enumerate(indices):
        sample = dataset[index]
        x_s = ed.encode(sample.image()).float()
        ctx_s, ctx_t = ed.encode_prompt(sample.src_prompt), ed.encode_prompt(sample.tar_prompt)
        idx = int(round(unet.config.get("max_timestep", 999) * T_L)) if False else int(
            round(ed.pipe._max_unet_timestep * T_L))
        a_l, b_l = ed.pipe._get_alpha_sigma(x_s, ed.pipe._time_to_index(1, T_L, device=x_s.device))
        gt = torch.from_numpy(sample.mask64 > 0.5)
        mask64 = torch.from_numpy(sample.mask64.astype(np.float32))

        # accumulate over seeds
        acc_vec: Dict[str, torch.Tensor] = {}
        acc_sq: Dict[str, torch.Tensor] = {}
        theta0: Dict[str, List[float]] = {}
        theta_s: Dict[str, List[float]] = {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            eps = torch.randn_like(x_s)
            z = float(a_l) * x_s + float(b_l) * eps
            batch = torch.cat([z, z], dim=0)
            ctx = torch.cat([ctx_s, ctx_t], dim=0)
            ts2 = torch.full((2,), idx, device=z.device, dtype=torch.long)
            ts1 = torch.full((1,), idx, device=z.device, dtype=torch.long)
            state.active = False
            # (1) plain batched forward: every layer, both prompts
            with probe.Capture(unet) as cap_plain:
                v_plain = unet(sample=batch, timestep=ts2, encoder_hidden_states=ctx,
                               return_dict=False)[0]
            plain = dict(cap_plain.store)
            # the residual field of this draw (x0_tar - x0_src)
            R = (v_plain[0] - v_plain[1]) * (float(b_l) / float(a_l))
            M = inlayer.plateau_mask(gaussian_blur(R.norm(dim=0), 2.0), 0.40, 0.65)
            # (2) the same latent under the *source* prompt -> pure text difference at the same Q
            with probe.Capture(unet) as cap_src:
                unet(sample=z, timestep=ts1, encoder_hidden_states=ctx_s, return_dict=False)
            src_only = dict(cap_src.store)
            # (3) SCAD on (q40_65 plateau), capture the guided layers
            inlayer.set_call(state, src_ctx=ctx_s, mask=M, scad="A", alpha=1.0)
            with probe.Capture(unet) as cap_scad:
                unet(sample=batch, timestep=ts2, encoder_hidden_states=ctx, return_dict=False)
            state.active = False
            scad = dict(cap_scad.store)

            for key, tensor in plain.items():
                h = to_chw(tensor)
                dh = (h[1] - h[0]).float()
                if key not in acc_vec:
                    acc_vec[key] = torch.zeros_like(dh)
                    acc_sq[key] = torch.zeros(dh.shape[-2], dh.shape[-1], device=dh.device)
                acc_vec[key] += dh
                acc_sq[key] += (dh ** 2).sum(dim=0)
                if "attn2" in key and key in src_only:
                    o_tar = to_chw(tensor)[1].float()
                    o_src_ctx = to_chw(src_only[key])[0].float()
                    dO = (o_tar - o_src_ctx).flatten()
                    denom = dO.norm() * dh.flatten().norm() + 1e-8
                    theta0.setdefault(key, []).append(float(torch.dot(dO, dh.flatten()) / denom))
                    if key in scad:
                        h_s = to_chw(scad[key])
                        dhs = (h_s[1] - h_s[0]).float()
                        theta_s.setdefault(key, []).append(
                            float(torch.dot(dO, dhs.flatten()) / (dO.norm() * dhs.flatten().norm() + 1e-8)))

        stats = probe.seed_statistics({k: v.cpu() for k, v in acc_vec.items()},
                                      {k: v.cpu() for k, v in acc_sq.items()}, len(SEEDS),
                                      mask64)
        rows = []
        for key, st in stats.items():
            rows.append({"image_id": sample.image_id, "category": sample.category, "layer": key,
                         "group": group_of(key, st["hw"]), "hw": st["hw"],
                         "kind": "attn2" if "attn2" in key else ("skip" if key.startswith("skip")
                                                                 else ("up" if key.startswith("up") else "mid")),
                         **{k: st[k] for k in ("S", "V", "SNR", "rho_sig", "auroc")},
                         "theta0": float(np.mean(theta0.get(key, [np.nan]))),
                         "theta_scad": float(np.mean(theta_s.get(key, [np.nan])))})
        append_rows(csv_path, rows, FIELDS)
        if (position + 1) % 10 == 0:
            print(f"  {position + 1}/{len(indices)}", flush=True)
    print(f"[p14 anatomy] done ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
