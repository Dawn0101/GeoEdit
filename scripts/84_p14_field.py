"""P14 / experiment 3: does an inside-the-network operation actually raise the SNR of the final
output velocity field R(0.75), and does it rotate its direction rather than scale it?

For 50 images and K=4 noise draws we compute R(0.75) = x0_tar - x0_src for four variants
(plain / attn2 SCAD / h-space CFG / skip-diff CFG), split its seed-to-seed variation into unbiased
signal and noise inside the object, and compare each variant's field to the plain one by
``cos(R_new, R_plain)`` and ``||R_new|| / ||R_plain||`` at a fixed draw (seed 42).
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

FIELDS = ["image_id", "category", "variant", "seed", "S", "V", "SNR", "rho_sig",
          "cos_vs_plain", "norm_ratio"]
T_L = 0.75
SEEDS = [42, 43, 44, 45]


@torch.no_grad()
def field_for(unet, state, kind, x_s, ctx_s, ctx_t, eps, a, b, t_idx, alpha=1.0):
    """Return (R, M) for one variant at one noise draw."""
    z = float(a) * x_s + float(b) * eps
    ts1 = torch.full((1,), t_idx, device=x_s.device, dtype=torch.long)
    state.active = False
    if kind in ("mid", "skip", "up"):
        pair = torch.cat([z, z], dim=0)
        ctx2 = torch.cat([ctx_s, ctx_t], dim=0)
        v = unet(sample=pair, timestep=ts1.repeat(2), encoder_hidden_states=ctx2, return_dict=False)[0]
        R = (v[0] - v[1]) * (float(b) / float(a))
        M = inlayer.plateau_mask(gaussian_blur(R.norm(dim=0), 2.0), 0.40, 0.65)
        with probe.BatchCFG(unet, kind, M, alpha=alpha, skip_scope="all"):
            v2 = unet(sample=pair, timestep=ts1.repeat(2), encoder_hidden_states=ctx2,
                      return_dict=False)[0]
        R = (v2[0] - v2[1]) * (float(b) / float(a))
        return R, M
    vs = unet(sample=z, timestep=ts1, encoder_hidden_states=ctx_s, return_dict=False)[0]
    vt = unet(sample=z, timestep=ts1, encoder_hidden_states=ctx_t, return_dict=False)[0]
    R = (vs[0] - vt[0]) * (float(b) / float(a))
    M = inlayer.plateau_mask(gaussian_blur(R.norm(dim=0), 2.0), 0.40, 0.65)
    if kind == "scad":
        inlayer.set_call(state, src_ctx=ctx_s, mask=M, scad="A", alpha=alpha)
        vt = unet(sample=z, timestep=ts1, encoder_hidden_states=ctx_t, return_dict=False)[0]
        state.active = False
        R = (vs[0] - vt[0]) * (float(b) / float(a))
    return R, M


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--variants", default="plain,scad,mid,skip")
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    kinds = args.variants.split(",")
    dataset = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    pool = list(range(len(dataset)))
    eval_idx = [pool[i] for i in np.linspace(0, len(pool) - 1, 200).round().astype(int).tolist()]
    indices = eval_idx[: args.n]

    ed = ChordEditor(device=args.device)
    state = inlayer.install(ed.pipe.unet)
    unet = ed.pipe.unet
    out_dir = ROOT / base["output_root"] / "p14"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "field_snr.csv"
    t_idx = int(round(ed.pipe._max_unet_timestep * T_L))
    print(f"[p14 field] {len(indices)} images x {len(SEEDS)} seeds, variants {kinds}", flush=True)

    for position, index in enumerate(indices):
        sample = dataset[index]
        x_s = ed.encode(sample.image()).float()
        ctx_s, ctx_t = ed.encode_prompt(sample.src_prompt), ed.encode_prompt(sample.tar_prompt)
        a, b = ed.pipe._get_alpha_sigma(x_s, ed.pipe._time_to_index(1, T_L, device=x_s.device))
        gt = torch.from_numpy(sample.mask64 > 0.5)
        mask64 = torch.from_numpy(sample.mask64.astype(np.float32))
        acc: Dict[str, Dict[str, torch.Tensor]] = {}
        ref: Dict[str, torch.Tensor] = {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            eps = torch.randn_like(x_s)
            for kind in kinds:
                R, M = field_for(unet, state, kind, x_s, ctx_s, ctx_t, eps, a, b, t_idx)
                if kind not in acc:
                    acc[kind] = {"vec": torch.zeros_like(R), "sq": torch.zeros(64, 64, device=R.device)}
                acc[kind]["vec"] += R
                acc[kind]["sq"] += (R.float() ** 2).sum(dim=0)
                if seed == SEEDS[0]:
                    ref[kind] = R.detach().clone()
        rows = []
        for kind in kinds:
            st = probe.seed_statistics({kind: acc[kind]["vec"].cpu()},
                                       {kind: acc[kind]["sq"].cpu()}, len(SEEDS), mask64)[kind]
            rp = ref["plain"]
            cos = 1.0 if kind == "plain" else float(
                (ref[kind].flatten() @ rp.flatten()) /
                (ref[kind].norm() * rp.norm() + 1e-8))
            ratio = 1.0 if kind == "plain" else float(ref[kind].norm() / (rp.norm() + 1e-8))
            rows.append({"image_id": sample.image_id, "category": sample.category, "variant": kind,
                         "seed": 42, "S": st["S"], "V": st["V"], "SNR": st["SNR"],
                         "rho_sig": st["rho_sig"], "cos_vs_plain": cos, "norm_ratio": ratio})
        append_rows(csv_path, rows, FIELDS)
        if (position + 1) % 10 == 0:
            print(f"  {position + 1}/{len(indices)}", flush=True)
    print(f"[p14 field] done ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
