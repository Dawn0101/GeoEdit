"""Q1 experiment 3: is a higher SNR actually better? -- pushing V to zero vs lifting S.

Using the cached eight seeds we build controlled fields

    u(a_S, a_V) = a_S * ubar_8 + a_V * (u^(1) - ubar_8)

so that (1, 1) reproduces the single-sample chord field exactly (asserted), and sweep three families:

  line1  drop_V_raw_norm   a_S = 1, a_V down to 0, no length compensation
  line2a drop_V_keep_norm  same sweep, global norm restored to ||u^(1)||
  line2b drop_V_in_mask    same sweep, norm restored inside the mask only, background zeroed
  line3a boost_S_global    a_V = 1, a_S up, global
  line3b boost_S_in_mask   a_S up inside the mask only

Every point is evaluated both raw (decode(x_s + u)) and with the official prox at t_c = 0.3 with the
prox noise pinned to seed 42 for the whole sweep.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geoedit.chord import ChordEditor  # noqa: E402
from geoedit.data import PIEDataset  # noqa: E402
from geoedit.io_utils import append_rows, load_yaml, now  # noqa: E402
from geoedit.metrics import PieMetrics  # noqa: E402
from geoedit.q1 import laplacian_var_in  # noqa: E402

FIELDS = ["image_id", "category", "mode", "line", "param", "alpha_S", "alpha_V", "eff_snr_mult",
          "norm_ratio_in", "mse_unedit", "psnr_unedit", "lpips_unedit", "struct_dist",
          "clip_target_edit", "delta_clip", "laplacian_var_in"]
A_V = [1.5, 1.25, 1.0, 0.75, 0.5, 0.25, 0.0]
A_S = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def sweep_points():
    pts = [(1.0, v, "line1") for v in A_V]
    pts += [(1.0, v, "line2a") for v in A_V]
    pts += [(1.0, v, "line2b") for v in A_V]
    pts += [(s, 1.0, "line3a") for s in A_S]
    pts += [(s, 1.0, "line3b") for s in A_S]
    return pts


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    dataset = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    pool = list(range(len(dataset)))
    eval_idx = [pool[i] for i in np.linspace(0, len(pool) - 1, 200).round().astype(int).tolist()]
    mine = [i for k, i in enumerate(eval_idx) if k % args.num_shards == args.shard]
    if args.n < len(eval_idx):
        mine = mine[: max(1, args.n // args.num_shards)]

    ed = ChordEditor(device=args.device)
    metrics = PieMetrics(device=args.device)
    cache = ROOT / "results" / "q1" / "cache"
    csv_path = ROOT / "results" / "q1" / f"exp3_shard{args.shard}.csv"
    pts = sweep_points()
    print(f"[exp3 shard {args.shard}/{args.num_shards}] {len(mine)} images x {len(pts)} points",
          flush=True)

    for count, index in enumerate(mine):
        sample = dataset[index]
        d = torch.load(cache / f"{sample.image_id}.pt", weights_only=False)
        x_s = d["x_s"].to(args.device).float()
        u1 = d["u_chord"][0].to(args.device).float()
        ubar = d["u_chord"].mean(dim=0).to(args.device).float()
        noise_part = u1 - ubar
        mask = (d["mask64"] > 0.5).to(args.device)
        noise = ed.pipe._prepare_noise_list(x_s, 42, 1)[0].float()
        ctx_t = ed.encode_prompt(sample.tar_prompt)
        source = np.asarray(sample.image())
        recon = ed.decode(x_s[None])[0]
        clip_recon = float(metrics.evaluate_many(source, [recon], sample.mask512, sample.src_prompt,
                                                 sample.tar_prompt, chunk=1)[0]["clip_target_edit"])
        # sanity: (1,1) must reproduce u^(1)
        assert torch.allclose(1.0 * ubar + 1.0 * noise_part, u1, atol=1e-6)
        norm1_in = float(u1[:, mask].norm())

        rows, decoded = [], []
        for a_s, a_v, line in pts:
            u = a_s * ubar + a_v * noise_part
            if line in ("line2a",):
                u = u * (float(u1.norm()) / (float(u.norm()) + 1e-8))
            elif line in ("line2b", "line3b"):
                u = u.clone()
                u[:, ~mask] = 0.0
                if line == "line2b":
                    u[:, mask] = u[:, mask] * (norm1_in / (float(u[:, mask].norm()) + 1e-8))
            eff = a_s ** 2 / ((1 / 8) * a_s ** 2 + (7 / 8) * a_v ** 2)
            nr = float(u[:, mask].norm()) / (norm1_in + 1e-8)
            for mode in ("raw", "with_prox"):
                lat = (x_s + u)[None] if mode == "raw" else ed.prox((x_s + u)[None], ctx_t, noise)
                decoded.append(lat)
                rows.append({"mode": mode, "line": line, "param": round(a_v if line.startswith(
                    "line1") or line.startswith("line2") else a_s, 3),
                    "alpha_S": a_s, "alpha_V": a_v, "eff_snr_mult": eff, "norm_ratio_in": nr})
        imgs = [ed.decode(lat)[0] for lat in decoded]
        scored = metrics.evaluate_many(source, imgs, sample.mask512, sample.src_prompt,
                                       sample.tar_prompt, chunk=6)
        out_rows = []
        for row, img, sc in zip(rows, imgs, scored):
            out_rows.append({"image_id": sample.image_id, "category": sample.category, **row,
                             **{k: sc[k] for k in ("mse_unedit", "psnr_unedit", "lpips_unedit",
                                                   "struct_dist", "clip_target_edit")},
                             "delta_clip": float(sc["clip_target_edit"]) - clip_recon,
                             "laplacian_var_in": laplacian_var_in(img, sample.mask512)})
        append_rows(csv_path, out_rows, FIELDS)
        if (count + 1) % 10 == 0:
            print(f"  {count + 1}/{len(mine)}", flush=True)
    print(f"[exp3 shard {args.shard}] done ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
