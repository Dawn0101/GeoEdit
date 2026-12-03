"""Q1 experiment 2: edit quality vs the cached SNR statistics, plus the 1/N averaging curve.

Per image and per mode (``raw`` = decode(x_s + u) with no prox; ``with_prox`` = the official prox at
t_c=0.3 with the prox noise pinned to seed 42) this records the PIE metrics for

  * k = 1 (seed 42), and
  * the N-averaged field  ubar_N = mean_{k<=N} u^(k),  N in {1, 2, 4, 6, 8},

together with the recon baseline ``CLIP_edit(decode(x_s), c_tar)`` that defines ``delta_clip``.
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

FIELDS = ["image_id", "category", "mode", "N", "mse_unedit", "psnr_unedit", "lpips_unedit",
          "ssim_unedit", "struct_dist", "clip_target_edit", "clip_recon", "delta_clip",
          "laplacian_var_in", "u_in_norm"]
NS = [1, 2, 4, 6, 8]


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    dataset = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    ids = [dataset[i].image_id for i in range(len(dataset))]
    mine = [i for k, i in enumerate(ids) if k % args.num_shards == args.shard]
    if args.limit:
        mine = mine[: args.limit]

    ed = ChordEditor(device=args.device)
    metrics = PieMetrics(device=args.device)
    cache = ROOT / "results" / "q1" / "cache"
    out = ROOT / "results" / "q1"
    csv_path = out / f"exp2_metrics_shard{args.shard}.csv"
    print(f"[exp2 shard {args.shard}/{args.num_shards}] {len(mine)} images", flush=True)
    for count, image_id in enumerate(mine):
        path = cache / f"{image_id}.pt"
        if not path.exists():
            continue
        d = torch.load(path, weights_only=False)
        sample = dataset[image_id]
        source = np.asarray(sample.image())
        x_s = d["x_s"].to(device=args.device).float()
        u = d["u_chord"].to(device=args.device).float()
        noise = ed.pipe._prepare_noise_list(x_s, 42, 1)[0].float()
        ctx_t = ed.encode_prompt(sample.tar_prompt)

        recon = ed.decode(x_s[None])[0]
        base_score = metrics.evaluate_many(source, [recon], sample.mask512, sample.src_prompt,
                                           sample.tar_prompt, chunk=1)[0]
        clip_recon = float(base_score["clip_target_edit"])
        rows, decoded = [], []
        for N in NS:
            ubar = u[:N].mean(dim=0)
            rows.append({"mode": "raw", "N": N, "u": ubar})
            rows.append({"mode": "with_prox", "N": N, "u": ubar})
        for row in rows:
            y = (x_s + row["u"])[None]
            if row["mode"] == "raw":
                lat = y
            else:
                lat = ed.prox(y, ctx_t, noise)
            decoded.append(ed.decode(lat)[0])
        scored = metrics.evaluate_many(source, decoded, sample.mask512, sample.src_prompt,
                                       sample.tar_prompt, chunk=4)
        out_rows = []
        for row, img, sc in zip(rows, decoded, scored):
            mask_in = sample.mask512
            out_rows.append({
                "image_id": image_id, "category": sample.category, "mode": row["mode"],
                "N": row["N"], **{k: sc[k] for k in
                                  ("mse_unedit", "psnr_unedit", "lpips_unedit", "ssim_unedit",
                                   "struct_dist", "clip_target_edit")},
                "clip_recon": clip_recon,
                "delta_clip": float(sc["clip_target_edit"]) - clip_recon,
                "laplacian_var_in": laplacian_var_in(img, mask_in),
                "u_in_norm": float(row["u"][:, (d["mask64"] > 0.5).to(args.device)].norm()),
            })
        append_rows(csv_path, out_rows, FIELDS)
        if (count + 1) % 20 == 0:
            print(f"  {count + 1}/{len(mine)}", flush=True)
    print(f"[exp2 shard {args.shard}] done ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
