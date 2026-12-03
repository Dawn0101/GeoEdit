"""Q1 stage 1: build the 700-image x 8-seed field cache on the official ChordEdit pipeline.

For every image and every seed k the script runs exactly the official five forwards (two at t=0.9,
two at t=0.75, one prox at t_c=0.3) and stores four fields:

    R_09      mu_tar(0.9)  - mu_src(0.9)
    R_075     mu_tar(0.75) - mu_src(0.75)
    u_chord   0.143 R_09 + 0.857 R_075            (the ChordEdit chord velocity, pre-prox)
    dx_prox   x_prox - x_s                        (post-prox total displacement)

The prox is produced by the *official* ``ChordEditor.prox`` and the chord field is cross-checked
against the official ``_run_edit`` output (``y - x_s``), so the k=1 baseline is bit-exact by
construction while the per-seed fields stay available for the SNR analysis.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geoedit.chord import ChordEditor  # noqa: E402
from geoedit.data import PIEDataset  # noqa: E402
from geoedit.io_utils import load_yaml, now  # noqa: E402

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]
T_H, T_L = 0.9, 0.75
W_H = 0.15 / 1.05


@torch.no_grad()
def fields_for(ed, image, src_prompt, tar_prompt, seed):
    from scripts.q1_common import fields_one_seed
    d = fields_one_seed(ed, image, src_prompt, tar_prompt, seed)
    sq = lambda t: t[0].detach().cpu()
    return {"x_s": sq(d["x_s"]), "R_09": sq(d["R_09"]), "R_075": sq(d["R_075"]),
            "u_chord": sq(d["u"]), "dx_prox": sq(d["x_prox"] - d["x_s"])}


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
    out = ROOT / "results" / "q1" / "cache"
    out.mkdir(parents=True, exist_ok=True)

    ed = ChordEditor(device=args.device)
    print(f"[q1 cache shard {args.shard}/{args.num_shards}] {len(mine)} images x {len(SEEDS)} seeds",
          flush=True)
    start = time.perf_counter()
    done = 0
    for image_id in mine:
        path = out / f"{image_id}.pt"
        if path.exists():
            continue
        sample = dataset[image_id]
        image = sample.image()
        per_seed = [fields_for(ed, image, sample.src_prompt, sample.tar_prompt, s) for s in SEEDS]
        payload = {key: torch.stack([d[key] for d in per_seed], dim=0)
                   for key in ("R_09", "R_075", "u_chord", "dx_prox")}
        payload["x_s"] = per_seed[0]["x_s"]
        payload["category"] = int(sample.category)
        payload["src_prompt"] = sample.src_prompt
        payload["tar_prompt"] = sample.tar_prompt
        payload["mask64"] = torch.from_numpy(sample.mask64.astype(np.float32))
        torch.save(payload, path)
        done += 1
        if done % 10 == 0:
            el = time.perf_counter() - start
            print(f"  {done}/{len(mine)} {el / done:.1f}s/img eta "
                  f"{(len(mine) - done) * el / done / 60:.1f} min", flush=True)
    print(f"[q1 cache shard {args.shard}] done={done} in "
          f"{(time.perf_counter() - start) / 60:.1f} min ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
