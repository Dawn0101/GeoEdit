"""Q3 stage 1: per-module SNR anatomy of the SD-Turbo UNet (no guidance, no prox, no decode).

For each image we run the official 4-element batch ``[z_s, z_s, z_prev, z_prev]`` eight times (one per
seed) with ~90 read-only hooks, and keep only the accumulators.  t=0.90 and t=0.75 both come out of
the same forward, so the cost is 8 forwards per image -- 5,600 for the whole of PIE-Bench.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geoedit import q3  # noqa: E402
from geoedit.chord import ChordEditor  # noqa: E402
from geoedit.data import PIEDataset  # noqa: E402
from geoedit.io_utils import append_rows, load_yaml, now  # noqa: E402

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]
FIELDS = ["image_id", "category", "module", "t", "topo_idx", "region", "stage", "block_type",
          "hw", "channels", "S_in", "V_in", "E_act", "rel_S", "rel_V", "SNR", "rho_sig",
          "SNR_mor", "rho_mor", "auroc", "empty_mask"]


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    dataset = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    ids = [dataset[i].image_id for i in range(len(dataset))]
    mine = [i for k, i in enumerate(ids) if k % args.num_shards == args.shard]
    if args.limit:
        mine = mine[: args.limit]

    ed = ChordEditor(device=args.device)
    pipe = ed.pipe
    out = ROOT / "results" / "q3"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"per_image_shard{args.shard}.csv"
    info = q3.build_inventory(ed.pipe.unet)
    meta = {it["name"]: it for it in info}
    print(f"[q3 shard {args.shard}/{args.num_shards}] {len(mine)} images x {len(SEEDS)} seeds",
          flush=True)

    start = time.perf_counter()
    done = 0
    for image_id in mine:
        sample = dataset[image_id]
        x_s = ed.encode(sample.image()).float()
        c_s, c_t = ed.encode_prompt(sample.src_prompt), ed.encode_prompt(sample.tar_prompt)
        t_s = pipe._time_to_index(1, 0.9, device=x_s.device)
        t_p = pipe._time_to_index(1, 0.75, device=x_s.device)
        a_s, b_s = pipe._get_alpha_sigma(x_s, t_s)
        a_p, b_p = pipe._get_alpha_sigma(x_s, t_p)
        mask512 = torch.from_numpy(sample.mask512.astype("float32")).to(args.device)
        mask64 = torch.from_numpy(sample.mask64.astype("float32")).to(args.device)
        anatomy = q3.Anatomy(ed.pipe.unet, mask512)
        with anatomy:
            for seed in SEEDS:
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                eps = torch.randn_like(x_s)
                z_s = float(a_s) * x_s + float(b_s) * eps
                z_p = float(a_p) * x_s + float(b_p) * eps
                samples = torch.stack([z_s, z_s, z_p, z_p], dim=1).reshape(4, *x_s.shape[1:])
                conds = torch.cat([c_s, c_t, c_s, c_t], dim=0)
                ts = torch.cat([t_s, t_s, t_p, t_p], dim=0)
                pipe.unet(sample=samples, timestep=ts, encoder_hidden_states=conds,
                          return_dict=False)
                anatomy.k += 1
        rows = anatomy.finalize(mask64, int(sample.category))
        for row in rows:
            it = meta.get(row["module"], {"region": "skip", "stage": "skip", "block_type": "skip"})
            row.update({"image_id": image_id, "category": int(sample.category),
                        "region": it["region"], "stage": it["stage"],
                        "block_type": it["block_type"]})
            if row["module"].startswith("skip"):
                row["region"], row["block_type"] = "skip", "skip"
                hw = row["hw"]
                row["stage"] = {64: "skip.64", 32: "skip.32", 16: "skip.16", 8: "skip.8"}.get(hw, "skip")
        append_rows(csv_path, rows, FIELDS)
        del anatomy
        done += 1
        if done % 10 == 0:
            el = time.perf_counter() - start
            print(f"  {done}/{len(mine)} {el / done:.1f}s/img eta "
                  f"{(len(mine) - done) * el / done / 60:.1f} min", flush=True)
    print(f"[q3 shard {args.shard}] done={done} in "
          f"{(time.perf_counter() - start) / 60:.1f} min ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
