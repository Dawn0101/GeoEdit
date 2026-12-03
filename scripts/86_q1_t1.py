"""Q1 gate T1: does our per-seed field reconstruction reproduce the official pipeline exactly?

For 20 sampled images we run (a) the official path -- ``ChordEditor.transport`` then ``.prox`` -- and
(b) our own field reconstruction (two batched UNet calls per timestep, then the same prox), decode
both, and report the maximum absolute pixel difference.  The official path is the reference; anything
above the tolerance is a reconstruction bug, not a numerical accident.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geoedit.chord import ChordEditor  # noqa: E402
from geoedit.data import PIEDataset  # noqa: E402
from geoedit.io_utils import load_yaml  # noqa: E402
from scripts.q1_common import fields_one_seed  # noqa: E402


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    ds = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    ed = ChordEditor(device=args.device)
    worst_img, worst_lat = 0.0, 0.0
    for index in range(args.n):
        s = ds[index]
        image = s.image()
        tr = ed.transport(image, s.src_prompt, s.tar_prompt, seed=42)
        ref = ed.decode(ed.prox(tr["y"], ed.encode_prompt(s.tar_prompt), tr["noise"]))[0]
        mine = fields_one_seed(ed, image, s.src_prompt, s.tar_prompt, 42)
        got = ed.decode(mine["x_prox"])[0]
        d = np.abs(ref.astype(np.int32) - got.astype(np.int32))
        lat = float((tr["y"] - (mine["x_s"] + mine["u"])).abs().max())
        worst_img = max(worst_img, float(d.max()))
        worst_lat = max(worst_lat, lat)
        if index % 5 == 0:
            print(f"  {index}: pixel max|diff| {int(d.max())}, latent max|diff| {lat:.2e}", flush=True)
    print(f"T1 20 images: worst pixel max|diff| = {worst_img:.0f}, worst latent = {worst_lat:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
