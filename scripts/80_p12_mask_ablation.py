"""P12: systematic ablation of the plateau mask quantiles under a fixed SCAD (alpha=1, 5 NFE).

The mask is built from the Gaussian-smoothed residual energy ``E = Gaussian(||R||_2, sigma=2)`` and
must be saturated inside the object:  ``M = clip((E - q_lo)/(q_hi - q_lo), 0, 1)``.  Here 9
configurations are compared -- seven quantile pairs plus two hyper-parameter-free mean/std variants --
with everything else held fixed (same SCAD alpha, same single gating, same 5 forwards).

Each row reports both halves of the question: how well the mask localises the ground-truth region
(area / IoU / mean inside / mean outside) and what the edit is worth (background PSNR / LPIPS /
whole-image DINO / CLIP-Edited).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geoedit import inlayer  # noqa: E402
from geoedit.chord import ChordEditor  # noqa: E402
from geoedit.data import PIEDataset  # noqa: E402
from geoedit.io_utils import append_rows, load_yaml, now  # noqa: E402
from geoedit.masks import gaussian_blur  # noqa: E402
from geoedit.metrics import PieMetrics  # noqa: E402

FIELDS = ["image_id", "category", "variant", "nfe", "mask_area", "mask_iou", "mask_in", "mask_out",
          "psnr_unedit", "lpips_unedit", "ssim_unedit", "struct_dist", "struct_dist_unedit",
          "clip_target_edit", "q_lo", "q_hi"]
SCORE_KEYS = FIELDS[8:14]
T_H, T_L, T_C = 0.9, 0.75, 0.3
W_H = 0.15 / 1.05


def x0(unet, z, t_idx, a, b, ctx):
    ts = torch.full((z.shape[0],), int(t_idx), device=z.device, dtype=torch.long)
    eps = unet(sample=z, timestep=ts, encoder_hidden_states=ctx, return_dict=False)[0]
    return (z - float(b) * eps) / float(a)


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--p12-config", default="configs/p12.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--variants", default=None)
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    p12 = load_yaml(ROOT / args.p12_config)
    specs: Dict[str, dict] = {v["name"]: v for v in p12["variants"]}
    names = list(specs) if not args.variants else [n for n in args.variants.split(",") if n in specs]

    dataset = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    pool = list(range(len(dataset)))
    eval_idx = [pool[i] for i in np.linspace(0, len(pool) - 1, int(p12["n_images"]))
                .round().astype(int).tolist()]
    indices = [i for k, i in enumerate(eval_idx) if k % args.num_shards == args.shard]
    if args.limit:
        indices = indices[: args.limit]

    out_dir = ROOT / base["output_root"] / ("p12_700" if "700" in Path(args.p12_config).stem else "p12")
    (out_dir / "frontier").mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "frontier" / (f"per_image_shard{args.shard}.csv" if args.num_shards > 1
                                       else "per_image.csv")
    done = set()
    if csv_path.exists() and not args.dump:
        prev = pd.read_csv(csv_path, dtype={"image_id": str}, on_bad_lines="skip")
        done = set(zip(prev["image_id"], prev["variant"]))

    ed = ChordEditor(device=args.device)
    state = inlayer.install(ed.pipe.unet)
    metrics = PieMetrics(device=args.device)
    sig = float(p12["mask_sigma"])
    alpha = float(p12["scad_alpha"])
    print(f"[p12 shard {args.shard}/{args.num_shards}] {len(indices)} images, "
          f"{len(names)} mask configs on {args.device}", flush=True)

    start = time.perf_counter()
    processed = 0
    for position, index in enumerate(indices):
        sample = dataset[index]
        todo = [n for n in names if (sample.image_id, n) not in done]
        if not todo:
            continue
        x_s = ed.encode(sample.image()).float()
        ctx_s, ctx_t = ed.encode_prompt(sample.src_prompt), ed.encode_prompt(sample.tar_prompt)
        noise = ed.pipe._prepare_noise_list(x_s, 42, 1)[0].float()
        idx = lambda t: int(round(ed.pipe._max_unet_timestep * t))
        a_h, b_h = ed.pipe._get_alpha_sigma(x_s, ed.pipe._time_to_index(1, T_H, device=x_s.device))
        a_l, b_l = ed.pipe._get_alpha_sigma(x_s, ed.pipe._time_to_index(1, T_L, device=x_s.device))
        a_c, b_c = ed.pipe._get_alpha_sigma(x_s, ed.pipe._time_to_index(1, T_C, device=x_s.device))
        gt = torch.from_numpy(sample.mask64 > 0.5)

        # the transport is identical for every mask config except for the guidance mask itself,
        # so the unguided part is computed once here and the guided t=0.75 call runs per config
        z_h = float(a_h) * x_s + float(b_h) * noise
        mu_h_s = x0(ed.pipe.unet, z_h, idx(T_H), a_h, b_h, ctx_s)
        mu_h_t = x0(ed.pipe.unet, z_h, idx(T_H), a_h, b_h, ctx_t)
        R_h = mu_h_t - mu_h_s
        E_h = gaussian_blur(R_h[0].norm(dim=0), sig)
        z_l = float(a_l) * x_s + float(b_l) * noise
        mu_l_s = x0(ed.pipe.unet, z_l, idx(T_L), a_l, b_l, ctx_s)

        rows = []
        for name in todo:
            spec = specs[name]
            M_h = inlayer.mask_from_spec(E_h, spec.get("mask"))
            state.active = False
            inlayer.set_call(state, src_ctx=ctx_s, mask=M_h, scad="A", alpha=alpha)
            mu_l_t = x0(ed.pipe.unet, z_l, idx(T_L), a_l, b_l, ctx_t)
            R_l = mu_l_t - mu_l_s
            E_l = gaussian_blur(R_l[0].norm(dim=0), sig)
            M_l = inlayer.mask_from_spec(E_l, spec.get("mask"))
            u = W_H * R_h + (1.0 - W_H) * R_l
            y = x_s + u
            inlayer.set_call(state, src_ctx=ctx_s, mask=M_l, scad="A", alpha=alpha)
            prox = x0(ed.pipe.unet, float(a_c) * y + float(b_c) * noise, idx(T_C), a_c, b_c, ctx_t)
            state.active = False
            out = (1.0 - M_l) * x_s + M_l * prox
            rows.append({"image_id": sample.image_id, "category": sample.category,
                         "variant": name, "nfe": 5,
                         "mask_area": float((M_l > 0.5).float().mean()),
                         "mask_iou": inlayer.mask_iou(M_l, gt),
                         "mask_in": float(M_l[gt].mean()) if bool(gt.any()) else 0.0,
                         "mask_out": float(M_l[~gt].mean()) if bool((~gt).any()) else 0.0,
                         "q_lo": float(spec["mask"].get("q_lo", float("nan"))),
                         "q_hi": float(spec["mask"].get("q_hi", float("nan"))),
                         "_latent": out})
        decoded = [ed.decode(r["_latent"])[0] for r in rows]
        source = np.asarray(sample.image())
        scored = metrics.evaluate_many(source, decoded, sample.mask512, sample.src_prompt,
                                       sample.tar_prompt, chunk=4)
        for r, s, img in zip(rows, scored, decoded):
            r.update({k: s[k] for k in SCORE_KEYS})
            r.pop("_latent")
            if args.dump:
                from PIL import Image
                d = ROOT / "cache" / "images" / "p12" / r["variant"]
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(d / f"{sample.image_id}.png")
        append_rows(csv_path, rows, FIELDS)
        processed += 1
        if processed % 5 == 0:
            torch.cuda.empty_cache()
        if processed % 10 == 0:
            el = time.perf_counter() - start
            print(f"  {position + 1}/{len(indices)} {el / processed:.1f}s/img eta "
                  f"{(len(indices) - position - 1) * el / processed / 60:.1f} min", flush=True)
    print(f"[p12 shard {args.shard}] done={processed} in "
          f"{(time.perf_counter() - start) / 60:.1f} min ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
