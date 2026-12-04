"""Q3-Step2 runner: Stage A (timestep) and Stage B (layer pruning x alpha x rescale).

Two modes.  ``field`` measures the chord velocity field's SNR change against the cached Q1 baseline
(100 images x 8 seeds, no prox, no decode).  ``quality`` runs the full PIE pipeline on 200 (or 700)
images: CFG-built field -> stock prox -> single q40_65 output gate -> metrics.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geoedit import cfg  # noqa: E402
from geoedit.chord import ChordEditor  # noqa: E402
from geoedit.data import PIEDataset  # noqa: E402
from geoedit.io_utils import append_rows, load_yaml, now  # noqa: E402
from geoedit.masks import gaussian_blur  # noqa: E402
from geoedit.metrics import PieMetrics  # noqa: E402
from geoedit.q1 import snr_split, region_mean  # noqa: E402

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]
W_H = 0.15 / 1.05
ROWS = {"only_09": (1,), "only_075": (3,), "both": (1, 3)}

FIELD_COLS = ["config", "stage", "group", "ts", "alpha", "phi", "mask", "image_id",
              "S_new", "V_new", "SNR_new", "rho_new", "S_old", "V_old", "SNR_old", "rho_old",
              "S_ratio", "V_ratio", "SNR_gain", "norm_ratio", "cos_vs_plain"]
QUAL_COLS = ["config", "stage", "group", "ts", "alpha", "phi", "mask", "image_id", "category",
             "psnr_unedit", "lpips_unedit", "ssim_unedit", "struct_dist", "clip_target_edit",
             "delta_clip", "laplacian_var_in", "mask_area"]


def stage_configs(stage: str) -> List[Dict]:
    out = []
    groups = ["all16", "drop_up3", "drop_up23"] if stage == "B" else ["all16"]
    alphas = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0] if stage == "B" else [0.0, 0.5, 1.0, 1.5, 2.0]
    phis = [0.0, 0.7, 1.0] if stage == "B" else [0.0, 0.7]
    tss = ["only_075"] if stage == "B" else ["only_09", "only_075", "both"]
    for ts in tss:
        for g in groups:
            for a in alphas:
                for p in phis:
                    if a == 0.0 and p != phis[0]:
                        continue          # alpha=0 is identical for every phi
                    out.append({"stage": stage, "group": g, "ts": ts, "alpha": a, "phi": p,
                                "mask": "none", "rows": ROWS[ts]})
    if stage == "A":                   # extra control: in-layer M_0.9, only_075
        for a in (1.0, 2.0):
            for p in (0.0, 0.7):
                out.append({"stage": "A", "group": "all16", "ts": "only_075", "alpha": a,
                            "phi": p, "mask": "m09", "rows": ROWS["only_075"]})
    for c in out:
        c["config"] = f"{c['ts']}|{c['group']}|a{c['alpha']}|p{c['phi']}|{c['mask']}"
    seen, uniq = set(), []
    for c in out:
        if c["config"] not in seen:
            seen.add(c["config"])
            uniq.append(c)
    return uniq


@torch.no_grad()
def build_field(ed, state, x_s, c_s, c_t, eps, alphas, cfg_spec, mask=None):
    pipe = ed.pipe
    a_s, b_s, a_p, b_p = alphas
    z_s = a_s * x_s + b_s * eps
    z_p = a_p * x_s + b_p * eps
    batch = torch.stack([z_s, z_s, z_p, z_p], dim=1).reshape(4, *x_s.shape[1:])
    state.alpha = cfg_spec["alpha"]
    state.phi = cfg_spec["phi"]
    state.rows = cfg_spec["rows"]
    state.mask = mask
    state.src_ctx = c_s
    state.active = cfg_spec["alpha"] > 0
    out = pipe.unet(sample=batch,
                    timestep=torch.cat([pipe._time_to_index(1, 0.9, device=x_s.device)] * 2 +
                                       [pipe._time_to_index(1, 0.75, device=x_s.device)] * 2, 0),
                    encoder_hidden_states=torch.cat([c_s, c_t, c_s, c_t], 0), return_dict=False)[0]
    state.active = False
    R09 = (a_s * 0 + (z_s - b_s * out[1]) / a_s) - (z_s - b_s * out[0]) / a_s
    R075 = (z_p - b_p * out[3]) / a_p - (z_p - b_p * out[2]) / a_p
    return (W_H * R09 + (1 - W_H) * R075)[0]


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--stage", choices=["A", "B"], default="A")
    ap.add_argument("--mode", choices=["field", "quality"], default="field")
    ap.add_argument("--n-images", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--only", default="", help="comma separated config substrings to keep")
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    dataset = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    pool = list(range(len(dataset)))
    if args.mode == "field":
        idx = [pool[i] for i in np.linspace(0, len(pool) - 1, 100).round().astype(int).tolist()]
    else:
        n = args.n_images or (200 if args.stage == "A" or args.stage == "B" else 700)
        idx = [pool[i] for i in np.linspace(0, len(pool) - 1, n).round().astype(int).tolist()]
    mine = [i for k, i in enumerate(idx) if k % args.num_shards == args.shard]

    ed = ChordEditor(device=args.device)
    state = cfg.CFGState()
    cfg.install(ed.pipe.unet, state)
    metrics = PieMetrics(device=args.device) if args.mode == "quality" else None
    out_dir = ROOT / "results" / "q3cfg"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.run_tag}" if args.run_tag else ""
    csv_path = out_dir / f"stage{args.stage}_{args.mode}{suffix}_shard{args.shard}.csv"
    cols = FIELD_COLS if args.mode == "field" else QUAL_COLS
    confs = stage_configs(args.stage)
    if args.only:
        keep = [k for k in args.only.split(",") if k]
        confs = [c for c in confs if any(k in c["config"] for k in keep)]
    pipe = ed.pipe
    print(f"[q3cfg {args.stage}/{args.mode} shard {args.shard}] {len(mine)} imgs x {len(confs)} configs",
          flush=True)

    start = time.perf_counter()
    for count, index in enumerate(mine):
        sample = dataset[index]
        x_s = ed.encode(sample.image()).float()
        c_s, c_t = ed.encode_prompt(sample.src_prompt), ed.encode_prompt(sample.tar_prompt)
        t_s = pipe._time_to_index(1, 0.9, device=x_s.device)
        t_p = pipe._time_to_index(1, 0.75, device=x_s.device)
        a_s, b_s = pipe._get_alpha_sigma(x_s, t_s)
        a_p, b_p = pipe._get_alpha_sigma(x_s, t_p)
        alphas = (a_s, b_s, a_p, b_p)
        mask64 = torch.from_numpy(sample.mask64.astype("float32")).to(args.device)
        m_in = mask64 > 0.5
        rows = []
        if args.mode == "field":
            cache = torch.load(ROOT / "results/q1/cache" / f"{sample.image_id}.pt", weights_only=False)
            old_u = cache["u_chord"].to(args.device).float()      # [8,4,64,64]
            old = snr_split(old_u.sum(0), (old_u ** 2).sum(1).sum(0), 8)
            S_old, V_old = region_mean(old["S_raw"], m_in), region_mean(old["V"], m_in)
            for spec in confs:
                cfg.set_layers(state, cfg.layer_group(ed.pipe.unet, spec["group"]))
                acc = {"vec": None, "sq": None}
                first = None
                for si, seed in enumerate(SEEDS):
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    eps = torch.randn_like(x_s)
                    mask = None
                    if spec["mask"] == "m09":
                        r09 = cache["R_09"][si].to(args.device).float()
                        mask = torch.clamp((gaussian_blur(r09.norm(dim=0), 2.0)
                                            - torch.quantile(gaussian_blur(r09.norm(dim=0), 2.0).flatten(), 0.40))
                                           / (torch.quantile(gaussian_blur(r09.norm(dim=0), 2.0).flatten(), 0.65)
                                              - torch.quantile(gaussian_blur(r09.norm(dim=0), 2.0).flatten(), 0.40) + 1e-8), 0, 1)
                    u = build_field(ed, state, x_s, c_s, c_t, eps, alphas, spec, mask)
                    if si == 0:
                        first = u.clone()
                    if acc["vec"] is None:
                        acc["vec"] = torch.zeros_like(u)
                        acc["sq"] = torch.zeros(64, 64, device=u.device)
                    acc["vec"] += u
                    acc["sq"] += (u ** 2).sum(0)
                new = snr_split(acc["vec"], acc["sq"], 8)
                S_new, V_new = region_mean(new["S_raw"], m_in), region_mean(new["V"], m_in)
                snr_new = max(S_new, 0) / (V_new + 1e-12)
                snr_old = max(S_old, 0) / (V_old + 1e-12)
                n_new = float(first[:, m_in].norm())
                n_old_ref = float(old_u[0][:, m_in].norm())
                cos = float((first.flatten() @ old_u[0].flatten()) /
                            (first.norm() * old_u[0].norm() + 1e-8))
                rows.append({"config": spec["config"], "stage": spec["stage"],
                             "group": spec["group"], "ts": spec["ts"], "alpha": spec["alpha"],
                             "phi": spec["phi"], "mask": spec["mask"],
                             "image_id": sample.image_id,
                             "S_new": S_new, "V_new": V_new, "SNR_new": snr_new,
                             "rho_new": max(S_new, 0) / (max(S_new, 0) + V_new + 1e-12),
                             "S_old": S_old, "V_old": V_old, "SNR_old": snr_old,
                             "rho_old": max(S_old, 0) / (max(S_old, 0) + V_old + 1e-12),
                             "S_ratio": S_new / (S_old + 1e-12),
                             "V_ratio": V_new / (V_old + 1e-12),
                             "SNR_gain": snr_new / (snr_old + 1e-12),
                             "norm_ratio": n_new / (n_old_ref + 1e-12), "cos_vs_plain": cos})
        else:
            noise = pipe._prepare_noise_list(x_s, 42, 1)[0].float()
            recon = ed.decode(x_s)[0]
            clip_recon = float(metrics.evaluate_many(np.asarray(sample.image()), [recon],
                                                     sample.mask512, sample.src_prompt,
                                                     sample.tar_prompt, chunk=1)[0]["clip_target_edit"])
            for spec in confs:
                cfg.set_layers(state, cfg.layer_group(ed.pipe.unet, spec["group"]))
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                eps = torch.randn_like(x_s)
                u = build_field(ed, state, x_s, c_s, c_t, eps, alphas, spec, None)
                u = u if u.dim() == 3 else u[0]
                E = gaussian_blur(u.norm(dim=0), 2.0)
                M = torch.clamp((E - torch.quantile(E.flatten(), 0.40)) /
                                (torch.quantile(E.flatten(), 0.65) - torch.quantile(E.flatten(), 0.40) + 1e-8), 0, 1)
                y = x_s + u.unsqueeze(0)              # (1,4,64,64)
                prox = ed.prox(y, c_t, noise)         # (1,4,64,64)
                out = (1 - M) * x_s + M * prox
                img = ed.decode(out)[0]
                sc = metrics.evaluate_many(np.asarray(sample.image()), [img], sample.mask512,
                                           sample.src_prompt, sample.tar_prompt, chunk=1)[0]
                from geoedit.q1 import laplacian_var_in
                rows.append({"config": spec["config"], "stage": spec["stage"],
                             "group": spec["group"], "ts": spec["ts"], "alpha": spec["alpha"],
                             "phi": spec["phi"], "mask": spec["mask"],
                             "image_id": sample.image_id, "category": sample.category,
                             **{k: sc[k] for k in ("psnr_unedit", "lpips_unedit", "ssim_unedit",
                                                   "struct_dist", "clip_target_edit")},
                             "delta_clip": float(sc["clip_target_edit"]) - clip_recon,
                             "laplacian_var_in": laplacian_var_in(img, sample.mask512),
                             "mask_area": float((M > 0.5).float().mean())})
        append_rows(csv_path, rows, cols)
        if (count + 1) % 5 == 0:
            el = time.perf_counter() - start
            print(f"  {count + 1}/{len(mine)} {el / (count + 1):.1f}s/img eta "
                  f"{(len(mine) - count - 1) * el / (count + 1) / 60:.1f} min", flush=True)
    print(f"[q3cfg] done ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
