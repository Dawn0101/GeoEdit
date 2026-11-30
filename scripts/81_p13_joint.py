"""P13: three routes to closing the remaining gap on the official 5-NFE base.

Experiment 1 (``adapt_e``): keep the layer-side mask wide (q40_65, so the deep attn2 boost is not
weakened) and make only the **output** mask adaptive, sized from the participation ratio of the
residual energy -- small objects should get a tight mask (high PSNR), whole-image edits a wide one.

Experiment 2 (``joint``): fuse the residual energy with the edit-token cross-attention map (peak
normalised, Laplacian-propagated through the 32x32 self-attention) before thresholding, so the
"add an object on empty ground" cases -- where ||R|| alone is uninformative -- get a seed.

Experiment 3 (``coreA_k*``): keep SCAD inside the network and additionally mix the target-attraction
term A = mu_tar^SCAD(0.75) - x_s into the core of the transport, ``u = (u_chord + k M^2 A)/(1 + k M^2)``.

Every variant is a single plateau gating on the output (never M^2 composition) and exactly 5 forwards.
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
import torch.nn.functional as F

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
          "clip_target_edit", "rho", "part_ratio", "k"]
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
    ap.add_argument("--p13-config", default="configs/p13.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--variants", default=None)
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    p13 = load_yaml(ROOT / args.p13_config)
    specs: Dict[str, dict] = {v["name"]: v for v in p13["variants"]}
    names = list(specs) if not args.variants else [n for n in args.variants.split(",") if n in specs]

    dataset = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    pool = list(range(len(dataset)))
    eval_idx = [pool[i] for i in np.linspace(0, len(pool) - 1, int(p13["n_images"]))
                .round().astype(int).tolist()]
    indices = [i for k, i in enumerate(eval_idx) if k % args.num_shards == args.shard]
    if args.limit:
        indices = indices[: args.limit]

    tag = "p13_700" if "700" in Path(args.p13_config).stem else Path(args.p13_config).stem.replace("configs/","")
    out_dir = ROOT / base["output_root"] / tag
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
    sig = float(p13["mask_sigma"])
    alpha = float(p13["scad_alpha"])
    ad = p13["adapt"]
    jc = p13["joint"]
    print(f"[p13 shard {args.shard}/{args.num_shards}] {len(indices)} images, "
          f"{len(names)} variants on {args.device}", flush=True)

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
        e_src = inlayer.edit_token_indices(ed.pipe.tokenizer, sample.src_prompt, sample.tar_prompt)

        # ---- t = 0.9, unguided ----
        z_h = float(a_h) * x_s + float(b_h) * noise
        mu_h_s = x0(ed.pipe.unet, z_h, idx(T_H), a_h, b_h, ctx_s)
        mu_h_t = x0(ed.pipe.unet, z_h, idx(T_H), a_h, b_h, ctx_t)
        R_h = mu_h_t - mu_h_s
        E_h = gaussian_blur(R_h[0].norm(dim=0), sig)
        M_h = inlayer.mask_from_spec(E_h, p13["mask_in"])

        # ---- t = 0.75: source branch, capturing the edit-token attention ----
        z_l = float(a_l) * x_s + float(b_l) * noise
        state.capture2 = True
        state.edit_idx = e_src
        mu_l_s = x0(ed.pipe.unet, z_l, idx(T_L), a_l, b_l, ctx_s)
        phi_src = torch.stack(state.acc2).mean(0) if state.acc2 else None
        state.capture2 = False
        state.acc2 = []

        # ---- t = 0.75: SCAD-guided target branch (captures attention + self-attention) ----
        state.capture2 = True
        state.capture1 = True
        inlayer.set_call(state, src_ctx=ctx_s, mask=M_h, scad="A", alpha=alpha, edit_idx=e_src)
        mu_l_t = x0(ed.pipe.unet, z_l, idx(T_L), a_l, b_l, ctx_t)
        phi_tar = torch.stack(state.acc2).mean(0) if state.acc2 else None
        attn1 = state.acc1
        state.active = False
        state.capture2 = state.capture1 = False
        state.acc2 = []
        state.acc1 = None

        R_l = mu_l_t - mu_l_s
        A_l = mu_l_t - x_s
        E_res = gaussian_blur(R_l[0].norm(dim=0), sig)
        e_res = inlayer.participation_ratio(E_res)
        if phi_src is not None and phi_tar is not None:
            phi = torch.maximum(phi_src, phi_tar).to(E_res.device)
            phi = phi / phi.max().clamp_min(1e-8)
            if attn1 is not None:
                g = int(round(attn1.shape[0] ** 0.5))
                m0 = F.interpolate(phi[None, None], size=(g, g), mode="bilinear",
                                   align_corners=False)[0, 0].reshape(-1)
                prop = torch.mv(attn1.float(), m0.float())
                s32 = ((1 - float(jc["beta_lap"])) * m0 + float(jc["beta_lap"]) * prop)
                phi_w = F.interpolate(s32.reshape(1, 1, g, g), size=(64, 64), mode="bilinear",
                                      align_corners=False)[0, 0]
            else:
                phi_w = phi
            phi_w = (phi_w - phi_w.min()) / (phi_w.max() - phi_w.min() + 1e-8)
            E_res_n = (E_res - E_res.min()) / (E_res.max() - E_res.min() + 1e-8)
            E_joint = torch.maximum(E_res_n, float(jc["lambda_phi"]) * phi_w)
        else:
            E_joint = E_res / E_res.max().clamp_min(1e-8)

        rows = []
        for name in todo:
            spec = specs[name]
            joint = bool(spec.get("joint", False))
            k = float(spec.get("k", 0.0))
            use_phi = bool(spec.get("use_phi", False))
            E_use = E_joint if joint else E_res
            if use_phi:
                E_use = E_joint if joint else E_res
                E_use = phi_w if phi_src is not None and phi_tar is not None else E_res
            M_in = inlayer.mask_from_spec(E_h, p13["mask_in"]) if name not in ("joint", "joint_coreA_k05") \
                else inlayer.mask_from_spec(E_h, None)
            if use_phi and phi_src is not None and phi_tar is not None:
                M_in = inlayer.mask_from_spec(phi_w, None)
            # output mask
            mode = spec.get("mask_out", "fixed")
            if mode == "adapt":
                rho = inlayer.adaptive_rho(inlayer.participation_ratio(E_use), ad["rho0"], ad["a_rho"],
                                           ad["e0"], ad["rho_min"], ad["rho_max"])
                wid = float(spec["width"]) if "width" in spec else float(ad["width"])
                M_out = inlayer.plateau_at_area(E_use, rho, wid)
            elif mode == "adapt_e":
                rho = inlayer.adaptive_rho(e_res, ad["rho0"], ad["a_rho"], ad["e0"], ad["rho_min"],
                                           ad["rho_max"])
                M_out = inlayer.plateau_at_area(E_res, rho, float(ad["width"]))
            elif mode == "joint":
                rho = 0.47
                M_out = inlayer.plateau_at_area(E_joint, rho, float(ad["width"]))
            elif mode == "area":
                rho = float(spec.get("rho", 0.47))
                M_out = inlayer.plateau_at_area(E_use, rho, float(spec.get("width", 0.20)))
            else:
                rho = 0.47
                M_out = inlayer.mask_from_spec(E_use, None) if use_phi \
                    else inlayer.mask_from_spec(E_res, None)

            dz = float(spec.get("deadzone", 0.0))
            if dz > 0:
                M_out = ((M_out - dz) / (1.0 - dz)).clamp(0.0, 1.0)
            u = W_H * R_h + (1.0 - W_H) * R_l
            if k > 0:
                core = (M_in ** 2).unsqueeze(0)
                u = (u + k * core * A_l) / (1.0 + k * core)
            y = x_s + u
            inlayer.set_call(state, src_ctx=ctx_s, mask=M_in, scad="A", alpha=alpha)
            prox = x0(ed.pipe.unet, float(a_c) * y + float(b_c) * noise, idx(T_C), a_c, b_c, ctx_t)
            state.active = False
            out = (1.0 - M_out) * x_s + M_out * prox
            rows.append({"image_id": sample.image_id, "category": sample.category,
                         "variant": name, "nfe": 5,
                         "mask_area": float((M_out > 0.5).float().mean()),
                         "mask_iou": inlayer.mask_iou(M_out, gt),
                         "mask_in": float(M_out[gt].mean()) if bool(gt.any()) else 0.0,
                         "mask_out": float(M_out[~gt].mean()) if bool((~gt).any()) else 0.0,
                         "rho": rho, "part_ratio": e_res, "k": k, "_latent": out})
            rows[-1]["mask_area"] = float((M_out > 0.5).float().mean())
            rows[-1]["mask_out"] = float(M_out[~gt].mean()) if bool((~gt).any()) else 0.0
        decoded = [ed.decode(r["_latent"])[0] for r in rows]
        source = np.asarray(sample.image())
        scored = metrics.evaluate_many(source, decoded, sample.mask512, sample.src_prompt,
                                       sample.tar_prompt, chunk=4)
        for r, s, img in zip(rows, scored, decoded):
            r.update({k: s[k] for k in SCORE_KEYS})
            r.pop("_latent")
            if args.dump:
                from PIL import Image
                d = ROOT / "cache" / "images" / "p13" / r["variant"]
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
    print(f"[p13 shard {args.shard}] done={processed} in "
          f"{(time.perf_counter() - start) / 60:.1f} min ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
