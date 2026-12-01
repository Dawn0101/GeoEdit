"""P14 / experiment 2: outside-the-UNet vs three inside locations, at a fixed 5-forward budget.

All variants share: official ChordEdit transport at t=0.9 / 0.75 and prox at t_c=0.3, the q40_65
plateau as the single output gate, seed-42 noise, 5 UNet forwards per image.

Inside-the-network variants exploit the fact that the source and target branches can be run as **one
batch of two**: at the chosen location the target half is rewritten from the source half, which costs
no extra forward at all.  That is what makes an honest comparison with the outside-the-network
controls possible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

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
from geoedit.metrics import PieMetrics  # noqa: E402

FIELDS = ["image_id", "category", "variant", "group", "nfe", "mask_area", "mask_in", "mask_out",
          "psnr_unedit", "lpips_unedit", "ssim_unedit", "struct_dist", "struct_dist_unedit",
          "clip_target_edit", "extra"]
SCORE_KEYS = FIELDS[8:14]
T_H, T_L, T_C = 0.9, 0.75, 0.3
W_H = 0.15 / 1.05


@torch.no_grad()
def x0_of(x, b, a, v):
    """x0 = x + (b/a)(eps - v)  for the eps-prediction SD-Turbo UNet."""
    return x + (float(b) / float(a)) * (EPS_HOLDER["eps"] - v)


EPS_HOLDER = {"eps": None}


@torch.no_grad()
def run_variant(ed, state, spec, x_s, ctx_s, ctx_t, noise, idx, alphas):
    """Return (latent, mask, extra) for one variant; the cost is 5 sample-forwards in every case."""
    a_h, b_h, a_l, b_l, a_c, b_c = alphas
    sq = lambda t: t[0] if t.dim() == 4 else t
    kind = spec["kind"]
    scad = spec.get("scad")           # None | "field" | "prox" | "both"
    batched = kind in ("mid", "up", "skip")
    unet = ed.pipe.unet
    t_h = torch.full((1,), idx(T_H), device=x_s.device, dtype=torch.long)
    t_l = torch.full((1,), idx(T_L), device=x_s.device, dtype=torch.long)
    z_h = float(a_h) * x_s + float(b_h) * noise
    z_l = float(a_l) * x_s + float(b_l) * noise
    state.active = False

    if batched:
        pair = lambda z: torch.cat([z, z], dim=0)
        ctx2 = torch.cat([ctx_s, ctx_t], dim=0)
        v = unet(sample=pair(z_h), timestep=t_h.repeat(2), encoder_hidden_states=ctx2,
                 return_dict=False)[0]
        R_h = sq((v[0] - v[1]) * (float(b_h) / float(a_h)))
        M_h = inlayer.plateau_mask(gaussian_blur(R_h.norm(dim=0), 2.0), 0.40, 0.65)
        cfg = probe.BatchCFG(unet, kind, M_h, alpha=float(spec.get("alpha", 1.0)),
                             skip_scope=spec.get("scope", "all"), rebal=spec.get("rebal"))
        with cfg:
            v_l = unet(sample=pair(z_l), timestep=t_l.repeat(2), encoder_hidden_states=ctx2,
                       return_dict=False)[0]
        R_l = sq((v_l[0] - v_l[1]) * (float(b_l) / float(a_l)))
    else:
        vs = unet(sample=z_h, timestep=t_h, encoder_hidden_states=ctx_s, return_dict=False)[0]
        vt = unet(sample=z_h, timestep=t_h, encoder_hidden_states=ctx_t, return_dict=False)[0]
        R_h = sq((vs - vt) * (float(b_h) / float(a_h)))
        M_h = inlayer.plateau_mask(gaussian_blur(R_h.norm(dim=0), 2.0), 0.40, 0.65)
        if scad in ("field", "both"):
            inlayer.set_call(state, src_ctx=ctx_s, mask=M_h, scad="A", alpha=1.0)
        vs = unet(sample=z_l, timestep=t_l, encoder_hidden_states=ctx_s, return_dict=False)[0]
        vt = unet(sample=z_l, timestep=t_l, encoder_hidden_states=ctx_t, return_dict=False)[0]
        state.active = False
        R_l = sq((vs - vt) * (float(b_l) / float(a_l)))

    vt_sq = sq(vt) if not batched else sq(v_l[1:2])
    mu_tar = x_s + (float(b_l) / float(a_l)) * (noise - vt_sq)
    A_l = mu_tar - x_s
    M_l = inlayer.plateau_mask(gaussian_blur(R_l.norm(dim=0), 2.0), 0.40, 0.65)

    chord = W_H * R_h + (1.0 - W_H) * R_l
    if kind == "external_lambda":
        u = float(spec["lam"]) * chord
    elif kind == "external_asym":
        u = 0.5 * chord + 1.0 * A_l
    else:
        u = chord

    y = x_s + u
    if scad in ("prox", "both"):
        inlayer.set_call(state, src_ctx=ctx_s, mask=M_l, scad="A", alpha=1.0)
    v_c = unet(sample=float(a_c) * y + float(b_c) * noise,
               timestep=torch.full((1,), idx(T_C), device=x_s.device, dtype=torch.long),
               encoder_hidden_states=ctx_t, return_dict=False)[0]
    state.active = False
    prox = y + (float(b_c) / float(a_c)) * (noise - v_c)
    out = (1.0 - M_l) * x_s + M_l * prox
    extra = f"lam={spec['lam']}" if spec.get("lam") else (
        f"alpha={spec.get('alpha')}" if spec.get("alpha") else (
            f"rebal={spec.get('rebal')}" if spec.get("rebal") else ""))
    return out, M_l, extra


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--p14-config", default="configs/p14.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--variants", default=None)
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    p14 = load_yaml(ROOT / args.p14_config)
    specs: Dict[str, dict] = {v["name"]: v for v in p14["variants"]}
    names = list(specs) if not args.variants else [n for n in args.variants.split(",") if n in specs]

    dataset = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    pool = list(range(len(dataset)))
    eval_idx = [pool[i] for i in np.linspace(0, len(pool) - 1, int(p14["n_images"]))
                .round().astype(int).tolist()]
    indices = [i for k, i in enumerate(eval_idx) if k % args.num_shards == args.shard]
    if args.limit:
        indices = indices[: args.limit]

    out_dir = ROOT / base["output_root"] / "p14"
    (out_dir / "frontier").mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "frontier" / (f"cfg_shard{args.shard}.csv" if args.num_shards > 1
                                       else "cfg.csv")
    done = set()
    if csv_path.exists() and not args.dump:
        prev = pd.read_csv(csv_path, dtype={"image_id": str}, on_bad_lines="skip")
        done = set(zip(prev["image_id"], prev["variant"]))

    ed = ChordEditor(device=args.device)
    state = inlayer.install(ed.pipe.unet)
    metrics = PieMetrics(device=args.device)
    idx = lambda t: int(round(ed.pipe._max_unet_timestep * t))
    print(f"[p14 cfg shard {args.shard}/{args.num_shards}] {len(indices)} images, "
          f"{len(names)} variants on {args.device}", flush=True)

    for position, index in enumerate(indices):
        sample = dataset[index]
        todo = [n for n in names if (sample.image_id, n) not in done]
        if not todo:
            continue
        x_s = ed.encode(sample.image()).float()
        ctx_s, ctx_t = ed.encode_prompt(sample.src_prompt), ed.encode_prompt(sample.tar_prompt)
        noise = ed.pipe._prepare_noise_list(x_s, 42, 1)[0].float()
        alphas = (ed.pipe._get_alpha_sigma(x_s, ed.pipe._time_to_index(1, T_H, device=x_s.device)) +
                  ed.pipe._get_alpha_sigma(x_s, ed.pipe._time_to_index(1, T_L, device=x_s.device)) +
                  ed.pipe._get_alpha_sigma(x_s, ed.pipe._time_to_index(1, T_C, device=x_s.device)))
        gt = torch.from_numpy(sample.mask64 > 0.5)
        rows = []
        for name in todo:
            spec = specs[name]
            out, M, extra = run_variant(ed, state, spec, x_s, ctx_s, ctx_t, noise, idx, alphas)
            rows.append({"image_id": sample.image_id, "category": sample.category, "variant": name,
                         "group": spec.get("group", spec["kind"]), "nfe": 5,
                         "mask_area": float((M > 0.5).float().mean()),
                         "mask_in": float(M[gt].mean()) if bool(gt.any()) else 0.0,
                         "mask_out": float(M[~gt].mean()) if bool((~gt).any()) else 0.0,
                         "extra": extra, "_latent": out})
        decoded = [ed.decode(r["_latent"])[0] for r in rows]
        source = np.asarray(sample.image())
        scored = metrics.evaluate_many(source, decoded, sample.mask512, sample.src_prompt,
                                       sample.tar_prompt, chunk=4)
        for r, s, img in zip(rows, scored, decoded):
            r.update({k: s[k] for k in SCORE_KEYS})
            r.pop("_latent")
            if args.dump:
                from PIL import Image
                d = ROOT / "cache" / "images" / "p14" / r["variant"]
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(d / f"{sample.image_id}.png")
        append_rows(csv_path, rows, FIELDS)
        if (position + 1) % 10 == 0:
            print(f"  {position + 1}/{len(indices)}", flush=True)
    print(f"[p14 cfg] done ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
