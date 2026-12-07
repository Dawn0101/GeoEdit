"""Stage 1: explore token-free layer-internal masks (6 seeds x 2 normalisations + 2 references)."""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from geoedit import tokenfree as tf
from geoedit.chord import ChordEditor
from geoedit.data import PIEDataset
from geoedit.io_utils import append_rows, load_yaml, now
from geoedit.masks import gaussian_blur, auroc as auc_fn
from geoedit.metrics import PieMetrics
from geoedit.q1 import laplacian_var_in

COLS = ["image_id", "category", "mask_name", "set", "kind", "norm", "alpha_extract",
        "iou", "auroc", "mask_in", "mask_out", "psnr_unedit", "lpips_unedit", "struct_dist",
        "clip_target_edit", "delta_clip", "laplacian_var_in"]
W_H = 0.15 / 1.05


@torch.no_grad()
def field_and_seeds(ed, state, x_s, cs, ct, alpha, seed=42):
    pipe = ed.pipe
    t_s = pipe._time_to_index(1, 0.9, device=x_s.device)
    t_p = pipe._time_to_index(1, 0.75, device=x_s.device)
    a_s, b_s = pipe._get_alpha_sigma(x_s, t_s)
    a_p, b_p = pipe._get_alpha_sigma(x_s, t_p)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    eps = torch.randn_like(x_s)
    z_s = a_s * x_s + b_s * eps
    z_p = a_p * x_s + b_p * eps
    batch = torch.stack([z_s, z_s, z_p, z_p], dim=1).reshape(4, *x_s.shape[1:])
    state.active, state.src_ctx, state.alpha = True, cs, alpha
    state.reset()
    with tf.SelfAttnCapture(state, pipe.unet):
        out = pipe.unet(sample=batch, timestep=torch.cat([t_s, t_s, t_p, t_p], 0),
                        encoder_hidden_states=torch.cat([cs, ct, cs, ct], 0), return_dict=False)[0]
    state.active = False
    R09 = (z_s - b_s * out[1]) / a_s - (z_s - b_s * out[0]) / a_s
    R075 = (z_p - b_p * out[3]) / a_p - (z_p - b_p * out[2]) / a_p
    u = (W_H * R09 + (1 - W_H) * R075)[0]
    A = state.self_mats[0] if state.self_mats else None
    return u, tf.seeds(state), A


def build_masks(seeds, A, x_s, u):
    out = {}
    up = lambda m: torch.nn.functional.interpolate(m[None, None].float(), size=(64, 64),
                                                   mode="bilinear", align_corners=False)[0, 0]
    for (setn, kind), m0 in seeds.items():
        m_s = tf.smooth_laplacian(m0, A)
        m64 = up(m_s)
        m64 = (m64 - m64.min()) / (m64.max() - m64.min() + 1e-8)
        raw = up(m0)
        raw = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
        for norm in ("norm_q40_65", "norm_peak"):
            out[f"{setn}|{kind}|{norm}"] = (setn, kind, norm, tf.to_mask(m64, norm))
        out[f"{setn}|{kind}|norm_peak|nogl"] = (setn, kind, "norm_peak_nogl",
                                                tf.to_mask(raw, "norm_peak"))
        out[f"{setn}|{kind}|norm_q40_65|nogl"] = (setn, kind, "norm_q40_65_nogl",
                                                  tf.to_mask(raw, "norm_q40_65"))
    E = gaussian_blur(u.norm(dim=0), 2.0)
    out["base_ext_res|none|norm_q40_65"] = ("base_ext_res", "none", "norm_q40_65",
                                            tf.to_mask(E, "norm_q40_65"))
    return out


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-images", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=1.25)
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    ds = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    pool = list(range(len(ds)))
    idx = [pool[i] for i in np.linspace(0, len(pool) - 1, args.n_images).round().astype(int).tolist()]
    mine = [i for k, i in enumerate(idx) if k % args.num_shards == args.shard]
    ed = ChordEditor(device=args.device)
    st = tf.TFState(); tf.install(ed.pipe.unet, st)
    tf.set_layers = None
    metrics = PieMetrics(device=args.device)
    out_dir = ROOT / "results" / "tf"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"stage1_shard{args.shard}.csv"
    print(f"[tf stage1 shard {args.shard}] {len(mine)} images", flush=True)
    for c, index in enumerate(mine):
        s = ds[index]
        x_s = ed.encode(s.image()).float()
        cs, ct = ed.encode_prompt(s.src_prompt), ed.encode_prompt(s.tar_prompt)
        noise = ed.pipe._prepare_noise_list(x_s, 42, 1)[0].float()
        gt64 = s.mask64 > 0.5
        u, seeds, A = field_and_seeds(ed, st, x_s, cs, ct, args.alpha)
        prox = ed.prox(x_s + u.unsqueeze(0), ct, noise)
        recon = ed.decode(x_s)[0]
        src = np.asarray(s.image())
        base_clip = float(metrics.evaluate_many(src, [recon], s.mask512, s.src_prompt,
                                                s.tar_prompt, chunk=1)[0]["clip_target_edit"])
        masks = build_masks(seeds, A, x_s, u)
        names = list(masks)
        imgs, rows = [], []
        for name in names:
            setn, kind, norm, M = masks[name]
            out = (1 - M) * x_s + M * prox
            imgs.append(ed.decode(out)[0])
        scored = metrics.evaluate_many(src, imgs, s.mask512, s.src_prompt, s.tar_prompt, chunk=6)
        for name, img, sc in zip(names, imgs, scored):
            setn, kind, norm, M = masks[name]
            m = M > 0.5
            inter = (m & torch.from_numpy(gt64).to(m.device)).sum()
            union = (m | torch.from_numpy(gt64).to(m.device)).sum().clamp_min(1)
            rows.append({"image_id": s.image_id, "category": s.category, "mask_name": name,
                         "set": setn, "kind": kind, "norm": norm, "alpha_extract": args.alpha,
                         "iou": float(inter) / float(union),
                         "auroc": float(auc_fn(M.flatten().cpu(), torch.from_numpy(gt64).float().flatten())),
                         "mask_in": float(M[torch.from_numpy(gt64).to(M.device)].mean()),
                         "mask_out": float(M[~torch.from_numpy(gt64).to(M.device)].mean()),
                         **{k: sc[k] for k in ("psnr_unedit", "lpips_unedit", "struct_dist",
                                               "clip_target_edit")},
                         "delta_clip": float(sc["clip_target_edit"]) - base_clip,
                         "laplacian_var_in": laplacian_var_in(img, s.mask512)})
        append_rows(csv_path, rows, COLS)
        if (c + 1) % 10 == 0:
            print(f"  {c + 1}/{len(mine)}", flush=True)
    print(f"[tf stage1] done ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
