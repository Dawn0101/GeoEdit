"""Stage 2: three 5-NFE architectures with the token-free mask, alpha sweep, then the 700-image table."""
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
from geoedit.metrics import PieMetrics
from geoedit.q1 import laplacian_var_in

BEST = ("pos2_16x16", "branch_diff")
COLS = ["image_id", "category", "arch", "alpha", "iou", "auroc", "mask_in", "mask_out",
        "psnr_unedit", "lpips_unedit", "ssim_unedit", "struct_dist", "clip_target_edit",
        "delta_clip", "laplacian_var_in", "mask_area"]
W_H = 0.15 / 1.05


def to_mask64(m32: torch.Tensor, A, norm="norm_q40_65"):
    m = tf.smooth_laplacian(m32, A)
    m64 = torch.nn.functional.interpolate(m[None, None].float(), size=(64, 64), mode="bilinear",
                                          align_corners=False)[0, 0]
    m64 = (m64 - m64.min()) / (m64.max() - m64.min() + 1e-8)
    return tf.to_mask(m64, norm)


@torch.no_grad()
def run_arch(ed, st, st_live, arch, alpha, x_s, cs, ct, noise, seed=42):
    pipe = ed.pipe
    t_s = pipe._time_to_index(1, 0.9, device=x_s.device)
    t_p = pipe._time_to_index(1, 0.75, device=x_s.device)
    a_s, b_s = pipe._get_alpha_sigma(x_s, t_s)
    a_p, b_p = pipe._get_alpha_sigma(x_s, t_p)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    eps = torch.randn_like(x_s)
    z_s = a_s * x_s + b_s * eps
    z_p = a_p * x_s + b_p * eps
    if arch == "arch2":
        tf.install_live(pipe.unet, st_live)
    else:
        tf.install(pipe.unet, st)
    if arch == "arch3":
        # 2 (t=0.9) + 2 (t=0.75) + 1 (prox)
        st.active, st.src_ctx, st.alpha, st.rows, st.cfg_mask = True, cs, 0.0, (1, 0), None
        st.reset()
        pipe.unet(sample=torch.cat([z_s, z_s], 0), timestep=torch.cat([t_s, t_s], 0),
                  encoder_hidden_states=torch.cat([cs, ct], 0), return_dict=False)
        m09 = to_mask64(tf.seeds(st)[BEST], None)
        st.alpha, st.rows, st.cfg_mask = alpha, (1, 0), m09
        st.reset()
        out = pipe.unet(sample=torch.cat([z_p, z_p], 0), timestep=torch.cat([t_p, t_p], 0),
                        encoder_hidden_states=torch.cat([cs, ct], 0), return_dict=False)[0]
        R075 = (z_p - b_p * out[1]) / a_p - (z_p - b_p * out[0]) / a_p
        u = R075[0]
        # masks from the t=0.75 pass are unavailable under a 2-batch; reuse m09 as M_TF*
        M = m09
        st.active = False
        return u, M
    # one 4-element batch for both timesteps
    batch = torch.stack([z_s, z_s, z_p, z_p], dim=1).reshape(4, *x_s.shape[1:])
    ctx = torch.cat([cs, ct, cs, ct], 0)
    ts = torch.cat([t_s, t_s, t_p, t_p], 0)
    live = arch == "arch2"
    st_live if live else st
    tgt = st_live if live else st
    tgt.active, tgt.src_ctx, tgt.alpha = True, cs, alpha
    tgt.rows = (3, 2)
    if hasattr(tgt, "cfg_mask"):
        tgt.cfg_mask = None
    if live:
        tgt.relay_mask = None
    tgt.reset()
    with tf.SelfAttnCapture(tgt, pipe.unet):
        if live:
            out = pipe.unet(sample=batch, timestep=ts, encoder_hidden_states=ctx, return_dict=False)[0]
        else:
            out = pipe.unet(sample=batch, timestep=ts, encoder_hidden_states=ctx, return_dict=False)[0]
    tgt.active = False
    R09 = (z_s - b_s * out[1]) / a_s - (z_s - b_s * out[0]) / a_s
    R075 = (z_p - b_p * out[3]) / a_p - (z_p - b_p * out[2]) / a_p
    u = (W_H * R09 + (1 - W_H) * R075)[0]
    sd = tf.seeds(tgt)
    A = tgt.self_mats[0] if tgt.self_mats else None
    M = to_mask64(sd[BEST], A) if BEST in sd else None
    return u, M


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-images", type=int, default=200)
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--archs", default="arch1,arch2,arch3")
    ap.add_argument("--alphas", default="0.0,0.8,1.0,1.25,1.5,1.75,2.0")
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    ds = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    pool = list(range(len(ds)))
    idx = [pool[i] for i in np.linspace(0, len(pool) - 1, args.n_images).round().astype(int).tolist()]
    mine = [i for k, i in enumerate(idx) if k % args.num_shards == args.shard]
    ed = ChordEditor(device=args.device)
    st = tf.TFState(); tf.install(ed.pipe.unet, st)
    st_live = tf.LiveState(); tf.install_live(ed.pipe.unet, st_live)
    metrics = PieMetrics(device=args.device)
    out_dir = ROOT / "results" / "tf"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.run_tag}" if args.run_tag else ""
    csv_path = out_dir / f"stage2{suffix}_shard{args.shard}.csv"
    archs = [a for a in args.archs.split(",") if a]
    alphas = [float(a) for a in args.alphas.split(",") if a]
    print(f"[tf stage2 shard {args.shard}] {len(mine)} imgs x {len(archs)}x{len(alphas)}", flush=True)
    t0 = time.perf_counter()
    for c, index in enumerate(mine):
        s = ds[index]
        x_s = ed.encode(s.image()).float()
        cs, ct = ed.encode_prompt(s.src_prompt), ed.encode_prompt(s.tar_prompt)
        noise = ed.pipe._prepare_noise_list(x_s, 42, 1)[0].float()
        gt64 = torch.from_numpy(s.mask64 > 0.5)
        src = np.asarray(s.image())
        recon = ed.decode(x_s)[0]
        base_clip = float(metrics.evaluate_many(src, [recon], s.mask512, s.src_prompt,
                                                s.tar_prompt, chunk=1)[0]["clip_target_edit"])
        rows, imgs = [], []
        for arch in archs:
            for a in alphas:
                u, M = run_arch(ed, st, st_live, arch, a, x_s, cs, ct, noise)
                if M is None:
                    M = torch.ones(64, 64, device=x_s.device)
                prox = ed.prox(x_s + u.unsqueeze(0), ct, noise)
                out = (1 - M) * x_s + M * prox
                img = ed.decode(out)[0]
                m = M > 0.5
                inter = (m & gt64.to(m.device)).sum()
                union = (m | gt64.to(m.device)).sum().clamp_min(1)
                rows.append({"image_id": s.image_id, "category": s.category, "arch": arch,
                             "alpha": a, "iou": float(inter) / float(union),
                             "auroc": float("nan"), "mask_in": float(M[gt64.to(M.device)].mean()),
                             "mask_out": float(M[~gt64.to(M.device)].mean()),
                             "mask_area": float((M > 0.5).float().mean()), "_img": img})
                imgs.append(img)
        scored = metrics.evaluate_many(src, imgs, s.mask512, s.src_prompt, s.tar_prompt, chunk=6)
        for r, sc in zip(rows, scored):
            r.pop("_img")
            r.update({k: sc[k] for k in ("psnr_unedit", "lpips_unedit", "ssim_unedit",
                                         "struct_dist", "clip_target_edit")})
            r["delta_clip"] = float(sc["clip_target_edit"]) - base_clip
        append_rows(csv_path, rows, COLS)
        if (c + 1) % 5 == 0:
            el = time.perf_counter() - t0
            print(f"  {c + 1}/{len(mine)} {el / (c + 1):.1f}s/img eta "
                  f"{(len(mine) - c - 1) * el / (c + 1) / 60:.1f} min", flush=True)
    print(f"[tf stage2] done ({now()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
