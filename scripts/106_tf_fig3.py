"""Fig3: visual mask examples (original / GT / old external mask / token-free in-layer mask / output)."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from geoedit import tokenfree as tf
from geoedit.chord import ChordEditor
from geoedit.data import PIEDataset
from geoedit.io_utils import load_yaml
from geoedit.masks import gaussian_blur

BEST = ("pos2_16x16", "branch_diff")
W_H = 0.15 / 1.05


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="deepseek_talk/12_07_tokenfree_mask_and_sota")
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    ds = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    ed = ChordEditor(device=args.device)
    st = tf.TFState(); tf.install(ed.pipe.unet, st)
    pipe = ed.pipe
    # one add, one remove, two replace/attribute
    picks = []
    for want in (1, 3, 2, 0, 5, 6):
        for i in range(len(ds)):
            if int(ds[i].category) == want:
                picks.append(i); break
    fig, axes = plt.subplots(len(picks), 5, figsize=(15, 3.0 * len(picks)), dpi=170)
    for row, index in enumerate(picks):
        s = ds[index]
        x_s = ed.encode(s.image()).float()
        cs, ct = ed.encode_prompt(s.src_prompt), ed.encode_prompt(s.tar_prompt)
        noise = pipe._prepare_noise_list(x_s, 42, 1)[0].float()
        t_s = pipe._time_to_index(1, 0.9, device=x_s.device)
        t_p = pipe._time_to_index(1, 0.75, device=x_s.device)
        a_s, b_s = pipe._get_alpha_sigma(x_s, t_s)
        a_p, b_p = pipe._get_alpha_sigma(x_s, t_p)
        torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        eps = torch.randn_like(x_s)
        z_s = a_s * x_s + b_s * eps
        z_p = a_p * x_s + b_p * eps
        batch = torch.stack([z_s, z_s, z_p, z_p], dim=1).reshape(4, *x_s.shape[1:])
        st.active, st.src_ctx, st.alpha, st.rows, st.cfg_mask = True, cs, 1.0, (3, 2), None
        st.reset()
        with tf.SelfAttnCapture(st, pipe.unet):
            out = pipe.unet(sample=batch, timestep=torch.cat([t_s, t_s, t_p, t_p], 0),
                            encoder_hidden_states=torch.cat([cs, ct, cs, ct], 0), return_dict=False)[0]
        st.active = False
        R09 = (z_s - b_s * out[1]) / a_s - (z_s - b_s * out[0]) / a_s
        R075 = (z_p - b_p * out[3]) / a_p - (z_p - b_p * out[2]) / a_p
        u = (W_H * R09 + (1 - W_H) * R075)[0]
        sd = tf.seeds(st)
        A = st.self_mats[0] if st.self_mats else None
        m = tf.smooth_laplacian(sd[BEST], A)
        m64 = torch.nn.functional.interpolate(m[None, None].float(), size=(64, 64), mode="bilinear",
                                              align_corners=False)[0, 0]
        m64 = (m64 - m64.min()) / (m64.max() - m64.min() + 1e-8)
        M_tf = tf.to_mask(m64, "norm_q40_65")
        E = gaussian_blur(u.norm(dim=0), 2.0)
        M_old = tf.to_mask(E, "norm_q40_65")
        prox = ed.prox(x_s + u.unsqueeze(0), ct, noise)
        out_tf = ed.decode((1 - M_tf) * x_s + M_tf * prox)[0]
        panels = [np.asarray(s.image()), (s.mask64 * 255).astype(np.uint8),
                  (M_old.detach().cpu().numpy() * 255).astype(np.uint8),
                  (M_tf.detach().cpu().numpy() * 255).astype(np.uint8), out_tf]
        titles = ["source", "GT mask", "old external", "token-free", "output (arch1 a=1)"]
        for col, (img, t) in enumerate(zip(panels, titles)):
            ax = axes[row, col] if len(picks) > 1 else axes[col]
            ax.imshow(img, cmap="gray" if col in (1, 2, 3) else None)
            ax.axis("off")
            if row == 0:
                ax.set_title(t, fontsize=9)
            if col == 0:
                ax.set_ylabel(f"cat {s.category}", fontsize=9)
    fig.suptitle("Q12-07 fig3: token-free in-layer mask vs the old external residual mask", fontsize=11)
    fig.tight_layout()
    out = ROOT / args.out
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig3_mask_visual_examples.{ext}", bbox_inches="tight")
    print("fig3 ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
