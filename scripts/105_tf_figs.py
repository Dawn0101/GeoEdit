"""Token-free SOTA figures: mask IoU comparison, Pareto front, mask visual examples."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE = {"Official ChordEdit": (22.451, 22.575, "k", "*"), "ER-Chord (mu=1)": (22.467, 22.455, "gray", "P"),
        "BudEdit": (25.987, 22.420, "purple", "s"), "PreciseEdit (gamma)": (25.508, 21.862, "brown", "v"),
        "PreciseEdit (gamma=1)": (22.993, 22.960, "green", "^")}


def fig1(out: Path) -> None:
    d = pd.read_csv(out / "stage1_mask_exploration_200.csv")
    d = d[d.norm.str.startswith("norm_q40_65")]
    want = ["base_ext_res|none|norm_q40_65",
            "pos1_down2|branch_diff|norm_q40_65", "pos1_down2|branch_diff|norm_q40_65_nogl",
            "pos2_16x16|branch_diff|norm_q40_65", "pos2_16x16|branch_diff|norm_q40_65_nogl",
            "pos3_ms_16_32|branch_diff|norm_q40_65", "pos3_ms_16_32|branch_diff|norm_q40_65_nogl"]
    d = d[d.mask_name.isin(want)].set_index("mask_name").loc[[w for w in want if w in d.mask_name.values]]
    lab = [m.replace("|branch_diff|", "\n").replace("|none|", "\n").replace("|", "\n").replace("_nogl", "\n(no Laplacian)") for m in d.index]
    x = np.arange(len(d))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200)
    axes[0].bar(x - 0.27, d.iou, 0.27, label="all", color="C0")
    axes[0].bar(x, d.iou_add, 0.27, label="Add (cat 1+3)", color="C1")
    axes[0].bar(x + 0.27, d.iou_remove, 0.27, label="Remove (cat 2+4)", color="C2")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lab, fontsize=6.5)
    axes[0].set_ylabel("Mask IoU"); axes[0].legend(fontsize=8)
    axes[0].set_title("(a) localisation: external residual vs token-free layer-internal", fontsize=9)
    axes[1].bar(x, d.mask_out, color="C3")
    axes[1].set_xticks(x); axes[1].set_xticklabels(lab, fontsize=6.5)
    axes[1].set_ylabel("background leakage mask_out")
    axes[1].set_title("(b) leakage", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Q12-07 fig1: token-free in-layer masks vs the old external residual mask (200 imgs)",
                 fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig1_tokenfree_mask_iou_comparison.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig2(out: Path) -> None:
    d = pd.read_csv(out / "stage2_200_pareto_grid.csv")
    fig, ax = plt.subplots(figsize=(9, 6.2), dpi=200)
    for arch, color, lab in (("arch1", "C0", "arch1: out-gate only"),
                             ("arch2", "C1", "arch2: live in-layer gating"),
                             ("arch3", "C2", "arch3: relay from t=0.9")):
        s = d[d.arch == arch].sort_values("alpha")
        ax.plot(s.psnr_unedit, s.clip_target_edit, "o-", color=color, label=lab, ms=5)
        for _, r in s.iterrows():
            if r.alpha in (1.0,):
                ax.annotate(f"a={r.alpha:g}", (r.psnr_unedit, r.clip_target_edit),
                            textcoords="offset points", xytext=(4, 4), fontsize=7)
    for name, (p, c, color, marker) in BASE.items():
        ax.scatter(p, c, marker=marker, s=150, color=color, edgecolor="k", zorder=5, label=name)
    ax.set_xlabel("background PSNR (dB)"); ax.set_ylabel("CLIP-Edited")
    ax.set_title("Q12-07 fig2: token-free in-layer CFG vs 5-NFE baselines (200 imgs)", fontsize=11)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig2_pareto_clip_vs_psnr_200.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="deepseek_talk/12_07_tokenfree_mask_and_sota")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for fn in (fig1, fig2):
        try:
            fn(out); print(f"{fn.__name__} ok")
        except Exception as exc:      # noqa: BLE001
            print(f"{fn.__name__} skipped: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
