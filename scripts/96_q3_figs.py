"""Q3 figures: region x block matrix, topological SNR profile, cross-category heatmap."""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ORDER = ["down", "mid", "skip", "up"]
BT = ["conv", "res", "skip", "att_self", "att_cross", "att_block"]
SET_COLORS = {"att_cross": "#d62728", "att_self": "#ff7f0e", "att_block": "#9467bd",
              "res": "#1f77b4", "conv": "#2ca02c", "skip": "#8c564b"}
SET_MARK = {"att_cross": "o", "att_self": "v", "att_block": "D", "res": "s",
            "conv": "^", "skip": "P"}


def fig1(out_dir: Path) -> None:
    m = pd.read_csv(out_dir / "q3_matrix_region_x_block_t075.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=200)
    for ax, col, thr, title in ((axes[0], "SNR_in_med", 1.0, "(a) SNR_in (median)"),
                                (axes[1], "rho_sig_in_med", 0.5, "(b) rho_sig (median)")):
        labels, vals, colors = [], [], []
        for region in ORDER:
            for bt in BT:
                row = m[(m.region == region) & (m.block_type == bt)]
                if row.empty:
                    continue
                labels.append(f"{region}.{bt}")
                vals.append(float(row[col].iloc[0]))
                colors.append(SET_COLORS[bt])
        x = np.arange(len(labels))
        ax.bar(x, vals, color=colors, edgecolor="k", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=7)
        ax.axhline(thr, color="r", ls="--", lw=1.2, label=f"threshold {thr}")
        ax.set_yscale("log")
        ax.set_ylabel(col)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    fig.suptitle("Q3 fig1: SNR across regions and block types (t=0.75, median over modules)",
                 fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_region_x_block_matrix.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig2(out_dir: Path) -> None:
    mods = pd.read_csv(out_dir / "q3_all_modules_ordered_t075.csv").sort_values("topo_idx")
    fig, axes = plt.subplots(3, 1, figsize=(15, 9), dpi=200, sharex=True)
    specs = [("SNR_med", "(a) SNR_in (median over 700 images)", True),
             ("rel_S_med", "(b) relative signal energy rel_S", True),
             ("auroc_med", "(c) localisation AUROC", False)]
    x = np.arange(len(mods))
    for ax, (col, title, logy) in zip(axes, specs):
        for bt in BT:
            sel = mods.block_type == bt
            if not sel.any():
                continue
            ax.scatter(x[sel], mods[col][sel], c=SET_COLORS[bt], marker=SET_MARK[bt], s=34,
                       label=bt, edgecolor="k", linewidth=0.3, zorder=3)
        if col == "SNR_med":
            ax.axhline(1.0, color="r", ls="--", lw=1.2)
        if logy:
            ax.set_yscale("log")
        ax.set_ylabel(title, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    axes[2].set_xlabel("forward topology (topo_idx)")
    axes[0].legend(fontsize=8, ncol=6, loc="upper center")
    bounds = mods.groupby("region").topo_idx.agg(["min", "max"])
    for ax in axes:
        for region, color in (("down", "#eef4ff"), ("mid", "#fff4e6"), ("skip", "#f6f6f6"),
                              ("up", "#eefaf0")):
            if region in bounds.index:
                ax.axvspan(bounds.loc[region, "min"] - 0.5, bounds.loc[region, "max"] + 0.5,
                           color=color, zorder=0)
    fig.suptitle("Q3 fig2: topological SNR profile of the SD-Turbo UNet (t=0.75)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_unet_topological_snr_profile.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig3(out_dir: Path) -> None:
    cc = pd.read_csv(out_dir / "q3_cross_category_snr_t075.csv", index_col=0)
    mods = pd.read_csv(out_dir / "q3_all_modules_ordered_t075.csv")
    attn = mods[(mods.block_type == "att_cross")].sort_values("topo_idx").module.tolist()
    others = mods[mods.block_type.isin(["res", "skip"])].sort_values("topo_idx").module.tolist()
    picks = [m for m in attn if m in cc.index] + [m for m in others if m in cc.index][:6]
    mat = cc.loc[picks, [str(c) for c in range(10)]].values.astype(float)
    fig, ax = plt.subplots(figsize=(10, 9), dpi=200)
    im = ax.imshow(np.log10(mat + 1e-3), aspect="auto", cmap="RdYlGn", vmin=-1.2, vmax=1.3)
    ax.set_xticks(range(10))
    ax.set_xticklabels([f"cat {c}" for c in range(10)])
    ax.set_yticks(range(len(picks)))
    ax.set_yticklabels([p.replace("transformer_blocks.0.", "") for p in picks], fontsize=7)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] > 1.0:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="k",
                                           lw=1.4))
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="log10(SNR_in median); black box = SNR > 1")
    ax.set_title("Q3 fig3: is S>V universal across the 10 edit categories? (t=0.75)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_universality_across_categories.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    out = ROOT / "deepseek_talk/12_04_question_3_unet_analysis"
    fig1(out); fig2(out); fig3(out)
    print("wrote fig1-3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
