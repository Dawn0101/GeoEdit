"""Q3-Step2 figures: Stage A timesteps, Stage B layer pruning + alpha elbow, rescale stability."""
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

TS_LABEL = {"only_09": "t=0.90 only", "only_075": "t=0.75 only", "both": "both 0.90+0.75"}
GRP_LABEL = {"all16": "all 16 attn2", "drop_up3": "13 (drop Up.3)", "drop_up23": "10 (drop Up.2+3)"}
GRP_COLOR = {"all16": "C0", "drop_up3": "C1", "drop_up23": "C2"}


def fig1(out: Path) -> None:
    fa = pd.read_csv(out / "stageA_field_snr.csv")
    qa = pd.read_csv(out / "stageA_timestep_ablation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=200)
    for ts in ("only_09", "only_075", "both"):
        f = fa[(fa.ts == ts) & (fa["mask"] == "none") & (fa.phi == 0.0)].sort_values("alpha")
        q = qa[(qa.ts == ts) & (qa["mask"] == "none") & (qa.phi == 0.0)].sort_values("alpha")
        axes[0].plot(q.alpha, q.delta_clip, "o-", label=TS_LABEL[ts])
        axes[1].plot(q.alpha, q.psnr_unedit, "o-", label=TS_LABEL[ts])
        axes[2].plot(f.alpha, f.SNR_gain, "o-", label=TS_LABEL[ts])
    for ax, yl, t in ((axes[0], "ΔCLIP", "(a) semantic gain"),
                      (axes[1], "background PSNR (dB)", "(b) preservation"),
                      (axes[2], "SNR_gain on u_chord", "(c) field SNR gain")):
        ax.set_xlabel("alpha"); ax.set_ylabel(yl); ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[2].axhline(1.0, color="r", ls="--", lw=1)
    fig.suptitle("Q3-Step2 fig1: which timestep matters for pseudo-CFG (200 imgs / 100 imgs x 8 seeds)",
                 fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig1_stageA_timestep_comparison.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig2(out: Path) -> None:
    fb = pd.read_csv(out / "stageB_field_snr_grid.csv")
    qb = pd.read_csv(out / "stageB_quality_200_grid.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=200)
    for g in ("all16", "drop_up3", "drop_up23"):
        f = fb[(fb.group == g) & (fb.phi == 0.0)].sort_values("alpha")
        q = qb[(qb.group == g) & (qb.phi == 0.0)].sort_values("alpha")
        axes[0].plot(f.alpha, f.S_ratio, "o-", color=GRP_COLOR[g], label=GRP_LABEL[g])
        axes[1].plot(f.alpha, f.V_ratio, "o-", color=GRP_COLOR[g], label=GRP_LABEL[g])
        axes[2].plot(f.alpha, f.SNR_gain, "o-", color=GRP_COLOR[g], label=GRP_LABEL[g])
    for ax, yl, t in ((axes[0], "S_new / S_old", "(a) signal amplification"),
                      (axes[1], "V_new / V_old", "(b) noise amplification"),
                      (axes[2], "SNR_new / SNR_old", "(c) SNR gain (elbow)")):
        ax.set_xlabel("alpha"); ax.set_ylabel(yl); ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[2].axhline(1.0, color="r", ls="--", lw=1)
    fig.suptitle("Q3-Step2 fig2: pruning the SNR<1 decoder layers (t=0.75 only)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig2_layer_pruning_and_snr_elbow.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig3(out: Path) -> None:
    qb = pd.read_csv(out / "stageB_quality_200_grid.csv")
    best = qb.groupby("group").apply(lambda d: d.loc[d.delta_clip.idxmax(), "group"]).iloc[0]
    d = qb[qb.group == "drop_up3"] if (qb.group == "drop_up3").any() else qb[qb.group == best]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=200)
    for phi, label in ((0.0, "phi=0 (no rescale)"), (0.7, "phi=0.7 (soft)"), (1.0, "phi=1.0 (hard)")):
        sub = d[d.phi == phi].sort_values("alpha")
        axes[0].plot(sub.alpha, sub.delta_clip, "o-", label=label)
        axes[1].plot(sub.alpha, sub.psnr_unedit, "o-", label=label)
    axes[0].set_xlabel("alpha"); axes[0].set_ylabel("ΔCLIP"); axes[0].set_title("(a) semantics", fontsize=10)
    axes[1].set_xlabel("alpha"); axes[1].set_ylabel("background PSNR (dB)")
    axes[1].set_title("(b) preservation", fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(f"Q3-Step2 fig3: manifold rescale stability ({d.group.iloc[0]})", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig3_rescale_manifold_stability.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    out = ROOT / "deepseek_talk/12_04_question_3_cfg_verification"
    for fn in (fig1, fig2, fig3):
        try:
            fn(out)
            print(f"{fn.__name__} ok")
        except Exception as exc:      # noqa: BLE001
            print(f"{fn.__name__} skipped: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
