"""Q1 figures: (1) the SNR anatomy, (2) the two regressions, (3) the V->0 vs S-up trajectories."""

from __future__ import annotations

import argparse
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

FIELDS = ["R_09", "R_075", "u_chord", "dx_prox"]


def fig1(res: Path, out: Path) -> None:
    per = pd.read_csv(res / "exp1_per_image_k8.csv", dtype={"image_id": str})
    summ = pd.read_csv(res / "exp1_snr_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=200)
    ax = axes[0]
    data = [per[per.field == f]["SNR_in"].replace([np.inf, -np.inf], np.nan).dropna()
            for f in FIELDS]
    ax.boxplot(data, tick_labels=FIELDS, showfliers=False)
    ax.set_ylabel("SNR inside the object")
    ax.set_title("(a) SNR by field (K=8, 700 images)", fontsize=10)
    ax.axhline(1.0, color="r", ls="--", lw=1, label="SNR = 1 (signal = noise)")
    ax.legend(fontsize=8)
    ax = axes[1]
    data = [per[per.field == f]["rho_sig_in"].replace([np.inf, -np.inf], np.nan).dropna()
            for f in FIELDS]
    ax.boxplot(data, tick_labels=FIELDS, showfliers=False)
    ax.axhline(0.5, color="r", ls="--", lw=1, label="rho = 0.5")
    ax.set_ylabel("signal fraction rho_sig")
    ax.set_title("(b) signal fraction inside the object", fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[2]
    for region, style in (("in_700", "-o"), ("out_540", "--s")):
        d = summ[(summ.region == region) & (summ.field == "u_chord")]
        ax.plot(d.K, d.SNR_median, style, label=f"u_chord {region} (median)")
        d2 = summ[(summ.region == region) & (summ.field == "dx_prox")]
        ax.plot(d2.K, d2.SNR_median, style, alpha=0.5, label=f"dx_prox {region} (median)")
    ax.set_xlabel("K (number of seeds)")
    ax.set_ylabel("median SNR")
    ax.set_title("(c) convergence in K", fontsize=10)
    ax.legend(fontsize=7)
    fig.suptitle("Q1 fig1: ChordEdit velocity-field SNR anatomy", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig1_chord_snr_anatomy.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig2(res: Path, out: Path) -> None:
    per = pd.read_csv(res / "exp1_per_image_k8.csv", dtype={"image_id": str})
    met = pd.concat([pd.read_csv(p, dtype={"image_id": str}) for p in sorted(res.glob("exp2_metrics_shard*.csv"))])
    met = met.drop_duplicates(subset=["image_id", "mode", "N"])
    met = met[met.category < 8]
    curve = pd.read_csv(out / "exp2_bg_1_over_N_curve.csv")
    wide = per.pivot(index="image_id", columns="field", values=["V_out", "SNR_in"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    met = met.merge(wide.reset_index(), on="image_id", how="left")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=200)
    ax = axes[0]
    for mode, field, color in (("raw", "u_chord", "C0"), ("with_prox", "dx_prox", "C1")):
        d = met[(met["mode"] == mode) & (met.N == 1)]
        ax.scatter(d[f"V_out_{field}"], d.mse_unedit, s=6, alpha=0.5, color=color, label=mode)
        z = np.polyfit(d[f"V_out_{field}"].fillna(0), d.mse_unedit.fillna(d.mse_unedit.mean()), 1)
        xs = np.linspace(0, d[f"V_out_{field}"].max(), 20)
        ax.plot(xs, np.polyval(z, xs), color=color, lw=1.5)
    ax.set_xlabel("background V_out"); ax.set_ylabel("background MSE")
    ax.set_title("(a) MSE vs V_out (Cat 0-7)", fontsize=10); ax.legend(fontsize=8)
    ax = axes[1]
    for mode, color in (("raw", "C0"), ("with_prox", "C1")):
        d = curve[curve["mode"] == mode]
        ax.plot(1.0 / d.N, d.mse_unedit, "o-", color=color, label=mode)
    ax.set_xlabel("1 / N"); ax.set_ylabel("background MSE")
    ax.set_title("(b) 1/N averaging is linear", fontsize=10); ax.legend(fontsize=8)
    ax = axes[2]
    for mode, color in (("raw", "C0"), ("with_prox", "C1")):
        d = met[(met["mode"] == mode) & (met.N == 1)]
        ax.scatter(np.log10(d["SNR_in_u_chord"].clip(lower=1e-4) + 1e-4), d.delta_clip,
                   s=6, alpha=0.5, color=color, label=mode)
    ax.set_xlabel("log10(SNR_in)"); ax.set_ylabel("delta CLIP")
    ax.set_title("(c) semantics vs SNR (R2 ~ 0.01)", fontsize=10); ax.legend(fontsize=8)
    fig.suptitle("Q1 fig2: backgrounds are driven by V, semantics are not", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig2_snr_regressions.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/q1")
    ap.add_argument("--out", default="deepseek_talk/12_03_question_1_SNR_analysis")
    args = ap.parse_args()
    res, out = ROOT / args.res, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    fig1(res, out)
    fig2(res, out)
    print(f"wrote fig1/fig2 to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
