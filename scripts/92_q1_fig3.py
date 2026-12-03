"""Q1 fig3: the three families on one effective-SNR axis, raw (top) and with_prox (bottom)."""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LAB = {"line1": "1: cut V, no length fix", "line2a": "2a: cut V, global norm fixed",
       "line2b": "2b: cut V, in-mask norm fixed", "line3a": "3a: boost S (global)",
       "line3b": "3b: boost S (in-mask)"}


def main() -> int:
    res = pd.read_csv(ROOT / "results/q1/exp3_summary.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=200)
    for row, mode in enumerate(("raw", "with_prox")):
        d = res[res["mode"] == mode]
        for col, (metric, label) in enumerate((("delta_clip", "ΔCLIP (semantics)"),
                                               ("psnr_unedit", "background PSNR (dB)"),
                                               ("laplacian_var_in", "in-mask Laplacian var (sharpness)"))):
            ax = axes[row, col]
            for line, block in d.groupby("line"):
                b = block.sort_values("eff_snr_mult")
                ax.plot(b.eff_snr_mult, b[metric], "o-", label=LAB[line], ms=4)
            ax.set_xscale("log")
            ax.set_xlabel("effective SNR multiplier (log)")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(f"{label}", fontsize=10)
            if col == 0:
                ax.annotate(mode, xy=(-0.28, 0.5), xycoords="axes fraction", rotation=90,
                            va="center", fontsize=11, fontweight="bold")
            if row == 0 and col == 0:
                ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Q1 fig3: how you raise the SNR matters -- cutting V vs boosting S", fontsize=12)
    fig.tight_layout()
    out = ROOT / "deepseek_talk/12_03_question_1_SNR_analysis"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig3_v_to_zero_vs_boost_s.{ext}", bbox_inches="tight")
    print("wrote fig3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
