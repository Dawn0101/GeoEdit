"""Q1 analysis: the four regression tables of experiment 2 and the mode summaries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RNG = np.random.default_rng(0)


def ols(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return {}
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    beta = ((x - xm) * (y - ym)).sum() / (sxx + 1e-12)
    alpha = ym - beta * xm
    pred = alpha + beta * x
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - ym) ** 2).sum()
    r = float(np.corrcoef(x, y)[0, 1])
    return {"beta": float(beta), "intercept": float(alpha), "r": r,
            "r2": float(1 - ss_res / (ss_tot + 1e-12)), "n": int(len(x)),
            "spearman": float(pd.Series(x).corr(pd.Series(y), method="spearman"))}


def ols_multi(X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X, y = X[ok], y[ok]
    if len(y) < 20:
        return {}
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"b0": float(coef[0]), "bS": float(coef[1]), "bV": float(coef[2]),
            "r2": float(1 - ss_res / (ss_tot + 1e-12)), "n": int(len(y))}


def boot(x: np.ndarray, y: np.ndarray, n_boot: int = 2000) -> Tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    betas = []
    for _ in range(n_boot):
        idx = RNG.integers(0, len(x), len(x))
        xm, ym = x[idx].mean(), y[idx].mean()
        sxx = ((x[idx] - xm) ** 2).sum()
        if sxx < 1e-12:
            continue
        betas.append(((x[idx] - xm) * (y[idx] - ym)).sum() / sxx)
    return (float(np.percentile(betas, 2.5)), float(np.percentile(betas, 97.5)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/q1")
    ap.add_argument("--out", default="deepseek_talk/12_03_question_1_SNR_analysis")
    args = ap.parse_args()
    res = ROOT / args.results
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    per = pd.read_csv(res / "exp1_per_image_k8.csv", dtype={"image_id": str})
    wide = per.pivot(index="image_id", columns="field",
                     values=["S_in", "V_in", "SNR_in", "rho_sig_in",
                             "S_out", "V_out", "SNR_out", "rho_sig_out"])
    wide.columns = [f"{metric}_{field}" for metric, field in wide.columns]
    wide = wide.reset_index()
    met = pd.concat([pd.read_csv(p, dtype={"image_id": str})
                     for p in sorted(res.glob("exp2_metrics_shard*.csv"))])
    met = met.drop_duplicates(subset=["image_id", "mode", "N"])
    met = met.merge(wide, on="image_id", how="left")
    met = met[met.category < 8]                       # background statistics: Cat 0-7 only

    # ---- 2.1 background regression ----
    rows = []
    for mode, field in (("raw", "u_chord"), ("with_prox", "dx_prox")):
        d = met[(met["mode"] == mode) & (met.N == 1)]
        vcol = f"V_out_{field}"
        v = d[vcol].values
        y = d["mse_unedit"].values
        fit = ols(v, y)
        lo, hi = boot(v, y)
        fit.update({"mode": mode, "predictor": vcol, "field": field, "ci_lo": lo, "ci_hi": hi})
        fit["r2_S_only"] = ols(d[f"S_out_{field}"].values, y).get("r2", np.nan)
        fit["r_S"] = ols(d[f"S_out_{field}"].values, y).get("r", np.nan)
        fit["r_SNR"] = ols(d[f"SNR_out_{field}"].values, y).get("r", np.nan)
        bi = ols_multi(np.column_stack([d[f"S_out_{field}"].values, d[f"V_out_{field}"].values]), y)
        fit.update({"multi_bS": bi.get("bS"), "multi_bV": bi.get("bV"),
                    "multi_r2": bi.get("r2")})
        rows.append(fit)
    pd.DataFrame(rows).round(5).to_csv(out / "exp2_bg_regression.csv", index=False)

    # ---- 2.2 the 1/N curve ----
    curve = []
    for mode in ("raw", "with_prox"):
        d = met[met["mode"] == mode]
        for N, block in d.groupby("N"):
            curve.append({"mode": mode, "N": N, "mse_unedit": block.mse_unedit.mean(),
                          "psnr_unedit": block.psnr_unedit.mean(),
                          "lpips_unedit": block.lpips_unedit.mean(),
                          "clip_target_edit": block.clip_target_edit.mean(),
                          "delta_clip": block.delta_clip.mean(),
                          "laplacian_var_in": block.laplacian_var_in.mean(),
                          "u_in_norm": block.u_in_norm.mean()})
    curve = pd.DataFrame(curve)
    for mode in ("raw", "with_prox"):
        d = curve[curve["mode"] == mode]
        fit = ols(1.0 / d.N.values, d.mse_unedit.values)
        curve.loc[curve["mode"] == mode, "lin_r2_vs_invN"] = fit.get("r2", np.nan)
    curve.round(4).to_csv(out / "exp2_bg_1_over_N_curve.csv", index=False)

    # ---- 2.2 foreground regression ----
    fg_rows, cat_rows = [], []
    for mode in ("raw", "with_prox"):
        d = met[(met["mode"] == mode) & (met.N == 1)].copy()
        field = "u_chord"
        d["log_snr"] = np.log10(d[f"SNR_in_{field}"].clip(lower=1e-4) + 1e-4)
        d["rho_sig_in"] = d[f"rho_sig_in_{field}"]
        for ycol in ("delta_clip", "clip_target_edit"):
            for xcol in ("log_snr", "rho_sig_in"):
                fit = ols(d[xcol].values, d[ycol].values)
                lo, hi = boot(d[xcol].values, d[ycol].values)
                fit.update({"mode": mode, "y": ycol, "x": xcol, "ci_lo": lo, "ci_hi": hi,
                            "n_all": len(d)})
                # within-category (fixed effects) slope
                dz = d.copy()
                for col in ("log_snr", "rho_sig_in", ycol):
                    dz[col] = dz[col] - dz.groupby("category")[col].transform("mean")
                fe = ols(dz["log_snr" if xcol == "log_snr" else "rho_sig_in"].values,
                         dz[ycol].values)
                fit.update({"fe_beta": fe.get("beta"), "fe_r": fe.get("r"), "fe_n": fe.get("n")})
                for nn in (700, 540):
                    pass
                fg_rows.append(fit)
        for cat, block in d.groupby("category"):
            for xcol in ("log_snr", "rho_sig_in"):
                fit = ols(block[xcol].values, block["delta_clip"].values)
                if not fit:
                    continue
                cat_rows.append({"mode": mode, "category": int(cat), "x": xcol,
                                 "beta": fit["beta"], "r": fit["r"], "r2": fit["r2"],
                                 "spearman": fit["spearman"], "n": fit["n"],
                                 "bare_clip_r": ols(block[xcol].values,
                                                    block["clip_target_edit"].values).get("r")})
    pd.DataFrame(fg_rows).round(5).to_csv(out / "exp2_fg_regression.csv", index=False)
    pd.DataFrame(cat_rows).round(5).to_csv(out / "exp2_fg_by_category.csv", index=False)

    # ---- mode summary ----
    summ = met[met.N == 1].groupby("mode")[
        ["mse_unedit", "psnr_unedit", "lpips_unedit", "delta_clip", "laplacian_var_in"]].mean()
    print(summ.round(4).to_string())
    print(pd.DataFrame(rows)[["mode", "predictor", "beta", "r2", "r", "spearman", "ci_lo",
                              "ci_hi", "multi_r2"]].round(4).to_string())
    print(curve.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
