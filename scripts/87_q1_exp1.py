"""Q1 experiment 1: SNR anatomy of the ChordEdit fields from the 700 x 8 cache (offline, CPU).

For every field in {R_09, R_075, u_chord, dx_prox} and every prefix K in {4, 6, 8} of the eight seeds
we split the seed-to-seed variation into an unbiased signal and noise part inside the ground-truth
object and in the background, and report the convergence as K grows.

Region discipline (from the task spec): background statistics strictly exclude categories 8 and 9
(160 images whose "background" is itself edited), so `out_540` and `in_540` use the 540 images of
categories 0-7; `in_700` uses all 700.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geoedit.q1 import region_mean, snr_split  # noqa: E402

FIELDS = ["R_09", "R_075", "u_chord", "dx_prox"]
KS = [4, 6, 8]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="results/q1/cache")
    ap.add_argument("--out", default="results/q1")
    args = ap.parse_args()
    cache = ROOT / args.cache
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(cache.glob("*.pt"))
    print(f"[exp1] {len(files)} cached images")
    rows, per_image = [], []
    for path in files:
        d = torch.load(path, weights_only=False)
        image_id = path.stem
        cat = int(d["category"])
        mask = d["mask64"] > 0.5
        regions = {"in": mask, "out": ~mask}
        for field in FIELDS:
            stack = d[field].float()
            for k in KS:
                sub = stack[:k]
                res = snr_split(sub.sum(0), (sub ** 2).sum(dim=1).sum(0), k)
                for region, m in regions.items():
                    if region == "out" and cat >= 8:
                        continue          # the task's exclusion rule
                    rows.append({
                        "image_id": image_id, "category": cat, "field": field, "K": k,
                        "region": region,
                        "S": region_mean(res["S_raw"], m), "V": region_mean(res["V"], m),
                        "SNR": region_mean(res["SNR"], m),
                        "rho_sig": region_mean(res["rho"], m),
                        "S_neg": bool(region_mean(res["S_raw"], m) < 0),
                    })
            if True:
                sub = stack[:8]
                res = snr_split(sub.sum(0), (sub ** 2).sum(dim=1).sum(0), 8)
                row = {"image_id": image_id, "category": cat, "field": field}
                for region, m in regions.items():
                    for name, tensor in (("S", res["S_raw"]), ("V", res["V"]),
                                         ("SNR", res["SNR"]), ("rho_sig", res["rho"])):
                        row[f"{name}_{region}"] = region_mean(tensor, m) if not (
                            region == "out" and cat >= 8) else np.nan
                per_image.append(row)
    frame = pd.DataFrame(rows)
    frame["region_scope"] = np.where(frame.region == "in", "in_all_700", "out_cat0_7")
    summary = []
    for (field, k, region), block in frame.groupby(["field", "K", "region"]):
        scope = "in_540" if (region == "in" and block.category.max() >= 8) else None
        groups = [("in_700" if region == "in" else "out_540", block)]
        if region == "in":
            groups.append(("in_540", block[block.category < 8]))
        for label, g in groups:
            summary.append({
                "field": field, "K": k, "region": label, "n": len(g),
                "S_mean": g.S.mean(), "S_median": g.S.median(),
                "V_mean": g.V.mean(), "V_median": g.V.median(),
                "SNR_mean": g.SNR.mean(), "SNR_median": g.SNR.median(),
                "SNR_iqr": g.SNR.quantile(0.75) - g.SNR.quantile(0.25),
                "rho_sig_mean": g.rho_sig.mean(), "rho_sig_median": g.rho_sig.median(),
                "frac_neg_S": float(g.S_neg.mean()),
            })
    summary = pd.DataFrame(summary).round(5)
    summary.to_csv(out / "exp1_snr_summary.csv", index=False)
    pd.DataFrame(per_image).round(5).to_csv(out / "exp1_per_image_k8.csv", index=False)
    by_cat = frame[frame.K == 8].groupby(["category", "field", "region"])[
        ["S", "V", "SNR", "rho_sig"]].agg(["mean", "median"]).round(4)
    by_cat.columns = ["_".join(c) for c in by_cat.columns]
    by_cat.to_csv(out / "exp1_snr_by_category_k8.csv")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
