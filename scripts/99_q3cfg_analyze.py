"""Q3-Step2 aggregation: Stage A/B field and quality tables, plus the 700-image final summary."""
from __future__ import annotations
import argparse, glob, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FCOL = ["S_ratio", "V_ratio", "SNR_gain", "norm_ratio", "cos_vs_plain", "S_new", "V_new",
        "SNR_new", "rho_new", "S_old", "V_old", "SNR_old"]
QCOL = ["psnr_unedit", "lpips_unedit", "struct_dist", "clip_target_edit", "delta_clip",
        "laplacian_var_in"]


def load(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(pattern)))
    if not files:
        return pd.DataFrame()
    d = pd.concat([pd.read_csv(f, dtype={"image_id": str}) for f in files])
    return d.drop_duplicates(subset=["config", "image_id"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/q3cfg")
    ap.add_argument("--out", default="deepseek_talk/12_04_question_3_cfg_verification")
    args = ap.parse_args()
    res, out = ROOT / args.res, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    fa = load(res / "stageA_field_shard*.csv")
    qa = load(res / "stageA_quality_shard*.csv")
    fb = load(res / "stageB_field_shard*.csv")
    qb = load(res / "stageB_quality_shard*.csv")
    fin = load(res / "final700_quality_shard*.csv")

    def agg_field(d):
        g = d.groupby(["ts", "group", "alpha", "phi", "mask"])
        out_d = g[FCOL].median().round(4)
        out_d["n"] = g.size()
        return out_d.reset_index()

    if len(fa):
        agg_field(fa).to_csv(out / "stageA_field_snr.csv", index=False)
        print("=== Stage A field (median over images)")
        print(agg_field(fa)[["ts", "alpha", "phi", "S_ratio", "V_ratio", "SNR_gain",
                             "norm_ratio", "cos_vs_plain"]].to_string(index=False))
    if len(qa):
        g = qa.groupby(["ts", "group", "alpha", "phi", "mask"])
        t = g[QCOL].mean().round(4)
        t["n"] = g.size()
        t.reset_index().to_csv(out / "stageA_timestep_ablation.csv", index=False)
        print("\n=== Stage A quality (mean over 200 images)")
        print(t.reset_index()[["ts", "alpha", "phi", "psnr_unedit", "clip_target_edit",
                               "delta_clip"]].to_string(index=False))
    if len(fb):
        agg_field(fb).to_csv(out / "stageB_field_snr_grid.csv", index=False)
        print("\n=== Stage B field (median)")
        print(agg_field(fb)[["group", "alpha", "phi", "S_ratio", "V_ratio", "SNR_gain",
                              "norm_ratio"]].to_string(index=False))
    if len(qb):
        g = qb.groupby(["group", "alpha", "phi"])
        t = g[QCOL].mean().round(4)
        t["n"] = g.size()
        t.reset_index().to_csv(out / "stageB_quality_200_grid.csv", index=False)
        print("\n=== Stage B quality (mean over 200)")
        print(t.reset_index()[["group", "alpha", "phi", "psnr_unedit", "clip_target_edit",
                               "delta_clip"]].to_string(index=False))
    if len(fin):
        g = fin.groupby(["config", "group", "alpha", "phi", "mask"])
        t = g[QCOL].mean().round(4)
        t["n"] = g.size()
        t.reset_index().to_csv(out / "stageB_final_700_summary.csv", index=False)
        by = fin.groupby(["config", "category"])[QCOL].mean().round(4)
        by.reset_index().to_csv(out / "stageB_final_700_by_cat.csv", index=False)
        print("\n=== 700 final")
        print(t.reset_index().to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
