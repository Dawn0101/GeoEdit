"""Q3 analysis: the region x block matrix, the stage breakdown, the ordered module table and the
cross-category universality check, for t=0.75 and t=0.90."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATS = ["S_in", "V_in", "rel_S", "rel_V", "SNR", "rho_sig", "SNR_mor", "rho_mor", "auroc"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/q3")
    ap.add_argument("--out", default="deepseek_talk/12_04_question_3_unet_analysis")
    args = ap.parse_args()
    res, out = ROOT / args.res, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    d = pd.concat([pd.read_csv(p, dtype={"image_id": str})
                   for p in sorted(res.glob("per_image_shard*.csv"))])
    d = d.drop_duplicates(subset=["image_id", "module", "t"])

    # ---- per-module summary (median / mean over images) ----
    mod_rows = []
    for (module, t), block in d.groupby(["module", "t"]):
        row = {"module": module, "t": t, "topo_idx": int(block.topo_idx.iloc[0]),
               "region": block.region.iloc[0], "stage": block.stage.iloc[0],
               "block_type": block.block_type.iloc[0], "hw": int(block.hw.iloc[0]),
               "channels": int(block.channels.iloc[0]), "n_images": len(block)}
        for s in STATS:
            row[f"{s}_mean"] = float(block[s].mean())
            row[f"{s}_med"] = float(block[s].median())
        row["pass_S_gt_V"] = bool(row["SNR_med"] > 1.0)
        row["pass_mor"] = bool(row["SNR_mor_med"] > 1.0)
        mod_rows.append(row)
    mods = pd.DataFrame(mod_rows)
    for t in ("t075", "t090"):
        sub = mods[mods.t == t].sort_values("topo_idx")
        sub.to_csv(out / f"q3_all_modules_ordered_{t}.csv", index=False, float_format="%.6g")

    # ---- region x block matrix ----
    for t in ("t075", "t090"):
        sub = mods[mods.t == t]
        rows = []
        for (region, btype), g in sub.groupby(["region", "block_type"]):
            rows.append({
                "t": t, "region": region, "block_type": btype, "n_modules": len(g),
                "n_pass_S_gt_V": int(g.pass_S_gt_V.sum()),
                "S_in_med": g.S_in_med.median(), "V_in_med": g.V_in_med.median(),
                "rel_S_in_med": g.rel_S_med.median(), "rel_V_in_med": g.rel_V_med.median(),
                "SNR_in_mean": g.SNR_mean.mean(), "SNR_in_med": g.SNR_med.median(),
                "rho_sig_in_mean": g.rho_sig_mean.mean(), "rho_sig_in_med": g.rho_sig_med.median(),
                "SNR_mor_med": g.SNR_mor_med.median(), "auroc_med": g.auroc_med.median()})
        pd.DataFrame(rows).round(5).to_csv(out / f"q3_matrix_region_x_block_{t}.csv", index=False)

    # ---- stage breakdown ----
    rows = []
    for (stage, btype), g in mods[mods.t == "t075"].groupby(["stage", "block_type"]):
        rows.append({"stage": stage, "block_type": btype, "n_modules": len(g),
                     "SNR_in_med": g.SNR_med.median(), "SNR_in_mean": g.SNR_mean.mean(),
                     "rho_sig_in_med": g.rho_sig_med.median(),
                     "rel_S_in_med": g.rel_S_med.median(), "auroc_med": g.auroc_med.median(),
                     "n_pass_S_gt_V": int(g.pass_S_gt_V.sum())})
    pd.DataFrame(rows).round(5).sort_values(["stage", "block_type"]).to_csv(
        out / "q3_stage_breakdown_t075.csv", index=False)

    # ---- cross-category universality ----
    rows = []
    for (module, cat), g in d[(d.t == "t075")].groupby(["module", "category"]):
        rows.append({"module": module, "category": int(cat), "SNR_in_med": g.SNR.median(),
                     "rho_sig_med": g.rho_sig.median(), "SNR_mor_med": g.SNR_mor.median()})
    cc = pd.DataFrame(rows)
    wide = cc.pivot(index="module", columns="category", values="SNR_in_med")
    wide["pass_all_cats"] = (wide.min(axis=1) > 1.0)
    wide["pass_S_gt_V_overall"] = wide[list(range(10))].median(axis=1) > 1.0
    wide.round(5).to_csv(out / "q3_cross_category_snr_t075.csv")

    # ---- console summary ----
    print("=== region x block (t=0.75), median over modules")
    m = pd.read_csv(out / "q3_matrix_region_x_block_t075.csv")
    print(m[["region", "block_type", "n_modules", "n_pass_S_gt_V", "SNR_in_med", "rho_sig_in_med",
             "rel_S_in_med", "auroc_med"]].sort_values("SNR_in_med", ascending=False).to_string(index=False))
    attn = mods[(mods.t == "t075") & (mods.block_type == "att_cross")].sort_values("topo_idx")
    print("\n=== 16 attn2 layers (t=0.75)")
    print(attn[["topo_idx", "module", "hw", "SNR_med", "rho_sig_med", "pass_S_gt_V"]].to_string(index=False))
    print(f"\nattn2 with SNR>1: {int(attn.pass_S_gt_V.sum())}/16")
    print(f"pass_all_cats modules: {int(wide.pass_all_cats.sum())} / {len(wide)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
