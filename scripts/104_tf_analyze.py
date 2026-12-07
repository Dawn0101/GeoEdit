"""Token-free SOTA: aggregate Stage 1 / Stage 2 and build the 700-image comparison table."""
from __future__ import annotations
import argparse, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# P11 700-image baselines (same base, 5 NFE)
BASE700 = {
    "Official ChordEdit": dict(psnr=22.451, lpips=0.121, dino=0.0300, clipe=22.575),
    "ER-Chord (mu=1)": dict(psnr=22.467, lpips=0.119, dino=0.0290, clipe=22.455),
    "BudEdit": dict(psnr=25.987, lpips=0.062, dino=0.0200, clipe=22.420),
    "PreciseEdit (gamma)": dict(psnr=25.508, lpips=0.086, dino=0.0210, clipe=21.862),
    "PreciseEdit (gamma=1)": dict(psnr=22.993, lpips=0.117, dino=0.0320, clipe=22.960),
}


def load(pattern):
    fs = sorted(glob.glob(str(pattern)))
    if not fs:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f, dtype={"image_id": str}) for f in fs])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/tf")
    ap.add_argument("--out", default="deepseek_talk/12_07_tokenfree_mask_and_sota")
    args = ap.parse_args()
    res, out = ROOT / args.res, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    s1 = load(res / "stage1_shard*.csv")
    s2 = load(res / "stage2_shard*.csv")
    if len(s1):
        s1 = s1.drop_duplicates(subset=["mask_name", "image_id"])
        add = s1[s1.category.isin([1, 3])]
        rem = s1[s1.category.isin([2, 4])]
        g = s1.groupby(["mask_name", "set", "kind", "norm", "alpha_extract"])
        t = pd.DataFrame({
            "iou": g.iou.mean(), "auroc": g.auroc.mean(),
            "iou_add": add.groupby(["mask_name", "set", "kind", "norm", "alpha_extract"]).iou.mean(),
            "iou_remove": rem.groupby(["mask_name", "set", "kind", "norm", "alpha_extract"]).iou.mean(),
            "mask_in": g.mask_in.mean(), "mask_out": g.mask_out.mean(),
            "psnr_unedit": g.psnr_unedit.mean(), "lpips_unedit": g.lpips_unedit.mean(),
            "struct_dist": g.struct_dist.mean(), "clip_target_edit": g.clip_target_edit.mean(),
            "delta_clip": g.delta_clip.mean(), "n": g.size()}).round(4)
        t = t.reset_index().sort_values(["norm", "iou"], ascending=[True, False])
        t.to_csv(out / "stage1_mask_exploration_200.csv", index=False)
        print("=== Stage 1 (top 8 by IoU)")
        print(t.head(8)[["mask_name", "iou", "iou_add", "iou_remove", "mask_out", "psnr_unedit",
                         "clip_target_edit"]].to_string(index=False))
    if len(s2):
        s2 = s2.drop_duplicates(subset=["arch", "alpha", "image_id"])
        g = s2.groupby(["arch", "alpha"])
        t = pd.DataFrame({"iou": g.iou.mean(), "mask_in": g.mask_in.mean(),
                          "mask_out": g.mask_out.mean(), "mask_area": g.mask_area.mean(),
                          "psnr_unedit": g.psnr_unedit.mean(), "lpips_unedit": g.lpips_unedit.mean(),
                          "struct_dist": g.struct_dist.mean(),
                          "clip_target_edit": g.clip_target_edit.mean(),
                          "delta_clip": g.delta_clip.mean(),
                          "laplacian_var_in": g.laplacian_var_in.mean(), "n": g.size()}).round(4)
        t = t.reset_index()
        t.to_csv(out / "stage2_200_pareto_grid.csv", index=False)
        print("\n=== Stage 2 (200 images)")
        print(t.to_string(index=False))
    fin = load(res / "stage2_final700_shard*.csv")
    if len(fin):
        fin = fin.drop_duplicates(subset=["arch", "alpha", "image_id"])
        g = fin.groupby(["arch", "alpha"])
        t = pd.DataFrame({"psnr_unedit": g.psnr_unedit.mean(), "lpips_unedit": g.lpips_unedit.mean(),
                          "struct_dist": g.struct_dist.mean(),
                          "clip_target_edit": g.clip_target_edit.mean(),
                          "delta_clip": g.delta_clip.mean(), "n": g.size()}).round(4).reset_index()
        rows = [{"method": f"{r.arch} alpha={r.alpha}", "psnr_unedit": r.psnr_unedit,
                 "lpips_unedit": r.lpips_unedit, "struct_dist": r.struct_dist,
                 "clip_target_edit": r.clip_target_edit} for r in t.itertuples()]
        for k, v in BASE700.items():
            rows.append({"method": k, "psnr_unedit": v["psnr"], "lpips_unedit": v["lpips"],
                         "struct_dist": v["dino"], "clip_target_edit": v["clipe"]})
        pd.DataFrame(rows).round(3).to_csv(out / "stage2_final_700_summary.csv", index=False)
        by = fin.groupby(["arch", "alpha", "category"])[
            ["psnr_unedit", "clip_target_edit"]].mean().round(3).reset_index()
        by.to_csv(out / "stage2_final_700_by_category.csv", index=False)
        print("\n=== 700 final")
        print(pd.DataFrame(rows).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
