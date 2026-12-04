"""Q3-Step2 sanity gates T1/T2/T3 for the pseudo-CFG processor."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from geoedit.chord import ChordEditor
from geoedit.data import PIEDataset
from geoedit.io_utils import load_yaml
from geoedit import cfg


@torch.no_grad()
def run(ed, state, rows, alpha, phi, mask, x_s, ctx_s, ctx_t, seed=42):
    pipe = ed.pipe
    t_s = pipe._time_to_index(1, 0.9, device=x_s.device)
    t_p = pipe._time_to_index(1, 0.75, device=x_s.device)
    a_s, b_s = pipe._get_alpha_sigma(x_s, t_s)
    a_p, b_p = pipe._get_alpha_sigma(x_s, t_p)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    eps = torch.randn_like(x_s)
    z_s = a_s * x_s + b_s * eps
    z_p = a_p * x_s + b_p * eps
    batch = torch.stack([z_s, z_s, z_p, z_p], dim=1).reshape(4, *x_s.shape[1:])
    state.alpha, state.phi, state.rows, state.mask, state.src_ctx = alpha, phi, rows, mask, ctx_s
    state.active = alpha > 0
    out = pipe.unet(sample=batch, timestep=torch.cat([t_s, t_s, t_p, t_p], 0),
                    encoder_hidden_states=torch.cat([ctx_s, ctx_t, ctx_s, ctx_t], 0),
                    return_dict=False)[0]
    state.active = False
    return out


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    ds = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    ed = ChordEditor(device=args.device)
    state = cfg.CFGState()
    cfg.install(ed.pipe.unet, state)
    cfg.set_layers(state, cfg.layer_group(ed.pipe.unet, "all16"))
    s = ds[0]
    x_s = ed.encode(s.image()).float()
    c_s, c_t = ed.encode_prompt(s.src_prompt), ed.encode_prompt(s.tar_prompt)

    base_out = run(ed, state, [3], 0.0, 0.0, None, x_s, c_s, c_t)
    print("=== T1: alpha=0 must be bit-exact")
    for phi in (0.0, 0.7, 1.0):
        o = run(ed, state, [3], 0.0, phi, None, x_s, c_s, c_t)
        print(f"  phi={phi}: max|diff| = {float((o - base_out).abs().max()):.3e}")
    print("=== T2: m=0 positions must be untouched (alpha=2, phi=1)")
    mask = torch.zeros(64, 64, device=args.device); mask[:, :32] = 1.0
    name0 = cfg.layer_group(ed.pipe.unet, "all16")[0]
    mod0 = ed.pipe.unet
    for part in name0.split("."):
        mod0 = getattr(mod0, part) if not part.isdigit() else mod0[int(part)]
    rec = {}
    hh = mod0.register_forward_hook(lambda m, i, o: rec.__setitem__("cfg", o.detach().clone()))
    _ = run(ed, state, [3], 2.0, 1.0, mask, x_s, c_s, c_t)
    hh.remove()
    hh2 = mod0.register_forward_hook(lambda m, i, o: rec.__setitem__("base", o.detach().clone()))
    state.active = False
    _ = run(ed, state, [3], 0.0, 0.0, None, x_s, c_s, c_t)
    hh2.remove()
    cfg_o, base_o = rec["cfg"][3], rec["base"][3]
    g = int(round(cfg_o.shape[0] ** 0.5))
    mm = torch.nn.functional.interpolate(mask[None, None], size=(g, g), mode="bilinear",
                                         align_corners=False)[0, 0].flatten()
    zero = mm < 1e-6
    one = mm > 1 - 1e-6
    d = (cfg_o - base_o).abs()
    print(f"  m=0 tokens: max|diff| = {float(d[zero].max()):.3e}   "
          f"m=1 tokens: max|diff| = {float(d[one].max()):.3e} (should be > 0)")
    print("=== T3: hard rescale must conserve per-token std")
    # inspect the attention output directly at one layer
    name = cfg.layer_group(ed.pipe.unet, "all16")[0]
    rec = {}
    mod = ed.pipe.unet
    for part in name.split("."):
        mod = getattr(mod, part) if not part.isdigit() else mod[int(part)]
    h = mod.register_forward_hook(lambda m, i, o: rec.__setitem__("o", o.detach().clone()))
    _ = run(ed, state, [3], 2.0, 1.0, None, x_s, c_s, c_t)
    h.remove()
    o_cfg = rec["o"][3]
    state.active = False
    _ = run(ed, state, [3], 0.0, 0.0, None, x_s, c_s, c_t)
    h2 = mod.register_forward_hook(lambda m, i, o: rec.__setitem__("b", o.detach().clone()))
    _ = run(ed, state, [3], 0.0, 0.0, None, x_s, c_s, c_t)
    h2.remove()
    std_diff = (o_cfg.float().std(dim=-1) - rec["b"][3].float().std(dim=-1)).abs().max()
    print(f"  max_p |std_cfg - std_base| = {float(std_diff):.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
