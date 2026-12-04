"""Q3 gates T1/T2: hook order and prompt pairing, plus the skip-connection reality check."""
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
from geoedit import q3


@torch.no_grad()
def one_forward(ed, x_s, ctx_a, ctx_b, t_idx, want=None):
    """Run the official 4-element batch and return {module: max|dh|} for t=0.75."""
    unet = ed.pipe.unet
    pipe = ed.pipe
    a, b = pipe._get_alpha_sigma(x_s, t_idx)
    t_l = pipe._time_to_index(1, 0.9, device=x_s.device)
    t_p = pipe._time_to_index(1, 0.75, device=x_s.device)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    eps = torch.randn_like(x_s)
    z_s = float(pipe._get_alpha_sigma(x_s, t_l)[0]) * x_s + float(pipe._get_alpha_sigma(x_s, t_l)[1]) * eps
    z_p = float(pipe._get_alpha_sigma(x_s, t_p)[0]) * x_s + float(pipe._get_alpha_sigma(x_s, t_p)[1]) * eps
    samples = torch.stack([z_s, z_s, z_p, z_p], dim=1).reshape(4, *x_s.shape[1:])
    conds = torch.cat([ctx_a, ctx_b, ctx_a, ctx_b], dim=0)
    tl = pipe._time_to_index(1, 0.9, device=x_s.device)
    tp = pipe._time_to_index(1, 0.75, device=x_s.device)
    ts = torch.cat([tl, tl, tp, tp], dim=0)
    store = {}
    handles = []
    for it in q3.build_inventory(unet):
        mod = q3.resolve(unet, it["name"])
        def hook(m, i, o, name=it["name"]):
            t = o[0] if isinstance(o, tuple) else o
            t = q3.to_spatial(t)
            store[name] = (t[3] - t[2]).abs().max().item()
        handles.append(mod.register_forward_hook(hook))
    for i, block in enumerate(unet.down_blocks):
        def dh(m, inp, o, i=i):
            if isinstance(o, tuple) and len(o) == 2 and isinstance(o[1], (list, tuple)):
                for k, t in enumerate(o[1]):
                    store[f"skip_d{i}_{k}"] = (t[3] - t[2]).abs().max().item()
        handles.append(block.register_forward_hook(dh))
    unet(sample=samples, timestep=ts, encoder_hidden_states=conds, return_dict=False)
    for h in handles:
        h.remove()
    return store


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    ds = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    ed = ChordEditor(device=args.device)
    s = ds[0]
    x_s = ed.encode(s.image()).float()
    c_s, c_t = ed.encode_prompt(s.src_prompt), ed.encode_prompt(s.tar_prompt)

    print("=== T1: src != tar (first rows are the pre-text modules)")
    st = one_forward(ed, x_s, c_s, c_t, None)
    for key in ["conv_in", "down_blocks.0.resnets.0", "down_blocks.0.attentions.0.transformer_blocks.0.attn2",
                "skip_d0_0", "skip_d0_1", "skip_d0_2", "down_blocks.1.resnets.0", "conv_out"]:
        print(f"  {key:55s} max|dh| = {st.get(key, float('nan')):.3e}")
    zero_ok = st["conv_in"] == 0.0 and st["down_blocks.0.resnets.0"] == 0.0
    nonzero_after = st["down_blocks.0.attentions.0.transformer_blocks.0.attn2"] > 0
    print(f"  -> conv_in & down0.resnet0 exactly zero: {zero_ok}; attn2 non-zero: {nonzero_after}")

    print("=== T2: src == tar (everything must be zero)")
    st2 = one_forward(ed, x_s, c_s, c_s, None)
    worst = max(st2.values())
    n_nonzero = sum(1 for v in st2.values() if v > 0)
    print(f"  worst |dh| over {len(st2)} nodes = {worst:.3e}, non-zero nodes = {n_nonzero}")
    return 0 if (zero_ok and nonzero_after and worst == 0.0) else 1


if __name__ == "__main__":
    sys.exit(main())
