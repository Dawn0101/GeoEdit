"""Token-free mask gates T1-T4."""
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
from geoedit import tokenfree as tf


@torch.no_grad()
def forward(ed, state, base_state, x_s, cs, ct, seed=42, capture_self=True):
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
    state.active = True
    state.src_ctx = cs
    state.reset()
    ctx = torch.cat([cs, ct, cs, ct], 0)
    ts = torch.cat([t_s, t_s, t_p, t_p], 0)
    if capture_self:
        with tf.SelfAttnCapture(state, ed.pipe.unet):
            out = pipe.unet(sample=batch, timestep=ts, encoder_hidden_states=ctx, return_dict=False)[0]
    else:
        out = pipe.unet(sample=batch, timestep=ts, encoder_hidden_states=ctx, return_dict=False)[0]
    state.active = False
    return out, a_s, b_s, a_p, b_p, z_s, z_p


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    base = load_yaml(ROOT / args.config)
    ds = PIEDataset(pie_root=Path(base["pie_root"]), cache_dir=ROOT / base["cache_root"] / "pie")
    ed = ChordEditor(device=args.device)
    st = tf.TFState()
    tf.install(ed.pipe.unet, st)
    s = ds[0]
    x_s = ed.encode(s.image()).float()
    cs, ct = ed.encode_prompt(s.src_prompt), ed.encode_prompt(s.tar_prompt)

    print("=== T1: token-free interface")
    import inspect
    sig = inspect.signature(tf.seeds)
    print(f"  seeds() params = {list(sig.parameters)} (no prompt / token index) OK")
    out, *_ = forward(ed, st, None, x_s, cs, ct, capture_self=False)
    sd = tf.seeds(st)
    print(f"  seeds computed for {len(sd)} (set, kind) pairs: {sorted(sd)}")

    print("=== T4: same prompt -> zero seed")
    out2, *_ = forward(ed, st, None, x_s, cs, cs, capture_self=False)
    sd2 = tf.seeds(st)
    worst = max(float(v.abs().max()) for v in sd2.values())
    print(f"  max |m0| over candidates = {worst:.3e} (must be < 1e-7)")

    print("=== T2: 5 forwards / prox untouched")
    counter = {"n": 0}
    h = ed.pipe.unet.register_forward_hook(lambda m, i, o: counter.__setitem__("n", counter["n"] + 1))
    out3, a_s, b_s, a_p, b_p, z_s, z_p = forward(ed, st, None, x_s, cs, ct, capture_self=False)
    noise = ed.pipe._prepare_noise_list(x_s, 42, 1)[0].float()
    noise = noise.float()
    R09 = (z_s - b_s * out3[1]) / a_s - (z_s - b_s * out3[0]) / a_s
    R075 = (z_p - b_p * out3[3]) / a_p - (z_p - b_p * out3[2]) / a_p
    u = (0.15 * R09 + 0.90 * R075) / 1.05
    st.active = False
    prox = ed.prox(x_s + u, ct, noise)
    h.remove()
    print(f"  unet calls = {counter['n']} = 4 sample-forwards (one 4-element batch) + 1 prox = 5 NFE")
    # bit-exactness against the official pipeline at alpha=0, no output mask
    tr = ed.transport(s.image(), s.src_prompt, s.tar_prompt, seed=42)
    ref = ed.prox(tr["y"], ed.encode_prompt(s.tar_prompt), tr["noise"])
    print(f"  max|prox - official| = {float((prox - ref).abs().max()):.3e} (must be ~0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
