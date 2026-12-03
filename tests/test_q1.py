"""Q1 sanity gates: T2 (unbiased estimator) and T3 (zero-edit delta CLIP).

T1 (bit-exact reproduction of the official baseline) lives in ``scripts/85_q1_t1.py`` because it has
to decode real images; it is run and reported before the 700-image cache starts.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch


from geoedit.q1 import snr_split  # noqa: E402


# --------------------------------------------------------------------------- T2
@pytest.mark.parametrize("k", [4, 6, 8])
def test_t2_unbiased_estimator(k: int) -> None:
    """E[S_hat] = S0 and E[V_hat] = V0 within 2% under 500 Monte-Carlo draws."""
    torch.manual_seed(0)
    n, c = 32, 4
    mu = torch.randn(c, n, n) * 0.7
    sigma = 0.5
    s0 = float((mu ** 2).sum(dim=0).mean())
    v0 = float(c * sigma ** 2)
    s_hat, v_hat = [], []
    for _ in range(500):
        draws = mu[None] + sigma * torch.randn(k, c, n, n)
        vec = draws.sum(0)
        sq = (draws ** 2).sum(dim=1).sum(dim=0)
        out = snr_split(vec, sq, k)
        s_hat.append(float(out["S_raw"].mean()))
        v_hat.append(float(out["V"].mean()))
    s_err = abs(np.mean(s_hat) - s0) / s0
    v_err = abs(np.mean(v_hat) - v0) / v0
    print(f"K={k}: E[S]={np.mean(s_hat):.4f} (true {s0:.4f}) rel.err {s_err:.4%} | "
          f"E[V]={np.mean(v_hat):.4f} (true {v0:.4f}) rel.err {v_err:.4%}")
    assert s_err < 0.02, f"S estimator biased: {s_err:.4%}"
    assert v_err < 0.02, f"V estimator biased: {v_err:.4%}"


# --------------------------------------------------------------------------- T3
def test_t3_zero_edit_delta_clip() -> None:
    """u = 0 with no prox must give delta CLIP exactly 0 against the recon baseline.

    The baseline is ``CLIP_edit(decode(x_s), c_tar)`` -- *not* ``clip_source`` -- so feeding the recon
    back as the output must reproduce it bit for bit.
    """
    from pathlib import Path
    from geoedit.data import PIEDataset
    from geoedit.metrics import PieMetrics
    from geoedit.q1 import image_delta_clip

    dataset = PIEDataset(cache_dir=Path("cache/pie"))
    metrics = PieMetrics(device="cuda:4")
    worst = 0.0
    for index in [0, 5, 12]:
        sample = dataset[index]
        recon = np.asarray(sample.image())
        scored = metrics.evaluate_many(recon, [recon], sample.mask512, sample.src_prompt,
                                       sample.tar_prompt, chunk=1)
        base, out = scored[0]["clip_target_edit"], scored[0]["clip_target_edit"]
        worst = max(worst, abs(image_delta_clip(out, base)))
        # and the *wrong* baseline must differ, proving the check has teeth
        assert abs(scored[0]["clip_source_whole"] - base) > 1e-6
    print(f"T3 zero-edit delta CLIP worst = {worst:.2e}")
    assert worst == 0.0
