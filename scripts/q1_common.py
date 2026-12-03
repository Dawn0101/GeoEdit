"""Shared field reconstruction for the Q1 gate and the 700-image cache.

This mirrors ``pipeline_chord._u_estimate`` **operation for operation** -- the four samples are
stacked as ``[z_s, z_s, z_prev, z_prev]`` and run through the UNet in a single batch of four, exactly
as the official code does.  Batching differently (e.g. two calls of two) changes the convolution
kernel selection and gives a ~2e-2 latent difference, which the VAE turns into visible pixel offsets;
matching the batch layout is what makes the k=1 baseline bit-identical.
"""
from __future__ import annotations

import torch

T_H, T_L, DELTA = 0.9, 0.75, 0.15


@torch.no_grad()
def fields_one_seed(ed, image, src_prompt: str, tar_prompt: str, seed: int) -> dict:
    pipe = ed.pipe
    x_s = ed.encode(image)
    ctx_s, ctx_t = ed.encode_prompt(src_prompt), ed.encode_prompt(tar_prompt)
    noise = pipe._prepare_noise_list(x_s, seed, 1)[0]

    t_s = pipe._time_to_index(1, T_H, device=x_s.device)
    t_s0 = pipe._time_to_index(1, max(0.0, T_H - DELTA), device=x_s.device)
    alpha_s, sigma_s = pipe._get_alpha_sigma(x_s, t_s)
    alpha_p, sigma_p = pipe._get_alpha_sigma(x_s, t_s0)
    z_s = alpha_s * x_s + sigma_s * noise
    z_p = alpha_p * x_s + sigma_p * noise

    samples = torch.stack([z_s, z_s, z_p, z_p], dim=1).reshape(4, *x_s.shape[1:])
    conds = torch.cat([ctx_s, ctx_t, ctx_s, ctx_t], dim=0)
    timesteps = torch.cat([t_s, t_s, t_s0, t_s0], dim=0)
    alpha_cat = torch.stack([alpha_s, alpha_s, alpha_p, alpha_p], dim=1).reshape(4, 1, 1, 1)
    sigma_cat = torch.stack([sigma_s, sigma_s, sigma_p, sigma_p], dim=1).reshape(4, 1, 1, 1)

    eps = pipe.unet(sample=samples, timestep=timesteps, encoder_hidden_states=conds,
                    return_dict=False)[0]
    x0 = ((samples - sigma_cat * eps) / alpha_cat).reshape(1, 4, 1, *x_s.shape[1:])
    x_src_s, x_tar_s, x_src_s0, x_tar_s0 = x0.unbind(dim=1)
    R_09 = (x_tar_s - x_src_s).sum(dim=0)          # num_noises == 1
    R_075 = (x_tar_s0 - x_src_s0).sum(dim=0)
    u = (DELTA * R_09 + T_H * R_075) / (T_H + DELTA)
    x_prox = ed.prox(x_s + u, ctx_t, noise)
    return {"x_s": x_s, "R_09": R_09, "R_075": R_075, "u": u, "x_prox": x_prox, "noise": noise}
