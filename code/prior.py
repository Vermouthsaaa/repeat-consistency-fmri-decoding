"""The fMRI encoder and a conditional denoiser for projected CLIP embeddings."""
import math

import torch
from torch import nn
from torch.nn import functional as F

TRAIN_STEPS = 1000
TIME_DIM = 64


class BrainPrior(nn.Module):
    def __init__(self, voxel_dim: int, image_dim: int, hidden: int = 512):
        super().__init__()
        self.image_dim = image_dim
        self.encoder = nn.Sequential(
            nn.Linear(voxel_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.denoiser = nn.Sequential(
            nn.Linear(image_dim + hidden + TIME_DIM, hidden), nn.LayerNorm(hidden),
            nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, image_dim),
        )
        frequencies = torch.exp(-math.log(10000) * torch.arange(TIME_DIM // 2)
                                / (TIME_DIM // 2 - 1))
        self.register_buffer("frequencies", frequencies, persistent=False)

    def condition(self, voxels):
        projected = self.encoder(voxels)
        return F.normalize(projected, dim=-1, eps=1e-6) * math.sqrt(projected.shape[-1])

    def forward(self, noisy, timestep, condition):
        angles = timestep.float().unsqueeze(-1) * self.frequencies
        signal = torch.cat((angles.cos(), angles.sin()), dim=-1)
        return self.denoiser(torch.cat((noisy, signal, condition), dim=-1))


def scheduler_config():
    return {"num_train_timesteps": TRAIN_STEPS, "beta_schedule": "squaredcos_cap_v2",
            "prediction_type": "epsilon", "clip_sample": False}


def paired_objective(model, scheduler, responses, targets, generator):
    """One image target and shared corruption for both distinct measured repeats."""
    timestep = torch.randint(TRAIN_STEPS, (len(targets),), device=targets.device,
                             generator=generator)
    noise = torch.randn(targets.shape, device=targets.device, generator=generator)
    noisy = scheduler.add_noise(targets, noise, timestep)
    contexts = model.condition(responses)
    predicted = model(noisy[:, None, :].expand(-1, 2, -1), timestep[:, None].expand(-1, 2), contexts)
    diffusion = F.mse_loss(predicted, noise[:, None, :].expand_as(predicted))
    consistency = (1 - F.cosine_similarity(contexts[:, 0], contexts[:, 1], dim=-1)).mean()
    return diffusion, consistency


@torch.inference_mode()
def sample_prior(model, voxels, steps, generator):
    from diffusers import DDIMScheduler

    scheduler = DDIMScheduler(**scheduler_config())
    scheduler.set_timesteps(steps, device=voxels.device)
    context = model.condition(voxels)
    latent = torch.randn((len(voxels), model.image_dim), device=voxels.device,
                         generator=generator)
    for time in scheduler.timesteps:
        noise = model(latent, time.expand(len(voxels)), context)
        latent = scheduler.step(noise, time, latent, eta=0).prev_sample
    return latent
