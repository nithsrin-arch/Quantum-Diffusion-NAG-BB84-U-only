from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .models import BB84UDenoiser, FrozenBB84Predictor
from .simulator import PARAM_DIM


NOISE_TYPES = ("gaussian", "laplace", "student_t")
BETA_SCHEDULES = ("linear", "cosine", "sigmoid")


def make_beta_schedule(
    timesteps: int,
    schedule: str,
    beta_start: float,
    beta_end: float,
) -> torch.Tensor:
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, timesteps)
    if schedule == "sigmoid":
        values = torch.sigmoid(torch.linspace(-6.0, 6.0, timesteps))
        return beta_start + (beta_end - beta_start) * values
    if schedule == "cosine":
        steps = torch.arange(timesteps + 1, dtype=torch.float64)
        alpha_bar = torch.cos(((steps / timesteps + 0.008) / 1.008) * math.pi / 2).square()
        alpha_bar = alpha_bar / alpha_bar[0]
        return (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(1e-5, 0.999).float()
    raise ValueError(f"unsupported beta schedule {schedule!r}")


def standardized_noise(reference: torch.Tensor, noise_type: str) -> torch.Tensor:
    if noise_type == "gaussian":
        return torch.randn_like(reference)
    if noise_type == "laplace":
        distribution = torch.distributions.Laplace(
            torch.tensor(0.0, device=reference.device, dtype=reference.dtype),
            torch.tensor(1.0 / math.sqrt(2.0), device=reference.device, dtype=reference.dtype),
        )
        return distribution.sample(reference.shape)
    if noise_type == "student_t":
        distribution = torch.distributions.StudentT(
            torch.tensor(5.0, device=reference.device, dtype=reference.dtype)
        )
        return distribution.sample(reference.shape) * math.sqrt(3.0 / 5.0)
    raise ValueError(f"unsupported noise type {noise_type!r}")


@dataclass
class SampleTrace:
    step: int
    predicted_qber: float
    predicted_eve_information: float
    objective: float


class UOnlyDiffusion:
    """DDPM-style diffusion whose state is exclusively the coordinates of U.

    The coordinate count (15 for SU(4), 63 for SU(8), ...) is taken from the
    denoiser, so the same diffusion object drives any probe count.

    Gaussian noise is the mathematically matched DDPM option. Laplace and
    Student-t are provided for controlled robustness experiments and use the
    same moment-matched reverse parameterization.
    """

    def __init__(
        self,
        timesteps: int = 200,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        noise_type: str = "gaussian",
    ) -> None:
        if noise_type not in NOISE_TYPES:
            raise ValueError(f"noise_type must be one of {NOISE_TYPES}")
        self.timesteps = timesteps
        self.beta_schedule = beta_schedule
        self.noise_type = noise_type
        self.betas = make_beta_schedule(timesteps, beta_schedule, beta_start, beta_end)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def to(self, device: torch.device | str) -> "UOnlyDiffusion":
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bars = self.alpha_bars.to(device)
        return self

    def q_sample(
        self,
        clean_u: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        noise = standardized_noise(clean_u, self.noise_type)
        alpha_bar = self.alpha_bars[timesteps].unsqueeze(-1)
        noisy = alpha_bar.sqrt() * clean_u + (1.0 - alpha_bar).sqrt() * noise
        return noisy, noise

    def loss(
        self,
        model: BB84UDenoiser,
        clean_u: torch.Tensor,
        condition: torch.Tensor,
        condition_dropout: float = 0.1,
    ) -> torch.Tensor:
        timesteps = torch.randint(
            0, self.timesteps, (clean_u.size(0),), device=clean_u.device
        )
        noisy, noise = self.q_sample(clean_u, timesteps)
        effective_condition = condition.clone()
        if condition_dropout > 0:
            dropped = torch.rand(clean_u.size(0), device=clean_u.device) < condition_dropout
            effective_condition[dropped] = 0.0
        predicted_noise = model(noisy, timesteps, effective_condition)
        return F.mse_loss(predicted_noise, noise)

    @staticmethod
    def _scaled_gradient(gradient: torch.Tensor) -> torch.Tensor:
        scale = gradient.square().mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        return (gradient / scale).clamp(-3.0, 3.0)

    def sample(
        self,
        model: BB84UDenoiser,
        condition: torch.Tensor,
        channel_ids: torch.Tensor,
        channel_strengths: torch.Tensor,
        predictor: FrozenBB84Predictor | None = None,
        cfg_scale: float = 1.5,
        predictor_guidance_scale: float = 0.03,
        max_qber: float = 0.11,
        qber_penalty: float = 20.0,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, list[SampleTrace]]:
        device = condition.device
        param_dim = getattr(model, "param_dim", PARAM_DIM)
        current = standardized_noise(
            torch.empty((condition.size(0), param_dim), device=device), self.noise_type
        )
        trace: list[SampleTrace] = []
        model.eval()
        for step in reversed(range(self.timesteps)):
            timesteps = torch.full(
                (current.size(0),), step, dtype=torch.long, device=device
            )
            with torch.no_grad():
                conditional = model(current, timesteps, condition)
                unconditional = model(current, timesteps, condition, force_unconditional=True)
                predicted_noise = unconditional + cfg_scale * (conditional - unconditional)

            alpha = self.alphas[step]
            alpha_bar = self.alpha_bars[step]
            beta = self.betas[step]
            mean = (
                current - beta / (1.0 - alpha_bar).sqrt().clamp(min=1e-8) * predicted_noise
            ) / alpha.sqrt()

            if predictor is not None and predictor_guidance_scale != 0.0:
                differentiable = current.detach().requires_grad_(True)
                conditional_grad = model(differentiable, timesteps, condition)
                unconditional_grad = model(
                    differentiable, timesteps, condition, force_unconditional=True
                )
                predicted_noise_grad = unconditional_grad + cfg_scale * (
                    conditional_grad - unconditional_grad
                )
                clean_estimate = (
                    differentiable - (1.0 - alpha_bar).sqrt() * predicted_noise_grad
                ) / alpha_bar.sqrt().clamp(min=1e-6)
                prediction = predictor.predict(
                    clean_estimate, channel_ids, channel_strengths
                )
                excess_qber = F.relu(prediction.qber - max_qber)
                objective = prediction.eve_information - qber_penalty * excess_qber.square()
                gradient = torch.autograd.grad(objective.sum(), differentiable)[0]
                mean = mean + predictor_guidance_scale * beta * self._scaled_gradient(gradient)
                if step == 0 or step % max(1, self.timesteps // 10) == 0:
                    trace.append(
                        SampleTrace(
                            step=step,
                            predicted_qber=float(prediction.qber.mean().detach().cpu()),
                            predicted_eve_information=float(
                                prediction.eve_information.mean().detach().cpu()
                            ),
                            objective=float(objective.mean().detach().cpu()),
                        )
                    )
            if step > 0 and not deterministic:
                previous_alpha_bar = self.alpha_bars[step - 1]
                posterior_variance = (
                    beta * (1.0 - previous_alpha_bar) / (1.0 - alpha_bar)
                )
                mean = mean + posterior_variance.sqrt() * standardized_noise(
                    mean, self.noise_type
                )
            current = mean.detach().clamp(-math.pi, math.pi)
        return current, trace
