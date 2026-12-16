from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from .models import DenoiserOutput, QuantumCircuitDenoiser
from .predictor import FrozenEnergyPredictor
from .representation import (
    ROTATION_GATES,
    CircuitState,
    CircuitVocabulary,
    repair_state,
)


@dataclass
class DiffusionLoss:
    total: torch.Tensor
    active: torch.Tensor
    gate: torch.Tensor
    placement: torch.Tensor
    theta: torch.Tensor
    constraints: torch.Tensor

    def scalars(self) -> dict[str, float]:
        return {
            key: float(value.detach().cpu())
            for key, value in vars(self).items()
        }


class HybridCircuitDiffusion:
    """Categorical absorbing diffusion for M/C/P plus DDPM on circular theta coordinates."""

    def __init__(
        self,
        vocab: CircuitVocabulary,
        timesteps: int = 200,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        categorical_beta_start: float = 1e-3,
        categorical_beta_end: float = 0.10,
    ) -> None:
        self.vocab = vocab
        self.timesteps = timesteps
        self.betas = torch.linspace(beta_start, beta_end, timesteps)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

        # Separate discrete schedule. Its terminal alpha_bar is intentionally near zero
        # so an all-MASK topology is a valid starting distribution at inference.
        self.categorical_betas = torch.linspace(
            categorical_beta_start, categorical_beta_end, timesteps
        )
        self.categorical_alphas = 1.0 - self.categorical_betas
        self.categorical_alpha_bars = torch.cumprod(self.categorical_alphas, dim=0)

        self.active_mask_id = 2
        self.gate_mask_id = vocab.gate_count
        self.placement_mask_id = vocab.placement_count

    def to(self, device: torch.device | str) -> "HybridCircuitDiffusion":
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bars = self.alpha_bars.to(device)
        self.categorical_betas = self.categorical_betas.to(device)
        self.categorical_alphas = self.categorical_alphas.to(device)
        self.categorical_alpha_bars = self.categorical_alpha_bars.to(device)
        return self

    def rotation_mask(self, gate: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros_like(gate, dtype=torch.bool)
        for gate_name in ROTATION_GATES:
            mask |= gate == self.vocab.gate_types.index(gate_name)
        return mask

    def q_sample(
        self,
        clean: CircuitState,
        timesteps: torch.Tensor,
    ) -> tuple[CircuitState, torch.Tensor]:
        alpha_bar = self.alpha_bars[timesteps]
        categorical_alpha_bar = self.categorical_alpha_bars[timesteps]

        # Topology uses a genuine categorical absorbing-state forward process.
        # q(x_t | x_0): retain x_0 with probability alpha_bar_cat[t], else MASK.
        mask_probability = (1.0 - categorical_alpha_bar).unsqueeze(-1)
        topology_shape = clean.active.shape
        active_mask = torch.rand(topology_shape, device=clean.active.device) < mask_probability
        gate_mask = torch.rand(topology_shape, device=clean.active.device) < mask_probability
        placement_mask = torch.rand(topology_shape, device=clean.active.device) < mask_probability
        active = torch.where(
            active_mask,
            torch.full_like(clean.active, self.active_mask_id),
            clean.active,
        )
        gate = torch.where(
            gate_mask,
            torch.full_like(clean.gate, self.gate_mask_id),
            clean.gate,
        )
        placement = torch.where(
            placement_mask,
            torch.full_like(clean.placement, self.placement_mask_id),
            clean.placement,
        )
        # Parameters are diffused in the 2-D circular embedding, not as raw wrapped scalars.
        # clean.theta has shape [batch, slots, 2] with coordinates (cos(theta), sin(theta)).
        theta_noise = torch.randn_like(clean.theta)
        alpha_bar_theta = alpha_bar.view(-1, 1, 1)
        theta = (
            alpha_bar_theta.sqrt() * clean.theta
            + (1.0 - alpha_bar_theta).sqrt() * theta_noise
        )
        return CircuitState(active, gate, theta, placement), theta_noise

    def loss(
        self,
        model: QuantumCircuitDenoiser,
        clean: CircuitState,
        prompt_embeddings: torch.Tensor,
        condition_dropout: float = 0.1,
    ) -> tuple[DiffusionLoss, CircuitState, DenoiserOutput, torch.Tensor]:
        batch_size = clean.active.size(0)
        timesteps = torch.randint(
            0, self.timesteps, (batch_size,), device=clean.active.device
        )
        noisy, theta_noise = self.q_sample(clean, timesteps)
        effective_prompt_embeddings = prompt_embeddings
        if condition_dropout > 0:
            dropped = torch.rand(batch_size, device=clean.active.device) < condition_dropout
            effective_prompt_embeddings = prompt_embeddings.clone()
            effective_prompt_embeddings[dropped] = 0.0
        output = model(
            noisy,
            timesteps,
            effective_prompt_embeddings,
        )
        active_loss = F.cross_entropy(
            output.active_logits.flatten(0, 1),
            clean.active.flatten(),
        )
        active_slots = clean.active.bool()
        if active_slots.any():
            gate_loss = F.cross_entropy(
                output.gate_logits[active_slots],
                clean.gate[active_slots],
            )
            placement_loss = F.cross_entropy(
                output.placement_logits[active_slots],
                clean.placement[active_slots],
            )
        else:
            gate_loss = output.gate_logits.sum() * 0.0
            placement_loss = output.placement_logits.sum() * 0.0
        angle_slots = active_slots & self.rotation_mask(clean.gate)
        theta_loss = (
            F.mse_loss(output.theta_noise[angle_slots], theta_noise[angle_slots])
            if angle_slots.any()
            else output.theta_noise.sum() * 0.0
        )
        gate_probability = output.gate_logits.softmax(dim=-1)
        predicted_active = output.active_logits.softmax(dim=-1)[..., 1]
        rotation_probability = torch.zeros_like(predicted_active)
        for gate_name in ROTATION_GATES:
            rotation_probability += gate_probability[
                ..., self.vocab.gate_types.index(gate_name)
            ]
        nonrotation_angle = (
            predicted_active
            * (1.0 - rotation_probability)
            * output.theta_noise.square().sum(dim=-1)
        ).mean()
        gate_guess = output.gate_logits.argmax(dim=-1)
        legal_placement = self.vocab.legal_placement_mask(gate_guess)
        illegal_probability = (
            output.placement_logits.softmax(dim=-1) * (~legal_placement).float()
        ).sum(dim=-1)
        constraint_loss = nonrotation_angle + illegal_probability.mean()
        total = (
            active_loss
            + gate_loss
            + placement_loss
            + theta_loss
            + 0.05 * constraint_loss
        )
        return (
            DiffusionLoss(
                total,
                active_loss,
                gate_loss,
                placement_loss,
                theta_loss,
                constraint_loss,
            ),
            noisy,
            output,
            timesteps,
        )

    def reconstruct(
        self,
        noisy: CircuitState,
        output: DenoiserOutput,
        timesteps: torch.Tensor,
    ) -> CircuitState:
        alpha_bar = self.alpha_bars[timesteps].view(-1, 1, 1)
        theta0 = (
            noisy.theta - (1.0 - alpha_bar).sqrt() * output.theta_noise
        ) / alpha_bar.sqrt().clamp(min=1e-5)
        state = CircuitState(
            output.active_logits.argmax(dim=-1),
            output.gate_logits.argmax(dim=-1),
            theta0,
            output.placement_logits.argmax(dim=-1),
        )
        return repair_state(state, self.vocab)

    @staticmethod
    def _sample_categorical(logits: torch.Tensor, deterministic: bool) -> torch.Tensor:
        if deterministic:
            return logits.argmax(dim=-1)
        flat = logits.reshape(-1, logits.size(-1))
        return torch.multinomial(flat.softmax(dim=-1), 1).reshape(logits.shape[:-1])

    def _absorbing_categorical_reverse(
        self,
        current: torch.Tensor,
        proposed_clean: torch.Tensor,
        mask_id: int,
        step: int,
        deterministic: bool,
    ) -> torch.Tensor:
        """Sample q(x_{t-1}|x_t,x0_hat) for an absorbing MASK diffusion."""
        masked = current == mask_id
        if step == 0:
            return torch.where(masked, proposed_clean, current)

        alpha_bar_t = self.categorical_alpha_bars[step]
        alpha_bar_prev = self.categorical_alpha_bars[step - 1]
        beta_t = self.categorical_betas[step]
        reveal_probability = (
            alpha_bar_prev * beta_t / (1.0 - alpha_bar_t).clamp(min=1e-8)
        ).clamp(0.0, 1.0)

        if deterministic:
            reveal = torch.full_like(masked, bool(reveal_probability >= 0.5))
        else:
            reveal = torch.rand_like(current.float()) < reveal_probability

        reveal = masked & reveal
        still_masked = torch.full_like(current, mask_id)
        masked_previous = torch.where(reveal, proposed_clean, still_masked)
        # In an absorbing process, already revealed tokens never become masked again.
        return torch.where(masked, masked_previous, current)

    @staticmethod
    def _scaled_gradient(gradient: torch.Tensor | None, maximum: float = 3.0) -> torch.Tensor | None:
        if gradient is None:
            return None
        denominator = gradient.square().mean().sqrt().clamp(min=1e-6)
        return (gradient / denominator).clamp(min=-maximum, max=maximum)
    
    @staticmethod
    def _resolve_slot_budget_tensor(
        slot_budgets: Optional[
            Union[torch.Tensor, Sequence[int]]
        ],
        batch_size: int,
        max_slots: int,
        device: torch.device,
    ) -> torch.Tensor:
        if slot_budgets is None:
            budgets = torch.full(
                (batch_size,),
                max_slots,
                dtype=torch.long,
                device=device,
            )

        else:
            budgets = torch.as_tensor(
                slot_budgets,
                dtype=torch.long,
                device=device,
            ).reshape(-1)

            if budgets.numel() != batch_size:
                raise ValueError(
                    "slot_budgets must contain one value per sampled "
                    "candidate; "
                    f"expected {batch_size}, "
                    f"received {budgets.numel()}"
                )

        if ((budgets < 1) | (budgets > max_slots)).any():
            raise ValueError(
                "slot budgets must be between 1 and "
                f"max_slots={max_slots}"
            )

        return budgets
    @staticmethod
    def _constrain_active_logits(
        output: DenoiserOutput,
        allowed_slots: torch.Tensor,
    ) -> DenoiserOutput:
        active_logits = output.active_logits.clone()

        # Active class 0 means inactive.
        active_logits[..., 0] = torch.where(
            allowed_slots,
            active_logits[..., 0],
            torch.zeros_like(active_logits[..., 0]),
        )

        # Active class 1 means active.
        # A very negative logit makes prohibited slots inactive.
        active_logits[..., 1] = torch.where(
            allowed_slots,
            active_logits[..., 1],
            torch.full_like(
                active_logits[..., 1],
                -1e9,
            ),
        )

        return DenoiserOutput(
            active_logits,
            output.gate_logits,
            output.placement_logits,
            output.theta_noise,
        )

    def _expected_gate_error(
        self,
        active_logits: torch.Tensor,
        gate_logits: torch.Tensor,
        placement_logits: torch.Tensor,
        gate_error_matrix: torch.Tensor,
    ) -> torch.Tensor:

        # Probability that every slot is active.
        active_probability = (
            active_logits.softmax(dim=-1)[..., 1]
        )

        # Probability of each gate type.
        gate_probability = gate_logits.softmax(
            dim=-1
        )

        gate_count = self.vocab.gate_count
        placement_count = (
            self.vocab.placement_count
        )

        # ----------------------------------------
        # Construct gate-specific legal placements
        # ----------------------------------------
        legal = torch.zeros(
            (
                gate_count,
                placement_count,
            ),
            dtype=torch.bool,
            device=gate_logits.device,
        )

        for gate_id, gate_name in enumerate(
            self.vocab.gate_types
        ):

            if gate_name in {"CZ", "CNOT"}:
                legal[
                    gate_id,
                    self.vocab.max_qubits:
                ] = True

            else:
                legal[
                    gate_id,
                    :self.vocab.max_qubits
                ] = True

        # ----------------------------------------
        # P(placement | gate)
        # ----------------------------------------
        expanded_placement_logits = (
            placement_logits.unsqueeze(1).expand(
                -1,
                gate_count,
                -1,
            )
        )

        expanded_placement_logits = (
            expanded_placement_logits.masked_fill(
                ~legal.unsqueeze(0),
                -1e9,
            )
        )

        placement_probability = (
            expanded_placement_logits.softmax(
                dim=-1
            )
        )

        # ----------------------------------------
        # Convert physical error probability into
        # negative-log success cost:
        #
        # cost = -log(1 - error)
        # ----------------------------------------
        safe_errors = gate_error_matrix.clamp(
            min=0.0,
            max=1.0 - 1e-6,
        )

        error_cost_matrix = -torch.log1p(
            -safe_errors
        )

        # Expected placement error for each gate.
        expected_placement_cost = (
            placement_probability
            * error_cost_matrix.unsqueeze(0)
        ).sum(dim=-1)

        # Expected gate+placement cost per slot.
        expected_gate_cost = (
            gate_probability
            * expected_placement_cost
        ).sum(dim=-1)

        # Inactive slots should contribute nothing.
        total_expected_cost = (
            active_probability
            * expected_gate_cost
        ).sum()

        return total_expected_cost
    
    def _apply_gate_error_guidance(self, output: DenoiserOutput, gate_error_matrix: torch.Tensor, guidance_scale: float,)-> tuple[DenoiserOutput, list[float]]:
        active_outputs = []
        gate_outputs =[]
        placement_outputs = []
        error_costs: list[float] = []
        batch_size = output.active_logits.size(0)
        for index in range(batch_size):
            active_logits = (output.active_logits[index].detach().requires_grad_(True) )
            gate_logits = (output.gate_logits[index].detach().requires_grad_(True))
            placement_logits = (output.placement_logits[index].detach().requires_grad_(True))
            expected_error = ( self._expected_gate_error(active_logits, gate_logits, placement_logits, gate_error_matrix,))
            (  active_gradient, gate_gradient, placement_gradient,) = torch.autograd.grad(expected_error,[active_logits,gate_logits,placement_logits,],allow_unused=True,)
            active_gradient = self._scaled_gradient(active_gradient)
            gate_gradient = self._scaled_gradient(gate_gradient)
            placement_gradient = (self._scaled_gradient(placement_gradient))
            active_outputs.append(active_logits if active_gradient is None 
                                  else (active_logits - guidance_scale * active_gradient))
            gate_outputs.append(gate_logits
                                if gate_gradient is None 
                                else (gate_logits - guidance_scale * gate_gradient))
            placement_outputs.append(placement_logits
                                    if placement_gradient is None
                                    else (
                                        placement_logits - guidance_scale * placement_gradient)
                                    )
            error_costs.append(float(expected_error.detach().cpu()))
        guided_output = DenoiserOutput(torch.stack(active_outputs).detach(),
                                       torch.stack(gate_outputs).detach(),
                                       torch.stack(placement_outputs).detach(),
                                       output.theta_noise,)
        return guided_output, error_costs

    def _apply_predictor_guidance(
        self,
        output: DenoiserOutput,
        theta: torch.Tensor,
        predictor: FrozenEnergyPredictor,
        guidance_scale: float,
    ) -> tuple[DenoiserOutput, torch.Tensor, list[float]]:
        active_outputs, gate_outputs, placement_outputs, theta_outputs = [], [], [], []
        energies: list[float] = []
        for index in range(theta.size(0)):
            active_logits = output.active_logits[index].detach().requires_grad_(True)
            gate_logits = output.gate_logits[index].detach().requires_grad_(True)
            placement_logits = output.placement_logits[index].detach().requires_grad_(True)
            sample_theta = theta[index].detach().requires_grad_(True)
            guidance = predictor.guide(
                active_logits, gate_logits, placement_logits, sample_theta
            )
            active_gradient = self._scaled_gradient(guidance.active_gradient)
            gate_gradient = self._scaled_gradient(guidance.gate_gradient)
            placement_gradient = self._scaled_gradient(guidance.placement_gradient)
            theta_gradient = self._scaled_gradient(guidance.theta_gradient)
            active_outputs.append(
                active_logits
                if active_gradient is None
                else active_logits - guidance_scale * active_gradient
            )
            gate_outputs.append(
                gate_logits
                if gate_gradient is None
                else gate_logits - guidance_scale * gate_gradient
            )
            placement_outputs.append(
                placement_logits
                if placement_gradient is None
                else placement_logits - guidance_scale * placement_gradient
            )
            theta_outputs.append(
                sample_theta
                if theta_gradient is None
                else sample_theta - guidance_scale * theta_gradient
            )
            energies.append(float(guidance.energy.detach().cpu()))
        guided_output = DenoiserOutput(
            torch.stack(active_outputs).detach(),
            torch.stack(gate_outputs).detach(),
            torch.stack(placement_outputs).detach(),
            output.theta_noise,
        )
        return guided_output, torch.stack(theta_outputs).detach(), energies

    def sample(
        self,
        model: QuantumCircuitDenoiser,
        prompt_embeddings: torch.Tensor,
        max_slots: int,
        slot_budgets: Optional[Union[torch.Tensor, Sequence[int]]] =None,
        predictor: FrozenEnergyPredictor | None = None,
        predictor_guidance_scale: float = 0.0,
        gate_error_matrix: Optional[torch.Tensor] = None,
        gate_error_guidance_scale: float = 0.0,
        cfg_scale: float = 1.0,
        deterministic: bool = False,
    ) -> tuple[CircuitState, list[dict[str, Any]]]:
        model.eval()
        device = prompt_embeddings.device
        batch_size = prompt_embeddings.size(0)
        if gate_error_matrix is not None:
            gate_error_matrix = (gate_error_matrix.to(device))
        
        budgets = self._resolve_slot_budget_tensor(slot_budgets, batch_size, max_slots, device,)
        slot_indices = torch.arange(max_slots, device=device,).unsqueeze(0) 
        allowed_slots = ( slot_indices < budgets.unsqueeze(1))
        state = CircuitState(
            torch.full(
                (batch_size, max_slots),
                self.active_mask_id,
                dtype=torch.long,
                device=device,
            ),
            torch.full(
                (batch_size, max_slots),
                self.gate_mask_id,
                dtype=torch.long,
                device=device,
            ),
            torch.randn((batch_size, max_slots, 2), device=device),
            torch.full(
                (batch_size, max_slots),
                self.placement_mask_id,
                dtype=torch.long,
                device=device,
            ),
        )
        state.active = torch.where(allowed_slots, state.active, torch.zeros_like(state.active),)
        state.gate = torch.where(allowed_slots,state.gate, torch.zeros_like(state.gate),)
        state.placement = torch.where(allowed_slots,state.placement, torch.zeros_like(state.placement),)
        trace: list[dict[str, Any]] = []
        for step in reversed(range(self.timesteps)):
            timesteps = torch.full((batch_size,), step, dtype=torch.long, device=device)
            with torch.no_grad():
                conditional = model(
                    state,
                    timesteps,
                    prompt_embeddings,
                )
                if cfg_scale != 1.0:
                    unconditional = model(
                        state,
                        timesteps,
                        prompt_embeddings,
                        force_unconditional=True,
                    )
                    output = conditional.cfg(unconditional, cfg_scale)
                else:
                    output = conditional
            output = self._constrain_active_logits(output, allowed_slots,)
            beta = self.betas[step]
            alpha = self.alphas[step]
            alpha_bar = self.alpha_bars[step]
            previous_alpha_bar = (
                self.alpha_bars[step - 1]
                if step > 0
                else torch.tensor(1.0, device=device)
            )
            mean = (
                state.theta
                - beta / (1.0 - alpha_bar).sqrt().clamp(min=1e-6) * output.theta_noise
            ) / alpha.sqrt()
            if step > 0 and not deterministic:
                posterior_variance = beta * (1.0 - previous_alpha_bar) / (1.0 - alpha_bar)
                next_theta = mean + posterior_variance.sqrt() * torch.randn_like(mean)
            else:
                next_theta = mean
            energy_estimates: list[float] = []
            gate_error_estimates: list[float] = []
            gate_error_costs: list[float] = []
        
            if (
                predictor is not None
                and predictor_guidance_scale > 0
                and step <= int(self.timesteps * 0.75)
            ):
                # Clean-circuit predictor guidance is ramped in after the noisiest quarter.
                ramp = predictor_guidance_scale * (
                    1.0 - step / max(1, self.timesteps - 1)
                )
                output, next_theta, energy_estimates = self._apply_predictor_guidance(
                    output, next_theta, predictor, ramp
                )
                output=self._constrain_active_logits(output, allowed_slots,)
            if ( gate_error_matrix is not None and gate_error_guidance_scale > 0 and step <= int(self.timesteps * 0.75)):
                error_ramp = ( gate_error_guidance_scale * ( 1.0 - step / max(1, self.timesteps -1)))
                (output, gate_error_estimates,) = self._apply_gate_error_guidance(output, gate_error_matrix, error_ramp,)
                output = (self._constrain_active_logits(output, allowed_slots,))
            gate_guess = output.gate_logits.argmax(dim=-1)
            legal = self.vocab.legal_placement_mask(gate_guess)
            placement_logits = output.placement_logits.masked_fill(~legal, -1e9)
            proposed_active = self._sample_categorical(
                output.active_logits, deterministic or step == 0
            )
            proposed_gate = self._sample_categorical(
                output.gate_logits, deterministic or step == 0
            )
            proposed_placement = self._sample_categorical(
                placement_logits, deterministic or step == 0
            )
            next_active = self._absorbing_categorical_reverse(
                state.active, proposed_active, self.active_mask_id, step, deterministic
            )
            next_gate = self._absorbing_categorical_reverse(
                state.gate, proposed_gate, self.gate_mask_id, step, deterministic
            )
            next_placement = self._absorbing_categorical_reverse(
                state.placement,
                proposed_placement,
                self.placement_mask_id,
                step,
                deterministic,
            )
            next_active = torch.where(allowed_slots, next_active, torch.zeros_like(next_active),)
            next_gate = torch.where(allowed_slots, next_gate, torch.zeros_like(next_gate),)
            next_theta = torch.where(
                allowed_slots.unsqueeze(-1),
                next_theta,
                torch.zeros_like(next_theta),
            )
            next_placement = torch.where(allowed_slots, next_placement, torch.zeros_like(next_placement),)
            if step == 0:

                for batch_index in range(batch_size):
                    if not next_active[batch_index].any():
                        next_active[batch_index, 0] = 1
                
            state = CircuitState(next_active, next_gate, next_theta, next_placement)
            if energy_estimates or gate_error_estimates or step in {self.timesteps - 1, 0}:
                trace.append(
                    {
                        "step": step,
                        "predictor_energy": energy_estimates,
                        "gate_error_cost" : gate_error_estimates,
                        "slot_budgets": (budgets.detach().cpu().tolist()),
                    }
                )
        return repair_state(state, self.vocab), trace
