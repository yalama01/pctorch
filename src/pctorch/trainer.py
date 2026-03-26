from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import torch

from .energy import EnergyFunction, SEEnergy
from .session import PCSession


Phase = Literal["init", "infer", "weight"]


@dataclass
class InferenceConfig:
    max_steps: int = 12
    min_steps: int = 1
    tolerance: float = 1e-3
    gradient_clip: float | None = None
    optimizer_factory: Callable[[list[torch.nn.Parameter]], torch.optim.Optimizer] | None = None

    def build_optimizer(self, params: list[torch.nn.Parameter]) -> torch.optim.Optimizer:
        factory = self.optimizer_factory or (lambda ps: torch.optim.SGD(ps, lr=0.1, momentum=0.0))
        return factory(params)


@dataclass
class BatchMetrics:
    energy: float
    local_loss: float
    inference_steps: int
    inference_grad_norm: float
    converged: bool


class PCContext:
    def __init__(self, session: PCSession, phase: Phase) -> None:
        self.session = session
        self.phase = phase
        self.energy_terms: list[torch.Tensor] = []
        self.local_losses: list[torch.Tensor] = []
        self.predictions: dict[str, torch.Tensor] = {}

    def observe(
        self,
        *,
        name: str,
        prediction: torch.Tensor,
        energy_fn: EnergyFunction | None = None,
        target: torch.Tensor | None = None,
        clamp: bool | None = None,
        learn_activity: bool = True,
        return_prediction: bool = False,
    ) -> torch.Tensor:
        clamp = bool(target is not None) if clamp is None else clamp
        energy_fn = energy_fn if energy_fn is not None else SEEnergy
        self.predictions[name] = prediction

        if self.phase == "init":
            if clamp:
                activity = target.detach()
                free = False
            else:
                activity = torch.nn.Parameter(prediction.detach().clone(), requires_grad=learn_activity)
                free = learn_activity

            self.session.add_node(
                name,
                activity,
                energy_fn=energy_fn,
                free=free,
                clamped=clamp,
            )
        else:
            activity = self.session.node(name).activity

        if self.phase == "infer":
            node = self.session.node(name)
            if node.energy_fn is not None:
                target_tensor = node.activity
                self.energy_terms.append(node.energy_fn.per_sample(target_tensor, prediction).sum())
            return prediction if return_prediction else node.activity

        if self.phase == "weight":
            node = self.session.node(name)
            if node.energy_fn is not None:
                target_tensor = node.activity.detach()
                self.local_losses.append(node.energy_fn.local_loss(target_tensor, prediction))
            return prediction.detach() if return_prediction else node.activity.detach()

        return prediction if return_prediction else self.session.node(name).activity

    @property
    def total_energy(self) -> torch.Tensor:
        if not self.energy_terms:
            device = next(iter(self.predictions.values())).device
            return torch.zeros((), device=device)
        return torch.stack(self.energy_terms).sum()

    @property
    def total_local_loss(self) -> torch.Tensor:
        if not self.local_losses:
            device = next(iter(self.predictions.values())).device
            return torch.zeros((), device=device)
        return torch.stack(self.local_losses).sum()


class PCTrainer:
    def __init__(self, model, inference: InferenceConfig | None = None) -> None:
        self.model = model
        self.inference = inference or InferenceConfig()

    def new_session(self) -> PCSession:
        return PCSession()

    def initialize(self, session: PCSession, *args, **kwargs) -> torch.Tensor:
        ctx = PCContext(session, "init")
        return self.model.pc_forward(ctx, *args, **kwargs)

    def relax(self, session: PCSession, *args, **kwargs) -> tuple[torch.Tensor, BatchMetrics]:
        params = session.free_parameters()
        if not params or self.inference.max_steps == 0:
            ctx = PCContext(session, "infer")
            output = self.model.pc_forward(ctx, *args, **kwargs)
            energy = float(ctx.total_energy.detach())
            session.last_total_energy = energy
            return output, BatchMetrics(
                energy=energy,
                local_loss=0.0,
                inference_steps=0,
                inference_grad_norm=0.0,
                converged=True,
            )

        optimizer = self.inference.build_optimizer(params)
        last_energy = 0.0
        last_grad_norm = 0.0
        converged = False
        output = None

        for step in range(self.inference.max_steps):
            optimizer.zero_grad(set_to_none=True)
            ctx = PCContext(session, "infer")
            output = self.model.pc_forward(ctx, *args, **kwargs)
            total_energy = ctx.total_energy
            grads = torch.autograd.grad(total_energy, params, allow_unused=True)

            grad_norms = []
            for param, grad in zip(params, grads):
                param.grad = grad
                if grad is not None:
                    grad_norms.append(grad.detach().norm())

            if self.inference.gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(params, self.inference.gradient_clip)

            last_energy = float(total_energy.detach())
            last_grad_norm = float(torch.stack(grad_norms).amax().detach()) if grad_norms else 0.0

            if step + 1 >= self.inference.min_steps and last_grad_norm <= self.inference.tolerance:
                converged = True
                break

            optimizer.step()

        if output is None:
            ctx = PCContext(session, "infer")
            output = self.model.pc_forward(ctx, *args, **kwargs)
            last_energy = float(ctx.total_energy.detach())

        session.last_total_energy = last_energy
        return output, BatchMetrics(
            energy=last_energy,
            local_loss=0.0,
            inference_steps=step + 1,
            inference_grad_norm=last_grad_norm,
            converged=converged,
        )

    def local_weight_loss(self, session: PCSession, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = PCContext(session, "weight")
        output = self.model.pc_forward(ctx, *args, **kwargs)
        local_loss = ctx.total_local_loss
        session.last_local_loss = float(local_loss.detach())
        return output, local_loss

    def train_batch(
        self,
        optimizer: torch.optim.Optimizer,
        *args,
        weight_gradient_clip: float | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, BatchMetrics]:
        session = self.new_session()
        self.initialize(session, *args, **kwargs)
        _, metrics = self.relax(session, *args, **kwargs)

        optimizer.zero_grad(set_to_none=True)
        output, local_loss = self.local_weight_loss(session, *args, **kwargs)
        local_loss.backward()
        if weight_gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), weight_gradient_clip)
        optimizer.step()

        metrics.local_loss = float(local_loss.detach())
        return output, metrics

    @torch.no_grad()
    def predict(self, *args, **kwargs) -> torch.Tensor:
        session = self.new_session()
        return self.initialize(session, *args, **kwargs)
