from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from .energy import EnergyFunction, SEEnergy


class PCLayer(nn.Module):
    def __init__(
        self,
        module: nn.Module,
        *,
        energy_fn: EnergyFunction | None = None,
        post: nn.Module | Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.module = module
        self.post = post
        self.energy_fn = energy_fn if energy_fn is not None else SEEnergy

    def predict(self, *inputs, **kwargs) -> torch.Tensor:
        prediction = self.module(*inputs, **kwargs)
        if self.post is not None:
            prediction = self.post(prediction)
        return prediction

    def forward(
        self,
        ctx,
        name: str,
        *inputs,
        target: torch.Tensor | None = None,
        clamp: bool | None = None,
        learn_activity: bool = True,
        return_prediction: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        prediction = self.predict(*inputs, **kwargs)
        return ctx.observe(
            name=name,
            prediction=prediction,
            energy_fn=self.energy_fn,
            target=target,
            clamp=clamp,
            learn_activity=learn_activity,
            return_prediction=return_prediction,
        )


class PCIdentity(nn.Module):
    def forward(self, ctx, name: str, tensor: torch.Tensor, **kwargs) -> torch.Tensor:
        return ctx.observe(name=name, prediction=tensor, **kwargs)
