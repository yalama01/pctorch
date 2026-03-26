from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _flatten_per_sample(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim <= 1:
        return tensor
    return tensor.flatten(start_dim=1)


@dataclass(frozen=True)
class EnergyFunction:
    name: str

    def per_sample(self, activity: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def local_loss(self, target: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


@dataclass(frozen=True)
class SquaredErrorEnergy(EnergyFunction):
    name: str = "squared_error"

    def per_sample(self, activity: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        error = activity - prediction
        return 0.5 * _flatten_per_sample(error.square()).sum(dim=-1)

    def local_loss(self, target: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        return self.per_sample(target, prediction).mean()


@dataclass(frozen=True)
class CrossEntropyEnergy(EnergyFunction):
    name: str = "cross_entropy"

    def per_sample(self, activity: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        if activity.dtype in (torch.int32, torch.int64):
            return F.cross_entropy(prediction, activity, reduction="none")

        log_probs = F.log_softmax(prediction, dim=-1)
        return -(activity * log_probs).sum(dim=-1)

    def local_loss(self, target: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        return self.per_sample(target, prediction).mean()


SEEnergy = SquaredErrorEnergy()
CEEnergy = CrossEntropyEnergy()
