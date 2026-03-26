from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch

from .energy import EnergyFunction


@dataclass
class NodeState:
    name: str
    activity: torch.Tensor
    energy_fn: EnergyFunction | None
    free: bool
    clamped: bool


class PCSession:
    def __init__(self) -> None:
        self.nodes: Dict[str, NodeState] = {}
        self.last_total_energy: float | None = None
        self.last_local_loss: float | None = None

    def reset(self) -> None:
        self.nodes.clear()
        self.last_total_energy = None
        self.last_local_loss = None

    def has_node(self, name: str) -> bool:
        return name in self.nodes

    def add_node(
        self,
        name: str,
        activity: torch.Tensor,
        *,
        energy_fn: EnergyFunction | None,
        free: bool,
        clamped: bool,
    ) -> NodeState:
        node = NodeState(
            name=name,
            activity=activity,
            energy_fn=energy_fn,
            free=free,
            clamped=clamped,
        )
        self.nodes[name] = node
        return node

    def node(self, name: str) -> NodeState:
        return self.nodes[name]

    def free_parameters(self) -> List[torch.nn.Parameter]:
        return [
            node.activity
            for node in self.nodes.values()
            if node.free and isinstance(node.activity, torch.nn.Parameter)
        ]
