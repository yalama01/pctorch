from __future__ import annotations

import abc

import torch.nn as nn


class PredictiveCodingModel(nn.Module, metaclass=abc.ABCMeta):
    @abc.abstractmethod
    def pc_forward(self, ctx, *args, **kwargs):
        raise NotImplementedError
