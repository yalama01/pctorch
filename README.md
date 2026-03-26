# pctorch

`pctorch` is a small predictive-coding library built on top of PyTorch. This repo contains only the package code required to publish the library plus a single MNIST example script.

## Install

Install the package:

```bash
python -m pip install .
```

Install with the MNIST example dependency:

```bash
python -m pip install -e ".[examples]"
```

## Quickstart

```python
import torch
import torch.nn as nn

from pctorch import CEEnergy, InferenceConfig, PCLayer, PCTrainer, PredictiveCodingModel


class PCMLP(PredictiveCodingModel):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = PCLayer(nn.Linear(784, 256), post=nn.GELU())
        self.output = PCLayer(nn.Linear(256, 10), energy_fn=CEEnergy)

    def pc_forward(self, ctx, x: torch.Tensor, target: torch.Tensor | None = None) -> torch.Tensor:
        h = self.hidden(ctx, "hidden", x.flatten(1))
        return self.output(
            ctx,
            "logits",
            h,
            target=target,
            clamp=target is not None,
            return_prediction=True,
        )


model = PCMLP()
trainer = PCTrainer(model, InferenceConfig(max_steps=8))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

x = torch.randn(32, 1, 28, 28)
y = torch.randint(0, 10, (32,))

logits, metrics = trainer.train_batch(optimizer, x, y)
print(logits.shape, metrics)
```

## Example

Run the MNIST script:

```bash
python examples/mnist.py --data-dir data --epochs 3
```

The example uses `torchvision` and prints train loss and test accuracy for each epoch.
