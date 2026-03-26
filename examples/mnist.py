from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from pctorch import (
    CEEnergy,
    InferenceConfig,
    PCLayer,
    PCTrainer,
    PredictiveCodingModel,
    resolve_device,
)


class PCMLP(PredictiveCodingModel):
    def __init__(self, hidden_dims: tuple[int, ...] = (256, 256)) -> None:
        super().__init__()
        dims = (28 * 28, *hidden_dims)
        self.hidden = nn.ModuleList(
            [PCLayer(nn.Linear(dims[i], dims[i + 1]), post=nn.GELU()) for i in range(len(dims) - 1)]
        )
        self.output = PCLayer(nn.Linear(dims[-1], 10), energy_fn=CEEnergy)

    def pc_forward(self, ctx, x: torch.Tensor, target: torch.Tensor | None = None) -> torch.Tensor:
        h = x.flatten(start_dim=1)
        for idx, layer in enumerate(self.hidden):
            h = layer(ctx, f"hidden_{idx}", h)
        return self.output(
            ctx,
            "logits",
            h,
            target=target,
            clamp=target is not None,
            return_prediction=True,
        )


def build_dataloaders(
    data_dir: Path,
    batch_size: int,
    train_size: int | None,
    test_size: int | None,
) -> tuple[DataLoader, DataLoader]:
    transform = transforms.ToTensor()
    train = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    if train_size is not None:
        train = Subset(train, range(train_size))
    if test_size is not None:
        test = Subset(test, range(test_size))

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(trainer: PCTrainer, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = trainer.predict(x, None)
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        total_correct += (logits.argmax(dim=-1) == y).sum().item()
        total_examples += y.numel()
    return total_loss / total_examples, total_correct / total_examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-size", type=int, default=12000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pc-lr", type=float, default=3e-4)
    parser.add_argument("--activity-lr", type=float, default=0.15)
    parser.add_argument("--inference-steps", type=int, default=8)
    parser.add_argument("--inference-tol", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    print(f"using_device={device}")

    train_loader, test_loader = build_dataloaders(
        args.data_dir,
        args.batch_size,
        args.train_size,
        args.test_size,
    )

    model = PCMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.pc_lr)
    trainer = PCTrainer(
        model,
        InferenceConfig(
            max_steps=args.inference_steps,
            min_steps=1,
            tolerance=args.inference_tol,
            optimizer_factory=lambda params: torch.optim.SGD(params, lr=args.activity_lr, momentum=0.5),
        ),
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_examples = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            logits, metrics = trainer.train_batch(optimizer, x, y)
            train_loss_sum += F.cross_entropy(logits.detach(), y, reduction="sum").item()
            train_examples += y.numel()

        train_loss = train_loss_sum / train_examples
        test_loss, test_acc = evaluate(trainer, test_loader, device)
        print(
            f"epoch={epoch} "
            f"train_loss={train_loss:.4f} "
            f"test_loss={test_loss:.4f} "
            f"test_acc={test_acc:.4f} "
            f"last_inference_steps={metrics.inference_steps}"
        )


if __name__ == "__main__":
    main()
