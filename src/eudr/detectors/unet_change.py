"""python -m eudr.detectors.unet_change --train data/chips/gee/train --val data/chips/gee/val"""

import argparse
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eudr.labels.change_mask import IGNORE


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1),
        nn.GroupNorm(8, o),
        nn.ReLU(),
        nn.Conv2d(o, o, 3, padding=1),
        nn.GroupNorm(8, o),
        nn.ReLU(),
    )


class UNet(nn.Module):
    """Early fusion: before and after are stacked into 16 input channels."""

    def __init__(self, ch=16, w=32):
        super().__init__()
        self.d1, self.d2, self.d3 = block(ch, w), block(w, w * 2), block(w * 2, w * 4)
        self.u2, self.u1 = block(w * 6, w * 2), block(w * 3, w)
        self.head = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        def up(t):
            return F.interpolate(t, scale_factor=2)

        a = self.d1(x)
        b = self.d2(F.max_pool2d(a, 2))
        c = self.d3(F.max_pool2d(b, 2))
        b = self.u2(torch.cat([up(c), b], 1))
        return self.head(self.u1(torch.cat([up(b), a], 1)))[:, 0]


def load(folder):
    files = sorted(Path(folder).glob("*.npz"))
    if not files:
        raise SystemExit(f"no chips in {folder}")
    data = [np.load(f) for f in files]
    return (
        torch.from_numpy(np.stack([d["x"] for d in data])),
        torch.from_numpy(np.stack([d["y"] for d in data])),
    )


def loss_fn(logit, y):
    keep = y != IGNORE
    p, t = logit[keep], y[keep].float()
    bce = F.binary_cross_entropy_with_logits(p, t)
    prob = torch.sigmoid(p)
    dice = 1 - (2 * (prob * t).sum() + 1) / (prob.sum() + t.sum() + 1)
    return bce + dice


@torch.no_grad()
def iou(model, x, y):
    model.eval()
    inter = union = 0
    for i in range(0, len(x), 8):
        keep = y[i : i + 8] != IGNORE
        pred = (model(x[i : i + 8]) > 0) & keep
        true = (y[i : i + 8] == 1) & keep
        inter += (pred & true).sum().item()
        union += (pred | true).sum().item()
    return inter / union if union else 0.0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True, help="chips from DIFFERENT areas than train")
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args(argv)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (xt, yt), (xv, yv) = load(a.train), load(a.val)
    xv, yv = xv.to(device), yv.to(device)
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("deforestation")
    with mlflow.start_run():
        mlflow.log_params({"epochs": a.epochs, "train_chips": len(xt), "val_chips": len(xv)})
        for epoch in range(a.epochs):
            model.train()
            for idx in torch.randperm(len(xt)).split(8):
                x, y = xt[idx].to(device), yt[idx].to(device)
                opt.zero_grad()
                loss_fn(model(x), y).backward()
                opt.step()
            score = iou(model, xv, yv)
            mlflow.log_metric("val_iou", score, step=epoch)
        mlflow.pytorch.log_model(
            model.cpu(),
            name="model",
            serialization_format="pickle",
            registered_model_name="deforestation-unet",
        )
    print(f"val_iou={score:.3f}")


if __name__ == "__main__":
    main()
