"""Small U-Net baseline: one dry-season image -> what is cleared so far.

    python -m eudr.detectors.unet_optical --epochs 20
    python -m eudr.detectors.unet_optical --epochs 20 --test   # only once, for the final model

Compared in one table with an NDVI threshold. Writes data/results/<run>/ (config, metrics, model).
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from eudr.datasets.series import OpticalDataset, hide_unobserved
from eudr.detectors.unet_change import UNet, loss_fn
from eudr.eval.segmentation import PixelScores, ndvi_score

CHANNELS = 6


def random_flip(sample: dict) -> dict:
    """Training transform. A satellite image has no 'up', so flips and turns are all valid."""
    sample = hide_unobserved(sample)
    turns, mirror = int(torch.randint(4, ())), bool(torch.randint(2, ()))

    def move(t):
        t = torch.rot90(t, turns, (-2, -1))
        return t.flip(-1) if mirror else t

    return {"image": move(sample["image"]).clone(), "mask": move(sample["mask"]).clone()}


def train_epoch(model, loader, optimiser, device) -> float:
    model.train()
    losses = []
    for batch in loader:
        optimiser.zero_grad()
        loss = loss_fn(model(batch["image"].to(device)), batch["mask"].to(device))
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def score(model, loader, device) -> dict[tuple[str, str], PixelScores]:
    """Scores per (method, region), plus region 'all'."""
    model.eval()
    scores: dict[tuple[str, str], PixelScores] = {}
    for batch in loader:
        predictions = {
            "unet": torch.sigmoid(model(batch["image"].to(device))).cpu().numpy(),
            "ndvi_threshold": ndvi_score(batch["image"].numpy()),
        }
        label = batch["mask"].numpy()
        for method, prob in predictions.items():
            for i, region in enumerate(batch["region"]):
                for name in (region, "all"):
                    scores.setdefault((method, name), PixelScores()).add(prob[i], label[i])
    return scores


def metrics_table(scores, thresholds: dict[str, float], split: str) -> pd.DataFrame:
    rows = [
        {"split": split, "method": method, "region": region, "threshold": thresholds[method]}
        | found.at(thresholds[method])
        | {"fpr_at_90_recall": found.fpr_at_recall(0.9)}
        for (method, region), found in scores.items()
    ]
    return pd.DataFrame(rows).sort_values(["region", "method"], ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default="data/datasets/amazon_v2")
    p.add_argument("--manifest", default="configs/datasets/amazon_v2_manifest.geojson")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test", action="store_true", help="also score the unseen test region")
    a = p.parse_args(argv)

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def loader(split, transform, shuffle=False):
        data = OpticalDataset(a.root, a.manifest, split, transform=transform)
        return DataLoader(data, a.batch, shuffle=shuffle)

    train = loader("train", random_flip, shuffle=True)
    val = loader("val", hide_unobserved)
    model = UNet(CHANNELS, a.width).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=a.lr)
    out = Path("data/results") / f"unet_optical_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("cleared-so-far-optical")
    with mlflow.start_run(run_name=out.name):
        sizes = {"train_samples": len(train.dataset), "val_samples": len(val.dataset)}
        mlflow.log_params(vars(a) | sizes)
        best = -1.0
        for epoch in range(a.epochs):
            loss = train_epoch(model, train, optimiser, device)
            f1 = score(model, val, device)["unet", "all"].at(0.5)["f1"]
            mlflow.log_metrics({"train_loss": loss, "val_f1": f1}, step=epoch)
            print(f"epoch {epoch + 1}/{a.epochs} loss={loss:.3f} val_f1={f1:.3f}", flush=True)
            if f1 > best:
                best = f1
                torch.save(model.state_dict(), out / "model.pt")

        if best >= 0:
            model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
        # Both thresholds come from train, so neither method has seen the scored split.
        on_train = score(model, loader("train", hide_unobserved), device)
        methods = ("unet", "ndvi_threshold")
        thresholds = {m: on_train[m, "all"].best_threshold() for m in methods}
        tables = [metrics_table(score(model, val, device), thresholds, "val")]
        if a.test:
            test = score(model, loader("test", hide_unobserved), device)
            tables.append(metrics_table(test, thresholds, "test"))
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(out / "metrics.csv", index=False)
        (out / "config.json").write_text(json.dumps(vars(a) | sizes, indent=2), encoding="utf-8")
        mlflow.log_artifacts(str(out))
    print(table.round(3).to_string(index=False), f"\nwritten to {out}", sep="\n")


if __name__ == "__main__":
    main()
