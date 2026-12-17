import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import make_loaders
from model import build_model
from utils import compute_metrics, get_device, predict, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/chest_xray")
    p.add_argument("--model", default="resnet18", choices=["resnet18", "simple_cnn"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=None,
                   help="Defaults to results/<model>")
    return p.parse_args()


def train_one_epoch(model, loader, criterion, optimiser, device):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimiser.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimiser.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir or f"results/{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)

    loaders, classes, counts = make_loaders(
        args.data_dir, args.batch_size, args.img_size, seed=args.seed)
    print(f"Device: {device} | classes: {classes} | train counts: {counts.tolist()}")

    model = build_model(args.model, pretrained=True).to(device)

    # Weight the loss by inverse class frequency to handle imbalance.
    weights = (counts.sum() / (len(counts) * counts)).float().to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "val_auc": [], "val_recall": []}
    best_auc, bad_epochs = -1.0, 0

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, loaders["train"], criterion, optimiser, device)
        probs, labels = predict(model, loaders["val"], device)
        m = compute_metrics(probs, labels)
        history["train_loss"].append(loss)
        history["val_auc"].append(m["auc"])
        history["val_recall"].append(m["recall"])
        print(f"Epoch {epoch:02d} | train loss {loss:.4f} | "
              f"val AUC {m['auc']:.4f} | val recall {m['recall']:.4f}")

        if m["auc"] > best_auc:
            best_auc, bad_epochs = m["auc"], 0
            torch.save({"model": model.state_dict(), "arch": args.model,
                        "classes": classes, "img_size": args.img_size},
                       out_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping.")
                break

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["train_loss"]); ax[0].set_title("Train loss")
    ax[1].plot(history["val_auc"], label="AUC")
    ax[1].plot(history["val_recall"], label="Recall")
    ax[1].set_title("Validation"); ax[1].legend()
    for a in ax:
        a.set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    print(f"Best val AUC: {best_auc:.4f}. Saved to {out_dir}")


if __name__ == "__main__":
    main()
