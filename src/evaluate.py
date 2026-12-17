import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_curve

from data import make_loaders
from model import build_model
from utils import compute_metrics, get_device, predict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/chest_xray")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device)
    classes = ckpt["classes"]

    model = build_model(ckpt["arch"], pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])

    loaders, _, _ = make_loaders(args.data_dir, img_size=ckpt["img_size"])
    probs, labels = predict(model, loaders["test"], device)
    metrics = compute_metrics(probs, labels, args.threshold)
    print(json.dumps(metrics, indent=2))

    out_dir = Path(args.checkpoint).parent
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Confusion matrix
    preds = (probs >= args.threshold).astype(int)
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)

    # ROC curve
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {metrics['auc']:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(); fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=150)
    print(f"Saved plots and test_metrics.json to {out_dir}")


if __name__ == "__main__":
    main()
