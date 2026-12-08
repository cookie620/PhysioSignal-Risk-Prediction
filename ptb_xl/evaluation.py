
"""Evaluate PulseAttNet on the independent PTB-XL test set.

Run from the repository root:
    python -m ptb_xl.evaluation --data-root PATH
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from .dataset import build_datasets, CLASS_NAMES
from .models.pulseattnet import PulseAttNet


NUM_CLASSES = len(CLASS_NAMES)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--data-root",
        required=True,
        help="Path to the PTB-XL dataset directory.",
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/ptb_xl/best_model.pth",
        help="Path to the best model checkpoint.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/ptb_xl/evaluation",
    )

    return parser.parse_args()


def load_model(checkpoint_path, device):
    """Load PulseAttNet and its trained parameters."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model = PulseAttNet(
        input_channels=12,
        num_classes=NUM_CLASSES,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint


def evaluate(model, test_loader, device):
    """Run inference on the independent test set."""

    criterion = torch.nn.CrossEntropyLoss()

    y_true = []
    y_pred = []
    y_probs = []
    total_loss = 0.0

    model.eval()

    with torch.no_grad():
        for signals, labels in test_loader:
            signals = signals.to(device)
            labels = labels.reshape(-1).long().to(device)

            _, logits, _ = model(signals)

            loss = criterion(logits, labels)
            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)

            total_loss += loss.item()

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predictions.cpu().numpy())
            y_probs.extend(probabilities.cpu().numpy())

    if not y_true:
        raise ValueError("Test dataset is empty.")

    average_loss = total_loss / len(test_loader)

    return (
        np.asarray(y_true),
        np.asarray(y_pred),
        np.asarray(y_probs),
        average_loss,
    )


def calculate_metrics(y_true, y_pred, y_probs, test_loss):
    """Calculate multi-class classification metrics."""

    metrics = {
        "test_loss": float(test_loss),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "precision_weighted": precision_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_weighted": recall_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
    }

    try:
        metrics["auroc_weighted_ovr"] = roc_auc_score(
            y_true,
            y_probs,
            labels=np.arange(NUM_CLASSES),
            multi_class="ovr",
            average="weighted",
        )
    except ValueError:
        metrics["auroc_weighted_ovr"] = None

    try:
        metrics["auroc_macro_ovr"] = roc_auc_score(
            y_true,
            y_probs,
            labels=np.arange(NUM_CLASSES),
            multi_class="ovr",
            average="macro",
        )
    except ValueError:
        metrics["auroc_macro_ovr"] = None

    # Calculate AUROC for each class.
    for class_id, class_name in enumerate(CLASS_NAMES):
        binary_true = (y_true == class_id).astype(int)

        if len(np.unique(binary_true)) == 2:
            metrics[f"auroc_{class_name}"] = roc_auc_score(
                binary_true,
                y_probs[:, class_id],
            )
        else:
            metrics[f"auroc_{class_name}"] = None

    return metrics


def save_confusion_matrix(y_true, y_pred, output_path):
    """Save the confusion matrix."""

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES,
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    ax.set_title("PTB-XL Test Set Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_roc_curves(y_true, y_probs, output_path):
    """Plot one-vs-rest ROC curves for individual classes."""

    fig, ax = plt.subplots(figsize=(8, 7))

    for class_id, class_name in enumerate(CLASS_NAMES):
        binary_true = (y_true == class_id).astype(int)

        # ROC cannot be calculated if only one class is present.
        if len(np.unique(binary_true)) < 2:
            print(f"Skipping ROC for {class_name}: only one label present.")
            continue

        fpr, tpr, _ = roc_curve(
            binary_true,
            y_probs[:, class_id],
        )

        class_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            label=f"{class_name} (AUC = {class_auc:.3f})",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest ROC Curves")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def main(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Rebuild the same patient-level split as the training script.
    _, _, test_set = build_datasets(
        args.data_root,
        seed=args.seed,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
    )

    print(f"Test samples: {len(test_set)}")

    model, checkpoint = load_model(
        checkpoint_path,
        device,
    )

    print(
        f"Loaded checkpoint from epoch: "
        f"{checkpoint.get('epoch', 'unknown')}"
    )

    y_true, y_pred, y_probs, test_loss = evaluate(
        model,
        test_loader,
        device,
    )

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_probs,
        test_loss,
    )

    # Save evaluation metrics.
    with (output_dir / "metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    # Save detailed classification report.
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        output_dir / "classification_report.csv",
        encoding="utf-8-sig",
    )

    # Save predictions and class probabilities.
    prediction_data = {
        "y_true": y_true,
        "y_pred": y_pred,
    }

    for class_id, class_name in enumerate(CLASS_NAMES):
        prediction_data[f"prob_{class_name}"] = y_probs[:, class_id]

    pd.DataFrame(prediction_data).to_csv(
        output_dir / "predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Save visualizations.
    save_confusion_matrix(
        y_true,
        y_pred,
        output_dir / "confusion_matrix.png",
    )

    save_roc_curves(
        y_true,
        y_probs,
        output_dir / "roc_curves.png",
    )

    print("\nTest Set Results")
    print("=" * 40)

    for name, value in metrics.items():
        if value is None:
            print(f"{name}: N/A")
        else:
            print(f"{name}: {value:.4f}")

    print("\nClassification Report")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=np.arange(NUM_CLASSES),
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    args = parse_args()
    main(args)
