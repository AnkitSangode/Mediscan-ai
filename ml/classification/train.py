
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.classification.dataset import ChestXrayDataset
from ml.classification.model import (
    build_classifier,
    configure_finetuning,
    get_parameter_counts,
)
from ml.preprocessing.transforms import (
    get_train_transforms,
    get_validation_transforms,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data/processed/classification"

IMAGE_DIR = (
    PROJECT_ROOT
    / "data/raw/nih-chest-xray/images/extracted"
)

MODEL_DIR = PROJECT_ROOT / "models/classification"

BATCH_SIZE = 4
EPOCHS = 5
NUM_WORKERS = 0

BACKBONE_LR = 0.00001
CLASSIFIER_LR = 0.0001

DEVICE = torch.device("cpu")

CLASS_NAMES = {
    0: "No Finding",
    1: "Pneumonia",
}


# ============================================================
# Data Loading
# ============================================================

def create_dataloaders():

    train_dataset = ChestXrayDataset(
        csv_path=str(DATA_DIR / "train.csv"),
        image_dir=str(IMAGE_DIR),
        transform=get_train_transforms(),
    )

    val_dataset = ChestXrayDataset(
        csv_path=str(DATA_DIR / "val.csv"),
        image_dir=str(IMAGE_DIR),
        transform=get_validation_transforms(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    return train_dataset, train_loader, val_loader


# ============================================================
# Class Weights
# ============================================================

def calculate_class_weights():

    df = pd.read_csv(DATA_DIR / "train.csv")

    counts = (
        df["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    if (counts == 0).any():
        raise ValueError("Both classes must exist.")

    weights = len(df) / (2 * counts)

    class_weights = torch.tensor(
        weights.to_numpy(),
        dtype=torch.float32,
        device=DEVICE,
    )

    print("\nClass distribution:")

    for label, count in counts.items():
        print(f"{CLASS_NAMES[label]}: {count}")

    print("\nClass weights:")

    for label, weight in enumerate(class_weights.tolist()):
        print(f"{CLASS_NAMES[label]}: {weight:.4f}")

    return class_weights


# ============================================================
# Training
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    # Keep frozen feature blocks in evaluation mode.
    model.features.eval()

    # Enable training mode only for the final feature block.
    model.features.denseblock4.train()

    # Keep final BatchNorm running statistics fixed because
    # our CPU batch size is very small.
    model.features.norm5.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return (
        running_loss / total,
        correct / total,
    )


# ============================================================
# Validation
# ============================================================

def validate(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return (
        running_loss / total,
        correct / total,
    )


# ============================================================
# Main
# ============================================================

def main():

    torch.set_num_threads(2)
    torch.manual_seed(42)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading datasets...")

    train_dataset, train_loader, val_loader = (
        create_dataloaders()
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------

    class_weights = calculate_class_weights()

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # --------------------------------------------------------
    # Build and configure DenseNet121
    # --------------------------------------------------------

    print("\nBuilding DenseNet121...")

    model = build_classifier(
        num_classes=2,
        pretrained=True,
        freeze_backbone=False,
    )

    model = configure_finetuning(model)

    model = model.to(DEVICE)

    counts = get_parameter_counts(model)

    print("\nParameter configuration:")
    print("Total:", counts["total"])
    print("Trainable:", counts["trainable"])
    print("Frozen:", counts["frozen"])

    # --------------------------------------------------------
    # Separate learning rates
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        [
            {
                "params": model.features.denseblock4.parameters(),
                "lr": BACKBONE_LR,
            },
            {
                "params": model.features.norm5.parameters(),
                "lr": BACKBONE_LR,
            },
            {
                "params": model.classifier.parameters(),
                "lr": CLASSIFIER_LR,
            },
        ]
    )

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    best_val_loss = float("inf")

    checkpoint_path = (
        MODEL_DIR / "densenet121_finetuned_best.pth"
    )

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion,
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f}"
        )

        print(
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy:.4f}"
        )

        # Save best validation checkpoint.
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "validation_loss": val_loss,
                    "class_weights": class_weights.cpu(),
                    "class_names": CLASS_NAMES,
                    "parameter_counts": counts,
                },
                checkpoint_path,
            )

            print(
                f"Best model saved: {checkpoint_path}"
            )

    print("\nFine-tuning completed!")


if __name__ == "__main__":
    main()
