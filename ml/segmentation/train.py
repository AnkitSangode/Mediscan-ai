from pathlib import Path

import torch
from torch.optim import Adam

from ml.segmentation.model import build_model
from ml.segmentation.loss import build_segmentation_loss
from ml.segmentation.dataset import create_train_validation_loaders
from ml.segmentation.validation import validate_one_epoch


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

DEVICE = torch.device("cpu")

LEARNING_RATE = 1e-4
EPOCHS = 10
PATIENCE = 3
MIN_DELTA = 1e-4

DICE_WEIGHT = 1.0
CE_WEIGHT = 1.0

EXPERIMENT_NAME = "foreground_dice_ce_exp1"

CHECKPOINT_DIR = Path("models/segmentation")

LATEST_CHECKPOINT = (
    "latest_checkpoint_foreground_dice_ce_exp1.pth"
)

BEST_CHECKPOINT = (
    "best_model_foreground_dice_ce_exp1.pth"
)


# --------------------------------------------------
# Training: one epoch
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    loss_function,
    optimizer,
):
    model.train()

    total_loss = 0.0
    total_batches = 0

    for batch in loader:

        images = batch["image"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        predictions = model(images)

        loss = loss_function(
            predictions,
            labels,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite training loss detected."
            )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_batches += 1

        del images, labels, predictions, loss

    if total_batches == 0:
        raise RuntimeError(
            "Training loader contains no batches."
        )

    return total_loss / total_batches


# --------------------------------------------------
# Checkpoint management
# --------------------------------------------------

def save_checkpoint(
    model,
    optimizer,
    epoch,
    train_loss,
    validation_metrics,
    filename,
):
    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = CHECKPOINT_DIR / filename

    torch.save(
        {
            "experiment_name": EXPERIMENT_NAME,
            "epoch": epoch,

            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),

            "train_loss": train_loss,
            "validation_loss": validation_metrics["loss"],

            "validation_dice": validation_metrics["dice"],
            "validation_global_dice": validation_metrics["global_dice"],
            "validation_precision": validation_metrics["precision"],
            "validation_recall": validation_metrics["recall"],

            "validation_false_positive_voxels": (
                validation_metrics["false_positive_voxels"]
            ),

            "validation_false_negative_voxels": (
                validation_metrics["false_negative_voxels"]
            ),

            "learning_rate": LEARNING_RATE,

            "loss_configuration": {
                "type": "foreground_dice_plus_cross_entropy",
                "dice_weight": DICE_WEIGHT,
                "ce_weight": CE_WEIGHT,
                "class_weighting": False,
            },

            "training_configuration": {
                "patch_size": (64, 64, 64),
                "num_samples": 4,
                "positive_sampling_weight": 3,
                "negative_sampling_weight": 1,
                "validation_method": "full_volume_sliding_window",
            },
        },
        checkpoint_path,
    )

    print(f"Checkpoint saved: {checkpoint_path}")


# --------------------------------------------------
# Complete training workflow
# --------------------------------------------------

def train(
    model,
    train_loader,
    validation_loader,
    epochs=EPOCHS,
    patience=PATIENCE,
):
    loss_function = build_segmentation_loss()

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_dice = -1.0
    epochs_without_improvement = 0

    history = []

    for epoch in range(epochs):

        print("\n" + "=" * 60)
        print(f"Experiment: {EXPERIMENT_NAME}")
        print(f"Epoch {epoch + 1}/{epochs}")
        print("=" * 60)

        # -------------------------------
        # Training
        # -------------------------------

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            loss_function=loss_function,
            optimizer=optimizer,
        )

        # -------------------------------
        # Full-volume validation
        # -------------------------------

        validation_metrics = validate_one_epoch(
            model=model,
            loader=validation_loader,
        )

        validation_dice = validation_metrics["dice"]

        actual_voxels = validation_metrics["actual_voxels"]
        predicted_voxels = validation_metrics["predicted_voxels"]

        print("\nEPOCH SUMMARY")
        print("-" * 50)

        print(f"Training loss:       {train_loss:.6f}")
        print(f"Mean volume Dice:    {validation_dice:.6f}")

        print(
            "Global Dice:         "
            f"{validation_metrics['global_dice']:.6f}"
        )

        print(
            "Mean precision:      "
            f"{validation_metrics['precision']:.6f}"
        )

        print(
            "Mean recall:         "
            f"{validation_metrics['recall']:.6f}"
        )

        print(
            "False-positive voxels: "
            f"{validation_metrics['false_positive_voxels']:,}"
        )

        print(
            "False-negative voxels: "
            f"{validation_metrics['false_negative_voxels']:,}"
        )

        if actual_voxels > 0:
            print(
                "Prediction / ground-truth ratio: "
                f"{predicted_voxels / actual_voxels:.2f}x"
            )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **validation_metrics,
        })

        # -------------------------------
        # Save latest checkpoint
        # -------------------------------

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch + 1,
            train_loss=train_loss,
            validation_metrics=validation_metrics,
            filename=LATEST_CHECKPOINT,
        )

        # -------------------------------
        # Best checkpoint
        # -------------------------------

        if validation_dice > best_dice + MIN_DELTA:

            best_dice = validation_dice
            epochs_without_improvement = 0

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                train_loss=train_loss,
                validation_metrics=validation_metrics,
                filename=BEST_CHECKPOINT,
            )

            print("\nNew best full-volume validation Dice!")

        else:

            epochs_without_improvement += 1

            print(
                "\nNo mean Dice improvement: "
                f"{epochs_without_improvement}/{patience}"
            )

        # -------------------------------
        # Early stopping
        # -------------------------------

        if epochs_without_improvement >= patience:

            print("\nEarly stopping triggered.")
            break

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Best mean validation Dice: {best_dice:.6f}")

    return history


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    torch.set_num_threads(2)
    torch.manual_seed(42)

    print("MediScan AI - Foreground Dice + CE Experiment")
    print("-" * 60)

    print("Device:", DEVICE)
    print("Learning rate:", LEARNING_RATE)
    print("Epochs:", EPOCHS)
    print("Early stopping patience:", PATIENCE)

    print("Dice weight:", DICE_WEIGHT)
    print("Cross Entropy weight:", CE_WEIGHT)

    (
        training_dataset,
        validation_dataset,
        training_loader,
        validation_loader,
    ) = create_train_validation_loaders()

    print("\nDATASET")
    print("-" * 40)

    print("Training volumes:", len(training_dataset))
    print("Validation volumes:", len(validation_dataset))
    print("Training batches:", len(training_loader))
    print("Validation batches:", len(validation_loader))

    model = build_model().to(DEVICE)

    print("\n3D U-Net initialized.")

    history = train(
        model=model,
        train_loader=training_loader,
        validation_loader=validation_loader,
    )

    print("\nTRAINING HISTORY")
    print("-" * 60)

    for record in history:
        print(record)


if __name__ == "__main__":
    main()