
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ml.segmentation.model import build_model
from ml.segmentation.dataset import create_validation_loader
from ml.segmentation.validation import calculate_dice_score


DEVICE = torch.device("cpu")

CHECKPOINT_PATH = Path("models/segmentation/best_model.pth")

OUTPUT_DIR = Path("data/processed/segmentation_previews")

PREDICTION_PATH = OUTPUT_DIR / "predicted_mask.npy"

VISUALIZATION_PATH = (
    OUTPUT_DIR / "model_prediction_comparison.png"
)


def load_trained_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = build_model().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Trained model loaded successfully.")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(
        "Best checkpoint validation Dice: "
        f"{checkpoint['validation_dice']:.6f}"
    )

    return model


def generate_prediction(model, validation_loader):
    batch = next(iter(validation_loader))

    image = batch["image"].to(DEVICE)
    label = batch["label"].to(DEVICE)

    with torch.inference_mode():
        logits = model(image)
        prediction = torch.argmax(logits, dim=1)

    dice = calculate_dice_score(logits, label)

    image_array = image[0, 0].cpu().numpy()
    ground_truth = label[0, 0].cpu().numpy()
    predicted_mask = prediction[0].cpu().numpy()

    print("\nPrediction summary")
    print("------------------------------")
    print(f"Image shape: {image_array.shape}")
    print(f"Ground-truth cancer voxels: {np.sum(ground_truth == 1)}")
    print(f"Predicted cancer voxels: {np.sum(predicted_mask == 1)}")
    print(f"Patch Dice score: {dice:.6f}")

    return image_array, ground_truth, predicted_mask, dice


def save_prediction(predicted_mask):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(PREDICTION_PATH, predicted_mask)

    print(f"\nPrediction saved: {PREDICTION_PATH}")


def visualize_prediction(
    image,
    ground_truth,
    predicted_mask,
    dice,
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Select the axial slice containing the most
    # ground-truth cancer voxels.
    cancer_per_slice = np.sum(ground_truth == 1, axis=(0, 1))

    slice_index = int(np.argmax(cancer_per_slice))

    image_slice = image[:, :, slice_index]
    ground_truth_slice = ground_truth[:, :, slice_index]
    prediction_slice = predicted_mask[:, :, slice_index]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(image_slice, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original CT")
    axes[0].axis("off")

    axes[1].imshow(image_slice, cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(
        np.ma.masked_where(
            ground_truth_slice == 0,
            ground_truth_slice,
        ),
        cmap="Reds",
        alpha=0.55,
        vmin=0,
        vmax=1,
    )
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(image_slice, cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(
        np.ma.masked_where(
            prediction_slice == 0,
            prediction_slice,
        ),
        cmap="Blues",
        alpha=0.55,
        vmin=0,
        vmax=1,
    )
    axes[2].set_title("3D U-Net Prediction")
    axes[2].axis("off")

    fig.suptitle(
        f"3D U-Net Segmentation | "
        f"Slice {slice_index} | Patch Dice: {dice:.4f}",
        fontsize=14,
    )

    plt.tight_layout()
    plt.savefig(VISUALIZATION_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Visualization saved: {VISUALIZATION_PATH}")


def main():
    torch.set_num_threads(2)

    print("MediScan AI - 3D U-Net Inference")
    print("=" * 45)

    model = load_trained_model()

    _, validation_loader = create_validation_loader()

    image, ground_truth, predicted_mask, dice = (
        generate_prediction(model, validation_loader)
    )

    save_prediction(predicted_mask)

    visualize_prediction(
        image,
        ground_truth,
        predicted_mask,
        dice,
    )

    print("\nInference completed successfully.")


if __name__ == "__main__":
    main()
