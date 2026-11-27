
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from ml.classification.dataset import ChestXrayDataset
from ml.classification.model import build_classifier
from ml.preprocessing.transforms import get_validation_transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data/processed/classification"
IMAGE_DIR = PROJECT_ROOT / "data/raw/nih-chest-xray/images/extracted"
MODEL_PATH = PROJECT_ROOT / "models/classification/densenet121_best.pth"

DEVICE = torch.device("cpu")
BATCH_SIZE = 4


def main():
    torch.set_num_threads(2)

    dataset = ChestXrayDataset(
        csv_path=str(DATA_DIR / "test.csv"),
        image_dir=str(IMAGE_DIR),
        transform=get_validation_transforms(),
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = build_classifier(
        num_classes=2,
        pretrained=False,
        freeze_backbone=True,
    ).to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.numpy().tolist())
            all_predictions.extend(predictions.cpu().numpy().tolist())
            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy().tolist()
            )

    accuracy = accuracy_score(all_labels, all_predictions)

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    print("\n========== TEST RESULTS ==========")
    print(f"Test samples: {len(all_labels)}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=[0, 1],
            target_names=["No Finding", "Pneumonia"],
            zero_division=0,
        )
    )

    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")

    if len(set(all_labels)) == 2:
        auc = roc_auc_score(all_labels, all_probabilities)
        print(f"ROC-AUC: {auc:.4f}")
    else:
        print("ROC-AUC unavailable: test set contains only one class.")

    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()
