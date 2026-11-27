
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from ml.classification.dataset import ChestXrayDataset
from ml.classification.model import build_classifier
from ml.preprocessing.transforms import get_validation_transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data/processed/classification"
IMAGE_DIR = PROJECT_ROOT / "data/raw/nih-chest-xray/images/extracted"
MODEL_PATH =  (PROJECT_ROOT/ "models/classification/densenet121_finetuned_best.pth")


DEVICE = torch.device("cpu")
BATCH_SIZE = 4


def main():

    torch.set_num_threads(2)

    dataset = ChestXrayDataset(
        csv_path=str(DATA_DIR / "val.csv"),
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
        freeze_backbone=False,
    ).to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    labels = []
    probabilities = []

    with torch.inference_mode():

        for images, targets in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            positive_probs = torch.softmax(
                outputs,
                dim=1,
            )[:, 1]

            labels.extend(targets.numpy().tolist())

            probabilities.extend(
                positive_probs.cpu().numpy().tolist()
            )

    labels = torch.tensor(labels).numpy()
    probabilities = torch.tensor(probabilities).numpy()

    print("\n========== VALIDATION PROBABILITY ANALYSIS ==========")

    positive_scores = probabilities[labels == 1]
    negative_scores = probabilities[labels == 0]

    print(f"Validation samples: {len(labels)}")
    print(f"Pneumonia samples: {len(positive_scores)}")
    print(f"No Finding samples: {len(negative_scores)}")

    print("\nPneumonia probability distribution:")

    print(
        f"Positive images - Mean: {positive_scores.mean():.4f}"
    )

    print(
        f"Positive images - Min: {positive_scores.min():.4f}"
    )

    print(
        f"Positive images - Max: {positive_scores.max():.4f}"
    )

    print(
        f"Negative images - Mean: {negative_scores.mean():.4f}"
    )

    print(
        f"Negative images - Max: {negative_scores.max():.4f}"
    )

    if len(set(labels)) == 2:
        print(
            f"\nValidation ROC-AUC: "
            f"{roc_auc_score(labels, probabilities):.4f}"
        )

    print("\n========== THRESHOLD ANALYSIS ==========")

    for threshold in [0.05, 0.10, 0.15, 0.20, 0.25,
                      0.30, 0.35, 0.40, 0.45, 0.50]:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            labels,
            predictions,
            labels=[0, 1],
        ).ravel()

        precision = precision_score(
            labels,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            labels,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            labels,
            predictions,
            zero_division=0,
        )

        specificity = (
            tn / (tn + fp) if (tn + fp) else 0
        )

        print(
            f"\nThreshold: {threshold:.2f}"
            f"\nTP: {tp} | FP: {fp} | FN: {fn} | TN: {tn}"
            f"\nPrecision: {precision:.4f}"
            f" | Recall: {recall:.4f}"
            f" | F1: {f1:.4f}"
            f" | Specificity: {specificity:.4f}"
        )


if __name__ == "__main__":
    main()
