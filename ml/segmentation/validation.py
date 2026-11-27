import torch
from monai.inferers import sliding_window_inference


DEVICE = torch.device("cpu")

PATCH_SIZE = (64, 64, 64)
OVERLAP = 0.25
EPSILON = 1e-8


def calculate_volume_metrics(logits, labels):
    """
    Calculate foreground segmentation metrics.

    Class 0: Background
    Class 1: Cancer

    Empty-mask convention:
        If prediction and target are both empty, Dice = 1.
        If both are empty, precision and recall = 1.
    """

    predictions = torch.argmax(logits, dim=1) == 1
    targets = labels[:, 0].long() == 1

    batch_metrics = []

    total_intersection = 0
    total_predicted = 0
    total_actual = 0

    for index in range(predictions.shape[0]):
        pred = predictions[index]
        target = targets[index]

        true_positive = torch.logical_and(
            pred, target
        ).sum().item()

        predicted_voxels = pred.sum().item()
        actual_voxels = target.sum().item()

        false_positive = predicted_voxels - true_positive
        false_negative = actual_voxels - true_positive

        dice = (
            2.0 * true_positive + EPSILON
        ) / (
            predicted_voxels + actual_voxels + EPSILON
        )

        if predicted_voxels == 0:
            precision = 1.0 if actual_voxels == 0 else 0.0
        else:
            precision = true_positive / predicted_voxels

        if actual_voxels == 0:
            recall = 1.0 if predicted_voxels == 0 else 0.0
        else:
            recall = true_positive / actual_voxels

        batch_metrics.append({
            "dice": dice,
            "precision": precision,
            "recall": recall,
            "intersection": int(true_positive),
            "true_positive_voxels": int(true_positive),
            "false_positive_voxels": int(false_positive),
            "false_negative_voxels": int(false_negative),
            "predicted_voxels": int(predicted_voxels),
            "actual_voxels": int(actual_voxels),
        })

        total_intersection += true_positive
        total_predicted += predicted_voxels
        total_actual += actual_voxels

    global_dice = (
        2.0 * total_intersection + EPSILON
    ) / (
        total_predicted + total_actual + EPSILON
    )

    return {
        "per_volume": batch_metrics,
        "global_dice": global_dice,
        "total_intersection": int(total_intersection),
        "total_predicted_voxels": int(total_predicted),
        "total_actual_voxels": int(total_actual),
    }


def evaluate_probability_thresholds(logits, labels):
    """
    Diagnostic threshold analysis on the supplied volume.

    This does not change model weights or the final
    argmax-based validation metrics.
    """

    probabilities = torch.softmax(logits, dim=1)[:, 1]
    targets = labels[:, 0].long() == 1

    thresholds = [0.50, 0.60, 0.70, 0.80, 0.90]

    print("\nPROBABILITY THRESHOLD ANALYSIS")
    print("-" * 65)
    print(
        f"{'Threshold':<12}"
        f"{'Dice':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'Predicted':<15}"
    )

    results = []

    for threshold in thresholds:
        predictions = probabilities >= threshold

        tp = torch.logical_and(
            predictions, targets
        ).sum().item()

        predicted = predictions.sum().item()
        actual = targets.sum().item()

        dice = (
            2.0 * tp + EPSILON
        ) / (
            predicted + actual + EPSILON
        )

        precision = (
            tp / predicted if predicted > 0
            else (1.0 if actual == 0 else 0.0)
        )

        recall = (
            tp / actual if actual > 0
            else (1.0 if predicted == 0 else 0.0)
        )

        results.append({
            "threshold": threshold,
            "dice": dice,
            "precision": precision,
            "recall": recall,
            "predicted_voxels": int(predicted),
        })

        print(
            f"{threshold:<12.2f}"
            f"{dice:<12.6f}"
            f"{precision:<12.6f}"
            f"{recall:<12.6f}"
            f"{predicted:<15,}"
        )

    return results


def validate_one_epoch(model, loader, loss_function=None):
    """
    Evaluate complete CT volumes using sliding-window inference.

    Validation:
    - Does not use ground-truth-guided cropping.
    - Uses argmax for the primary segmentation metrics.
    - Reports mean per-volume and global Dice.
    - Reports foreground precision, recall and voxel counts.

    Validation loss is not calculated in this CPU-safe
    full-volume evaluation implementation.
    """

    model.eval()

    dice_scores = []
    precision_scores = []
    recall_scores = []

    total_intersection = 0
    total_predicted_voxels = 0
    total_actual_voxels = 0

    total_false_positive = 0
    total_false_negative = 0

    total_volumes = 0

    with torch.inference_mode():

        for batch_index, batch in enumerate(loader):

            images = batch["image"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            if images.ndim != 5 or labels.ndim != 5:
                raise ValueError(
                    "Expected full-volume tensors with 5 dimensions."
                )

            if images.shape != labels.shape:
                raise ValueError(
                    f"Image/label shape mismatch: "
                    f"{images.shape} vs {labels.shape}"
                )

            if images.shape[0] != 1:
                raise ValueError(
                    "Full-volume validation requires batch size 1."
                )

            logits = sliding_window_inference(
                inputs=images,
                roi_size=PATCH_SIZE,
                sw_batch_size=1,
                predictor=model,
                overlap=OVERLAP,
                mode="constant",
            )

            if batch_index == 0:
                print(
                    "\nThreshold diagnostic is based only "
                    "on validation volume 1."
                )
                evaluate_probability_thresholds(logits, labels)

            metrics = calculate_volume_metrics(
                logits,
                labels,
            )

            volume_metrics = metrics["per_volume"][0]

            dice = volume_metrics["dice"]
            precision = volume_metrics["precision"]
            recall = volume_metrics["recall"]

            predicted_voxels = volume_metrics["predicted_voxels"]
            actual_voxels = volume_metrics["actual_voxels"]

            false_positive = volume_metrics["false_positive_voxels"]
            false_negative = volume_metrics["false_negative_voxels"]

            dice_scores.append(dice)
            precision_scores.append(precision)
            recall_scores.append(recall)

            total_intersection += volume_metrics["intersection"]
            total_predicted_voxels += predicted_voxels
            total_actual_voxels += actual_voxels

            total_false_positive += false_positive
            total_false_negative += false_negative

            total_volumes += 1

            print(
                f"\nValidation volume {batch_index + 1}"
            )
            print("-" * 45)
            print(f"Image shape: {tuple(images.shape[2:])}")
            print(f"Dice: {dice:.6f}")
            print(f"Precision: {precision:.6f}")
            print(f"Recall: {recall:.6f}")

            print(f"Actual cancer voxels: {actual_voxels:,}")
            print(f"Predicted cancer voxels: {predicted_voxels:,}")
            print(
                f"True positive voxels: "
                f"{volume_metrics['true_positive_voxels']:,}"
            )
            print(f"False positive voxels: {false_positive:,}")
            print(f"False negative voxels: {false_negative:,}")

            if actual_voxels > 0:
                print(
                    "Prediction / ground-truth ratio: "
                    f"{predicted_voxels / actual_voxels:.2f}x"
                )

            del images, labels, logits, metrics

    if total_volumes == 0:
        raise RuntimeError(
            "Validation loader contains no volumes."
        )

    mean_dice = sum(dice_scores) / total_volumes
    mean_precision = sum(precision_scores) / total_volumes
    mean_recall = sum(recall_scores) / total_volumes

    global_dice = (
        2.0 * total_intersection + EPSILON
    ) / (
        total_predicted_voxels
        + total_actual_voxels
        + EPSILON
    )

    print("\n" + "=" * 55)
    print("FULL-VOLUME VALIDATION SUMMARY")
    print("=" * 55)

    print(f"Volumes evaluated: {total_volumes}")
    print(f"Mean Dice: {mean_dice:.6f}")
    print(f"Global Dice: {global_dice:.6f}")
    print(f"Mean precision: {mean_precision:.6f}")
    print(f"Mean recall: {mean_recall:.6f}")

    print(f"Total actual cancer voxels: {total_actual_voxels:,}")
    print(f"Total predicted cancer voxels: {total_predicted_voxels:,}")
    print(f"Total false-positive voxels: {total_false_positive:,}")
    print(f"Total false-negative voxels: {total_false_negative:,}")

    return {
        "loss": None,
        "dice": mean_dice,
        "global_dice": global_dice,
        "precision": mean_precision,
        "recall": mean_recall,
        "volumes": total_volumes,
        "batches": total_volumes,
        "actual_voxels": total_actual_voxels,
        "predicted_voxels": total_predicted_voxels,
        "false_positive_voxels": total_false_positive,
        "false_negative_voxels": total_false_negative,
    }


if __name__ == "__main__":
    print("MediScan AI - Full-volume validation module")