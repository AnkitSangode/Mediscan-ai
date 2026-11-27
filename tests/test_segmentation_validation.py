
import torch

from ml.segmentation.validation import calculate_volume_metrics


def test_perfect_segmentation_prediction():
    labels = torch.zeros(1, 1, 8, 8, 8)
    labels[:, :, 2:5, 2:5, 2:5] = 1

    logits = torch.zeros(1, 2, 8, 8, 8)
    logits[:, 0] = 1

    logits[:, 0, 2:5, 2:5, 2:5] = 0
    logits[:, 1, 2:5, 2:5, 2:5] = 2

    result = calculate_volume_metrics(logits, labels)
    metrics = result["per_volume"][0]

    assert abs(metrics["dice"] - 1.0) < 1e-6
    assert abs(metrics["precision"] - 1.0) < 1e-6
    assert abs(metrics["recall"] - 1.0) < 1e-6


def test_completely_incorrect_prediction():
    labels = torch.zeros(1, 1, 8, 8, 8)
    labels[:, :, 2:5, 2:5, 2:5] = 1

    logits = torch.zeros(1, 2, 8, 8, 8)
    logits[:, 0] = 2
    logits[:, 1, 5:7, 5:7, 5:7] = 3

    result = calculate_volume_metrics(logits, labels)
    metrics = result["per_volume"][0]

    assert metrics["dice"] < 1e-6
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0


def test_both_prediction_and_target_are_empty():
    labels = torch.zeros(1, 1, 8, 8, 8)
    logits = torch.zeros(1, 2, 8, 8, 8)

    logits[:, 0] = 2

    result = calculate_volume_metrics(logits, labels)
    metrics = result["per_volume"][0]

    assert metrics["dice"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["predicted_voxels"] == 0
    assert metrics["actual_voxels"] == 0
