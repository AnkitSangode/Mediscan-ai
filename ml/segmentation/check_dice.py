
import torch

from ml.segmentation.validation import calculate_volume_metrics



def main():
    print("Testing Dice score calculation")
    print("-" * 40)

    # Case 1: Perfect prediction.
    labels = torch.zeros(1, 1, 8, 8, 8)
    labels[:, :, 2:5, 2:5, 2:5] = 1

    logits = torch.zeros(1, 2, 8, 8, 8)

    logits[:, 0] = 1
    logits[:, 0, 2:5, 2:5, 2:5] = 0
    logits[:, 1, 2:5, 2:5, 2:5] = 2

    perfect_dice = calculate_volume_metrics(logits, labels)["per_volume"][0]["dice"]

    print("Perfect prediction Dice:", perfect_dice)

    assert abs(perfect_dice - 1.0) < 1e-6

    # Case 2: Completely incorrect prediction.
    wrong_logits = torch.zeros(1, 2, 8, 8, 8)

    wrong_logits[:, 0] = 2
    wrong_logits[:, 1, 5:7, 5:7, 5:7] = 3

    wrong_dice = calculate_volume_metrics(logits, labels)["per_volume"][0]["dice"]

    print("Incorrect prediction Dice:", wrong_dice)

    assert wrong_dice < 1e-6

    print("\nDICE CALCULATION TEST PASSED")


if __name__ == "__main__":
    main()
