import torch
import torch.nn as nn
from monai.losses import DiceLoss


class ForegroundDiceCrossEntropyLoss(nn.Module):
    """
    Combined foreground Dice + Cross Entropy loss.

    Model output:
        (B, 2, D, H, W) raw logits

    Target:
        (B, 1, D, H, W) integer class labels
    """

    def __init__(
        self,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
    ):
        super().__init__()

        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

        self.dice_loss = DiceLoss(
            include_background=False,
            to_onehot_y=True,
            softmax=True,
            reduction="mean",
        )

        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, logits, labels):
        if logits.ndim != 5 or labels.ndim != 5:
            raise ValueError(
                "Expected logits and labels to have 5 dimensions."
            )

        if logits.shape[0] != labels.shape[0]:
            raise ValueError("Batch sizes do not match.")

        if logits.shape[2:] != labels.shape[2:]:
            raise ValueError("Spatial dimensions do not match.")

        if labels.shape[1] != 1:
            raise ValueError(
                "Expected labels with one channel."
            )

        targets = labels[:, 0].long()

        if not torch.all((targets == 0) | (targets == 1)):
            raise ValueError(
                "Targets must contain only classes 0 and 1."
            )

        foreground_dice = self.dice_loss(logits, labels)
        cross_entropy = self.ce_loss(logits, targets)

        total_loss = (
            self.dice_weight * foreground_dice
            + self.ce_weight * cross_entropy
        )

        return total_loss


def build_segmentation_loss():
    return ForegroundDiceCrossEntropyLoss(
        dice_weight=1.0,
        ce_weight=1.0,
    )