import torch

from ml.segmentation.loss import build_segmentation_loss


def main():
    torch.manual_seed(42)

    loss_function = build_segmentation_loss()

    # Simulate a batch of two 64³ CT patches.
    logits = torch.randn(
        2, 2, 64, 64, 64,
        requires_grad=True,
    )

    labels = torch.zeros(
        2, 1, 64, 64, 64,
        dtype=torch.long,
    )

    # Add synthetic cancer regions.
    labels[0, 0, 20:30, 20:30, 20:30] = 1
    labels[1, 0, 30:40, 30:40, 30:40] = 1

    loss = loss_function(logits, labels)

    print("Foreground Dice + CE loss test")
    print("-" * 45)
    print("Logits shape:", tuple(logits.shape))
    print("Labels shape:", tuple(labels.shape))
    print("Loss:", loss.item())

    assert torch.isfinite(loss)

    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    print("\nLoss:", "PASSED")
    print("Backward propagation:", "PASSED")
    print("Gradient validation:", "PASSED")


if __name__ == "__main__":
    main()