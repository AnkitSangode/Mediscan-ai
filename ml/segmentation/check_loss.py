
import torch

from ml.segmentation.model import build_model
from ml.segmentation.loss import build_segmentation_loss


def main():
    device = torch.device("cpu")

    model = build_model().to(device)
    model.train()

    loss_function = build_segmentation_loss()

    # Synthetic CT volume.
    image = torch.randn(
        1, 1, 32, 32, 16,
        device=device,
    )

    # Synthetic ground-truth mask.
    # Class 0 = background
    # Class 1 = foreground
    target = torch.randint(
        0, 2,
        (1, 1, 32, 32, 16),
        device=device,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4,
    )

    optimizer.zero_grad()

    logits = model(image)

    loss = loss_function(logits, target)

    print("Input shape:", tuple(image.shape))
    print("Logits shape:", tuple(logits.shape))
    print("Target shape:", tuple(target.shape))
    print("Loss:", loss.item())

    assert torch.isfinite(loss), "Loss is not finite."

    loss.backward()

    # Verify that gradients were calculated.
    gradients_found = any(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert gradients_found, "No gradients were calculated."

    optimizer.step()

    print("\nGradient calculation: PASSED")
    print("Optimizer update: PASSED")
    print("3D SEGMENTATION LOSS TEST PASSED")


if __name__ == "__main__":
    main()
