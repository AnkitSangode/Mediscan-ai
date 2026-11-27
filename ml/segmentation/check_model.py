
import torch

from ml.segmentation.model import build_model, count_parameters


def main():
    # CPU execution for your current hardware.
    device = torch.device("cpu")

    model = build_model(
        in_channels=1,
        out_channels=2,
    ).to(device)

    model.eval()

    # Small synthetic 3D volume.
    # Dimensions are divisible by the three downsampling stages.
    dummy_input = torch.randn(
        1, 1, 32, 32, 16,
        device=device,
    )

    print("Input shape:", tuple(dummy_input.shape))

    with torch.inference_mode():
        output = model(dummy_input)

    print("Output shape:", tuple(output.shape))

    total, trainable = count_parameters(model)

    print("Total parameters:", f"{total:,}")
    print("Trainable parameters:", f"{trainable:,}")

    # Expected output:
    # Batch = 1
    # Classes = 2
    # Spatial dimensions = 32 x 32 x 16

    assert output.shape == (1, 2, 32, 32, 16)

    assert torch.isfinite(output).all()

    print("\n3D U-NET SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
