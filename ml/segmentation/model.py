
import torch
from monai.networks.nets import UNet


def build_model(
    in_channels: int = 1,
    out_channels: int = 2,
) -> UNet:
    """
    Build a 3D U-Net for volumetric medical image segmentation.

    Args:
        in_channels: Number of input image channels.
        out_channels: Number of output segmentation classes.

    Returns:
        Configured MONAI 3D U-Net.
    """

    model = UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,

        # Feature channels at successive encoder levels.
        channels=(16, 32, 64, 128),

        # Downsampling operations between levels.
        strides=(2, 2, 2),

        # Residual convolutional units.
        num_res_units=2,

        # Instance normalization.
        norm="INSTANCE",
    )

    return model


def count_parameters(model: torch.nn.Module):
    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


if __name__ == "__main__":
    model = build_model()

    total, trainable = count_parameters(model)

    print("MediScan AI - 3D U-Net")
    print("-" * 40)
    print("Spatial dimensions: 3D")
    print("Input channels: 1")
    print("Output channels: 2")
    print("Architecture channels: (16, 32, 64, 128)")
    print("Total parameters:", f"{total:,}")
    print("Trainable parameters:", f"{trainable:,}")
    print("\nModel initialized successfully.")
