
from pathlib import Path

import numpy as np
import torch

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    ScaleIntensityRanged,
)

INPUT_FILE = Path("data/processed/ct_volume.nii.gz")


def build_preprocessing_pipeline():
    """Build the initial MONAI CT preprocessing pipeline."""

    transforms = Compose([
        LoadImaged(
            keys=["image"],
            image_only=True,
        ),

        EnsureChannelFirstd(
            keys=["image"],
            channel_dim="no_channel",
        ),

        Orientationd(
            keys=["image"],
            axcodes="RAS",
            labels=None,
        ),

        ScaleIntensityRanged(
            keys=["image"],
            a_min=-1000.0,
            a_max=1000.0,
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
    ])

    return transforms


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    print("Building MONAI preprocessing pipeline...")

    pipeline = build_preprocessing_pipeline()

    sample = {
        "image": str(INPUT_FILE),
    }

    print("\nApplying transforms...")
    result = pipeline(sample)

    image = result["image"]

    print("\nPreprocessing results:")
    print("Shape:", tuple(image.shape))
    print("Data type:", image.dtype)
    print("Device:", image.device)
    print("Affine:")
    print(image.affine)

    print("\nIntensity statistics:")
    print("Minimum:", float(image.min()))
    print("Maximum:", float(image.max()))
    print("Mean:", float(image.mean()))

    assert image.ndim == 4
    assert image.shape[0] == 1
    assert torch.isfinite(image).all()

    assert float(image.min()) >= 0.0
    assert float(image.max()) <= 1.0

    print("\nMONAI PREPROCESSING VALIDATION PASSED")

    # Save a lightweight NumPy copy for inspection.
    output_file = Path("data/processed/ct_volume_preprocessed.npy")

    np.save(
        output_file,
        image.cpu().numpy(),
    )

    print("Saved preprocessed volume:", output_file)


if __name__ == "__main__":
    main()
