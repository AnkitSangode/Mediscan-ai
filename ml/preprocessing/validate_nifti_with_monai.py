
from pathlib import Path

import nibabel as nib
import numpy as np
from monai.transforms import LoadImage

NIFTI_FILE = Path("data/processed/ct_volume.nii.gz")


def main():
    if not NIFTI_FILE.exists():
        raise FileNotFoundError(NIFTI_FILE)

    print("Loading NIfTI through MONAI...")

    loader = LoadImage(
        image_only=True,
        ensure_channel_first=True,
    )

    image = loader(str(NIFTI_FILE))

    # MONAI returns a channel-first MetaTensor.
    print("\nMONAI image information:")
    print("Shape:", tuple(image.shape))
    print("Data type:", image.dtype)

    print("\nSpatial metadata:")
    print("Affine:")
    print(image.affine)

    print("Spacing:", image.pixdim[:3])

    print("\nPixel statistics:")
    print("Minimum:", float(image.min()))
    print("Maximum:", float(image.max()))
    print("Mean:", float(image.mean()))

    # Independently inspect the saved NIfTI with nibabel.
    nifti = nib.load(str(NIFTI_FILE))

    expected_shape = (1, 512, 512, 10)

    assert tuple(image.shape) == expected_shape, (
        f"Unexpected MONAI shape: {tuple(image.shape)}"
    )

    assert np.allclose(
        image.affine.cpu().numpy(),
        nifti.affine,
        atol=1e-5,
    ), "MONAI affine differs from NIfTI affine."

    assert np.isfinite(image.cpu().numpy()).all()

    assert np.isclose(
        float(image.min()),
        -2048.0,
        atol=1e-3,
    )

    assert np.isclose(
        float(image.max()),
        1373.0,
        atol=1e-3,
    )

    print("\nMONAI VALIDATION PASSED")


if __name__ == "__main__":
    main()
