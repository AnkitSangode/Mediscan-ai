
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from app.services.dicom_volume_service import build_ct_volume


def create_ct_slice_png(
    orthanc_study_id: str,
    segmentation_path: str,
    slice_index: int,
    show_overlay: bool = True,
    window_center: float = 90.0,
    window_width: float = 400.0,
) -> BytesIO:
    """
    Reconstruct the CT volume, select one axial slice,
    and optionally overlay the predicted segmentation mask.

    Returns a PNG image in memory.
    """

    if window_width <= 0:
        raise ValueError("Window width must be greater than zero.")

    # Retrieve the 3D CT volume.
    volume_data = build_ct_volume(orthanc_study_id)
    volume = volume_data["volume"]

    if slice_index < 0 or slice_index >= volume.shape[0]:
        raise IndexError(
            f"Slice index must be between 0 and {volume.shape[0] - 1}."
        )

    # Load the mask belonging to this specific prediction.
    mask_file = Path(segmentation_path)

    if not mask_file.is_file():
        raise FileNotFoundError(
            f"Segmentation mask not found: {mask_file}"
        )

    mask = np.load(mask_file, allow_pickle=False)

    if mask.shape != volume.shape:
        raise ValueError(
            f"CT volume shape {volume.shape} does not match "
            f"segmentation mask shape {mask.shape}."
        )

    # Extract the same axial slice from both arrays.
    ct_slice = volume[slice_index]
    mask_slice = mask[slice_index] == 1

    # Apply a CT window and convert to 8-bit grayscale.
    lower = window_center - window_width / 2
    upper = window_center + window_width / 2

    normalized = np.clip(
        (ct_slice - lower) / window_width,
        0.0,
        1.0,
    )

    grayscale = (normalized * 255).astype(np.uint8)

    # Convert grayscale into RGB.
    rgb = np.stack(
        [grayscale, grayscale, grayscale],
        axis=-1,
    )

    if show_overlay:
        # Blend predicted class-1 pixels with red.
        alpha = 0.45

        rgb[mask_slice] = (
            (1 - alpha) * rgb[mask_slice]
            + alpha * np.array([255, 0, 0])
        ).astype(np.uint8)

    image = Image.fromarray(rgb, mode="RGB")

    output = BytesIO()
    image.save(output, format="PNG")
    output.seek(0)

    return output
