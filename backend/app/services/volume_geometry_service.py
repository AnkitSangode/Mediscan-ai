
from typing import Any

import nibabel as nib
import numpy as np


def build_dicom_affine(
    image_orientation: list[float],
    first_image_position: list[float],
    pixel_spacing: list[float],
    slice_spacing: float,
) -> np.ndarray:
    """
    Construct a NIfTI-compatible RAS affine for a DICOM volume.

    Input volume axes:
        [slice, row, column]

    DICOM patient coordinates:
        LPS

    Output coordinates:
        RAS
    """

    orientation = np.asarray(
        image_orientation,
        dtype=np.float64,
    )

    position = np.asarray(
        first_image_position,
        dtype=np.float64,
    )

    spacing = np.asarray(
        pixel_spacing,
        dtype=np.float64,
    )

    if orientation.shape != (6,):
        raise ValueError("Image orientation must contain 6 values.")

    if position.shape != (3,):
        raise ValueError("Image position must contain 3 values.")

    if spacing.shape != (2,):
        raise ValueError("Pixel spacing must contain 2 values.")

    if slice_spacing <= 0 or np.any(spacing <= 0):
        raise ValueError("Voxel spacing must be positive.")

    # DICOM direction cosines:
    # First triplet: increasing column index.
    # Second triplet: increasing row index.
    column_direction = orientation[:3]
    row_direction = orientation[3:]

    if not np.isclose(
        np.linalg.norm(column_direction), 1.0, atol=1e-3
    ):
        raise ValueError("Invalid DICOM column direction.")

    if not np.isclose(
        np.linalg.norm(row_direction), 1.0, atol=1e-3
    ):
        raise ValueError("Invalid DICOM row direction.")

    if not np.isclose(
        np.dot(column_direction, row_direction), 0.0, atol=1e-3
    ):
        raise ValueError("DICOM direction vectors are not orthogonal.")

    normal = np.cross(
        column_direction,
        row_direction,
    )

    normal /= np.linalg.norm(normal)

    # Affine columns correspond to:
    # volume axis 0 = slice
    # volume axis 1 = row
    # volume axis 2 = column
    affine_lps = np.eye(4, dtype=np.float64)

    affine_lps[:3, 0] = normal * slice_spacing
    affine_lps[:3, 1] = row_direction * spacing[0]
    affine_lps[:3, 2] = column_direction * spacing[1]
    affine_lps[:3, 3] = position

    # Convert physical coordinates from LPS to RAS.
    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])

    return lps_to_ras @ affine_lps


def convert_volume_to_ras(
    volume: np.ndarray,
    affine_ras: np.ndarray,
) -> dict[str, Any]:
    """
    Reorient a DICOM volume to closest canonical RAS orientation.

    Returns the transformed volume and the orientation transform
    required to restore predictions to the original array ordering.
    """

    if volume.ndim != 3:
        raise ValueError("Expected a 3D CT volume.")

    image = nib.Nifti1Image(
        volume.astype(np.float32),
        affine_ras,
    )

    original_orientation = nib.orientations.io_orientation(
        image.affine
    )

    ras_orientation = nib.orientations.axcodes2ornt(
        ("R", "A", "S")
    )

    forward_transform = nib.orientations.ornt_transform(
        original_orientation,
        ras_orientation,
    )

    canonical_image = nib.as_closest_canonical(image)

    canonical_volume = np.asarray(
        canonical_image.dataobj,
        dtype=np.float32,
    )

    inverse_transform = nib.orientations.ornt_transform(
        ras_orientation,
        original_orientation,
    )

    return {
        "volume": canonical_volume,
        "affine": canonical_image.affine,
        "original_orientation": original_orientation,
        "canonical_orientation": nib.orientations.io_orientation(
            canonical_image.affine
        ),
        "forward_transform": forward_transform,
        "inverse_transform": inverse_transform,
        "original_shape": volume.shape,
    }


def restore_prediction_to_original(
    prediction: np.ndarray,
    inverse_transform: np.ndarray,
) -> np.ndarray:
    """Restore a RAS prediction to the original DICOM array ordering."""

    restored = nib.orientations.apply_orientation(
        prediction,
        inverse_transform,
    )

    return restored.astype(np.uint8)
