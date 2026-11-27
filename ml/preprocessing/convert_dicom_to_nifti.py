
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian


DICOM_DIR = Path("data/raw/dicom-samples/multislice-ct")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "ct_volume.nii.gz"

TRANSFER_SYNTAX = ExplicitVRLittleEndian


def load_dicom_slices():
    """Load, decode, and spatially sort a DICOM series."""

    files = list(DICOM_DIR.glob("*.dcm"))

    if not files:
        raise FileNotFoundError(f"No DICOM files found in {DICOM_DIR}")

    slices = []

    for file_path in files:
        print(f"Reading: {file_path.name}")

        ds = pydicom.dcmread(file_path, force=True)

        # These files were inspected and confirmed as Explicit VR Little Endian.
        # Restore the missing metadata in memory only.
        ds.file_meta.TransferSyntaxUID = TRANSFER_SYNTAX

        if ds.Modality != "CT":
            raise ValueError(f"Non-CT file found: {file_path.name}")

        if not hasattr(ds, "ImagePositionPatient"):
            raise ValueError(f"Missing image position: {file_path.name}")

        if not hasattr(ds, "ImageOrientationPatient"):
            raise ValueError(f"Missing image orientation: {file_path.name}")

        pixels = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1))
        intercept = float(getattr(ds, "RescaleIntercept", 0))

        pixels = pixels * slope + intercept

        orientation = np.asarray(
            ds.ImageOrientationPatient,
            dtype=np.float64,
        )

        position = np.asarray(
            ds.ImagePositionPatient,
            dtype=np.float64,
        )

        normal = np.cross(orientation[:3], orientation[3:])

        sort_position = float(np.dot(position, normal))

        slices.append({
            "dataset": ds,
            "pixels": pixels,
            "position": position,
            "orientation": orientation,
            "sort_position": sort_position,
            "filename": file_path.name,
        })

    # Sort slices by physical position, not filename.
    slices.sort(key=lambda item: item["sort_position"])

    return slices


def validate_series(slices):
    """Validate geometry and consistency before reconstruction."""

    reference = slices[0]["dataset"]

    study_uids = {
        item["dataset"].StudyInstanceUID for item in slices
    }

    series_uids = {
        item["dataset"].SeriesInstanceUID for item in slices
    }

    if len(study_uids) != 1 or len(series_uids) != 1:
        raise ValueError("Multiple studies or series detected.")

    reference_orientation = slices[0]["orientation"]
    reference_spacing = np.asarray(
        reference.PixelSpacing,
        dtype=np.float64,
    )

    for item in slices:
        ds = item["dataset"]

        if item["pixels"].shape != (
            reference.Rows,
            reference.Columns,
        ):
            raise ValueError("Inconsistent image dimensions.")

        if not np.allclose(
            item["orientation"],
            reference_orientation,
            atol=1e-5,
        ):
            raise ValueError("Inconsistent image orientation.")

        if not np.allclose(
            np.asarray(ds.PixelSpacing, dtype=np.float64),
            reference_spacing,
            atol=1e-5,
        ):
            raise ValueError("Inconsistent pixel spacing.")

        if not np.isfinite(item["pixels"]).all():
            raise ValueError("Invalid pixel values detected.")

    positions = np.array([
        item["sort_position"] for item in slices
    ])

    gaps = np.diff(positions)

    if len(slices) < 2:
        raise ValueError("At least two slices are required.")

    if np.any(gaps <= 0):
        raise ValueError("Duplicate or incorrectly ordered slices.")

    if not np.allclose(gaps, gaps[0], atol=1e-3):
        raise ValueError("Irregular slice spacing detected.")

    return float(np.mean(gaps))


def build_nifti_affine(reference_ds, slice_spacing):
    """
    Build an affine mapping voxel indices [row, column, slice]
    to NIfTI RAS patient coordinates.
    """

    orientation = np.asarray(
        reference_ds.ImageOrientationPatient,
        dtype=np.float64,
    )

    position = np.asarray(
        reference_ds.ImagePositionPatient,
        dtype=np.float64,
    )

    pixel_spacing = np.asarray(
        reference_ds.PixelSpacing,
        dtype=np.float64,
    )

    row_direction = orientation[:3]
    column_direction = orientation[3:]

    slice_direction = np.cross(
        row_direction,
        column_direction,
    )

    # DICOM uses LPS coordinates.
    affine_lps = np.eye(4, dtype=np.float64)

    # NumPy axis 0 = image rows.
    affine_lps[:3, 0] = column_direction * pixel_spacing[0]

    # NumPy axis 1 = image columns.
    affine_lps[:3, 1] = row_direction * pixel_spacing[1]

    # NumPy axis 2 = ordered slices.
    affine_lps[:3, 2] = slice_direction * slice_spacing

    # Physical position of the first voxel.
    affine_lps[:3, 3] = position

    # Convert DICOM LPS coordinates to NIfTI RAS coordinates.
    lps_to_ras = np.diag([-1, -1, 1, 1])

    affine_ras = lps_to_ras @ affine_lps

    return affine_ras


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading DICOM series...")
    slices = load_dicom_slices()

    print("\nValidating series...")
    slice_spacing = validate_series(slices)

    reference_ds = slices[0]["dataset"]

    # Construct volume: (rows, columns, slices).
    volume = np.stack(
        [item["pixels"] for item in slices],
        axis=-1,
    ).astype(np.float32)

    affine = build_nifti_affine(
        reference_ds,
        slice_spacing,
    )

    print("\nCreating NIfTI image...")
    nifti_image = nib.Nifti1Image(volume, affine)

    nifti_image.set_qform(affine, code=1)
    nifti_image.set_sform(affine, code=1)

    nifti_image.header.set_xyzt_units(
        xyz="mm",
        t="unknown",
    )

    nib.save(nifti_image, OUTPUT_FILE)

    print("\nNIfTI saved:", OUTPUT_FILE)

    # Reload the saved file to verify the actual output.
    print("\nReloading NIfTI for validation...")

    loaded = nib.load(OUTPUT_FILE)
    loaded_volume = loaded.get_fdata(dtype=np.float32)

    assert loaded_volume.shape == volume.shape
    assert np.allclose(loaded.affine, affine)
    assert np.allclose(loaded_volume, volume)

    print("\n" + "=" * 60)
    print("NIFTI CONVERSION SUCCESSFUL")
    print("=" * 60)

    print("Volume shape:", loaded_volume.shape)
    print("Voxel spacing:", loaded.header.get_zooms()[:3])
    print("Coordinate system: RAS")
    print("Data type:", loaded.get_data_dtype())
    print("Minimum:", float(loaded_volume.min()))
    print("Maximum:", float(loaded_volume.max()))
    print("Mean:", float(loaded_volume.mean()))
    print("Output size:", OUTPUT_FILE.stat().st_size, "bytes")

    print("\nAffine matrix:")
    print(loaded.affine)

    print("\nAll NIfTI validation checks passed.")


if __name__ == "__main__":
    main()
