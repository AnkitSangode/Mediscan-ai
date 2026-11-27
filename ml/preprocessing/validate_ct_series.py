
from pathlib import Path

import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian

DICOM_DIR = Path("data/raw/dicom-samples/multislice-ct")
EXPECTED_SLICES = 10
TRANSFER_SYNTAX = ExplicitVRLittleEndian


def load_slice(file_path: Path):
    """Read one DICOM slice and restore its missing transfer syntax metadata."""
    ds = pydicom.dcmread(file_path, force=True)

    # The header inspection confirmed Explicit VR Little Endian.
    ds.file_meta.TransferSyntaxUID = TRANSFER_SYNTAX

    pixels = ds.pixel_array

    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))

    modality_pixels = pixels.astype(np.float32) * slope + intercept

    return ds, modality_pixels


def main():
    files = sorted(DICOM_DIR.glob("*.dcm"))

    if len(files) != EXPECTED_SLICES:
        raise ValueError(
            f"Expected {EXPECTED_SLICES} slices, found {len(files)}"
        )

    slices = []

    for file_path in files:
        print(f"Reading: {file_path.name}")

        ds, pixels = load_slice(file_path)

        if ds.Modality != "CT":
            raise ValueError(f"Unexpected modality: {ds.Modality}")

        if pixels.shape != (512, 512):
            raise ValueError(
                f"Unexpected dimensions in {file_path.name}: {pixels.shape}"
            )

        if not np.isfinite(pixels).all():
            raise ValueError(f"Invalid pixel values in {file_path.name}")

        if not hasattr(ds, "ImagePositionPatient"):
            raise ValueError(
                f"Missing ImagePositionPatient: {file_path.name}"
            )

        if not hasattr(ds, "ImageOrientationPatient"):
            raise ValueError(
                f"Missing ImageOrientationPatient: {file_path.name}"
            )

        slices.append({
            "file": file_path.name,
            "dataset": ds,
            "pixels": pixels,
        })

    # Verify common study and series identifiers.
    study_uids = {
        item["dataset"].StudyInstanceUID for item in slices
    }
    series_uids = {
        item["dataset"].SeriesInstanceUID for item in slices
    }

    assert len(study_uids) == 1, "Multiple Study UIDs detected"
    assert len(series_uids) == 1, "Multiple Series UIDs detected"

    # All slices must have consistent image geometry.
    first = slices[0]["dataset"]

    for item in slices[1:]:
        ds = item["dataset"]

        assert ds.Rows == first.Rows
        assert ds.Columns == first.Columns

        assert np.allclose(
            ds.PixelSpacing,
            first.PixelSpacing,
            atol=1e-5,
        ), "Inconsistent pixel spacing"

        assert np.allclose(
            ds.ImageOrientationPatient,
            first.ImageOrientationPatient,
            atol=1e-5,
        ), "Inconsistent image orientation"

    # Calculate the slice normal from the image orientation.
    orientation = np.asarray(
        first.ImageOrientationPatient,
        dtype=np.float64,
    )

    row_direction = orientation[:3]
    column_direction = orientation[3:]

    slice_normal = np.cross(row_direction, column_direction)

    # Sort using the projection of each physical position onto
    # the slice normal. This handles oblique image orientations too.
    for item in slices:
        position = np.asarray(
            item["dataset"].ImagePositionPatient,
            dtype=np.float64,
        )
        item["sort_position"] = float(
            np.dot(position, slice_normal)
        )

    slices.sort(key=lambda item: item["sort_position"])

    positions = np.array([
        item["sort_position"] for item in slices
    ])

    slice_gaps = np.diff(positions)

    print("\n" + "=" * 65)
    print("CT SERIES VALIDATION REPORT")
    print("=" * 65)

    print("Number of slices:", len(slices))
    print("Study UID:", next(iter(study_uids)))
    print("Series UID:", next(iter(series_uids)))
    print("Dimensions:", first.Rows, "x", first.Columns)
    print("Pixel spacing:", first.PixelSpacing)
    print("Slice thickness:", getattr(first, "SliceThickness", "Missing"))
    print("Orientation:", first.ImageOrientationPatient)

    print("\nOrdered slice positions:")
    for index, item in enumerate(slices):
        print(
            f"{index + 1:02d}. "
            f"{item['file']} | "
            f"position={item['sort_position']:.4f}"
        )

    print("\nSlice spacing:")
    print("Gaps:", np.round(slice_gaps, 4))
    print("Minimum gap:", float(slice_gaps.min()))
    print("Maximum gap:", float(slice_gaps.max()))

    # Validate that slices are regularly spaced.
    assert len(slice_gaps) == EXPECTED_SLICES - 1
    assert np.all(slice_gaps > 0), "Unexpected slice ordering"
    assert np.allclose(
        slice_gaps,
        slice_gaps[0],
        atol=1e-3,
    ), "Irregular slice spacing detected"

    # Construct a candidate volume in memory.
    volume = np.stack(
        [item["pixels"] for item in slices],
        axis=0,
    )

    print("\n3D volume:")
    print("Shape:", volume.shape)
    print("Data type:", volume.dtype)
    print("Minimum:", float(volume.min()))
    print("Maximum:", float(volume.max()))
    print("Mean:", float(volume.mean()))

    print("\n" + "=" * 65)
    print("ALL VALIDATION CHECKS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
