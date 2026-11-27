
from pathlib import Path

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError


DATA_DIR = Path("data/raw/dicom-samples/multislice-ct")


def inspect_dicom_file(file_path: Path):
    """Read and inspect one DICOM file."""

    try:
        # force=True allows reading files without the standard
        # DICOM preamble and DICM prefix.
        ds = pydicom.dcmread(file_path, force=True)

        print(f"\nFile: {file_path.name}")
        print("-" * 75)

        # Basic DICOM metadata
        tags = [
            "Modality",
            "SOPClassUID",
            "StudyInstanceUID",
            "SeriesInstanceUID",
            "SOPInstanceUID",
            "Rows",
            "Columns",
            "BitsAllocated",
            "BitsStored",
            "HighBit",
            "PixelRepresentation",
            "PhotometricInterpretation",
            "PixelSpacing",
            "SliceThickness",
            "ImagePositionPatient",
            "ImageOrientationPatient",
            "RescaleSlope",
            "RescaleIntercept",
            "RescaleType",
            "WindowCenter",
            "WindowWidth",
            "NumberOfFrames",
        ]

        for tag in tags:
            print(f"{tag:30}: {ds.get(tag, 'Not available')}")

        # Transfer syntax information
        file_meta = getattr(ds, "file_meta", None)

        if file_meta:
            transfer_syntax = file_meta.get(
                "TransferSyntaxUID",
                "Not available",
            )
        else:
            transfer_syntax = "Not available"

        print(f"{'TransferSyntaxUID':30}: {transfer_syntax}")

        # Decode pixel data
        try:
            pixels = ds.pixel_array

            print("\nPixel information")
            print("Shape:", pixels.shape)
            print("Data type:", pixels.dtype)
            print("Minimum:", pixels.min())
            print("Maximum:", pixels.max())

        except Exception as exc:
            print("\nPixel decoding failed:", repr(exc))

        return ds

    except (InvalidDicomError, OSError, ValueError) as exc:
        print(f"\nUnable to read {file_path.name}: {exc}")
        return None

    except Exception as exc:
        print(f"\nUnexpected error in {file_path.name}: {exc}")
        return None


def inspect_series(datasets):
    """Check whether the files belong to one consistent DICOM series."""

    if not datasets:
        print("\nNo readable DICOM datasets found.")
        return

    print("\n" + "=" * 75)
    print("SERIES CONSISTENCY REPORT")
    print("=" * 75)

    study_uids = {
        ds.get("StudyInstanceUID")
        for ds in datasets
        if ds.get("StudyInstanceUID") is not None
    }

    series_uids = {
        ds.get("SeriesInstanceUID")
        for ds in datasets
        if ds.get("SeriesInstanceUID") is not None
    }

    sop_uids = [
        ds.get("SOPInstanceUID")
        for ds in datasets
        if ds.get("SOPInstanceUID") is not None
    ]

    modalities = {
        ds.get("Modality")
        for ds in datasets
        if ds.get("Modality") is not None
    }

    print("Readable files:", len(datasets))
    print("Unique Study UIDs:", len(study_uids))
    print("Unique Series UIDs:", len(series_uids))
    print("Unique SOP Instance UIDs:", len(set(sop_uids)))
    print("Modalities:", modalities)

    # Check image dimensions
    dimensions = {
        (ds.get("Rows"), ds.get("Columns"))
        for ds in datasets
        if ds.get("Rows") is not None
        and ds.get("Columns") is not None
    }

    print("Unique image dimensions:", dimensions)

    # Check spatial metadata
    positions = []
    orientations = []
    pixel_spacings = []

    for ds in datasets:

        position = ds.get("ImagePositionPatient")
        orientation = ds.get("ImageOrientationPatient")
        spacing = ds.get("PixelSpacing")

        if position is not None:
            positions.append(
                np.asarray(position, dtype=float)
            )

        if orientation is not None:
            orientations.append(
                np.asarray(orientation, dtype=float)
            )

        if spacing is not None:
            pixel_spacings.append(
                np.asarray(spacing, dtype=float)
            )

    print("\nSpatial metadata")
    print("-" * 75)

    print("Slices with positions:", len(positions))
    print("Slices with orientations:", len(orientations))
    print("Slices with pixel spacing:", len(pixel_spacings))

    if positions:
        print("\nSlice positions:")

        for index, position in enumerate(positions):
            print(f"Slice {index + 1}: {position.tolist()}")

    # Check whether orientation is consistent
    if orientations:
        orientation_consistent = all(
            np.allclose(orientations[0], item)
            for item in orientations[1:]
        )

        print(
            "\nConsistent orientations:",
            orientation_consistent,
        )

    # Check whether pixel spacing is consistent
    if pixel_spacings:
        spacing_consistent = all(
            np.allclose(pixel_spacings[0], item)
            for item in pixel_spacings[1:]
        )

        print(
            "Consistent pixel spacing:",
            spacing_consistent,
        )

    # Final warnings
    print("\nValidation results")
    print("-" * 75)

    if len(study_uids) == 1:
        print("PASS: All readable files share one Study UID.")
    else:
        print("WARNING: Missing or multiple Study UIDs.")

    if len(series_uids) == 1:
        print("PASS: All readable files share one Series UID.")
    else:
        print("WARNING: Missing or multiple Series UIDs.")

    if len(sop_uids) == len(datasets) and len(set(sop_uids)) == len(sop_uids):
        print("PASS: Every file has a unique SOP Instance UID.")
    else:
        print("WARNING: Missing or duplicate SOP Instance UIDs.")

    if len(positions) == len(datasets):
        print("PASS: Spatial position is available for every slice.")
    else:
        print("WARNING: Spatial position is incomplete.")

    if len(orientations) == len(datasets):
        print("PASS: Orientation is available for every slice.")
    else:
        print("WARNING: Orientation is incomplete.")

    print("\n3D reconstruction readiness:")
    if (
        len(study_uids) == 1
        and len(series_uids) == 1
        and len(sop_uids) == len(datasets)
        and len(positions) == len(datasets)
        and len(orientations) == len(datasets)
        and len(dimensions) == 1
    ):
        print("Spatial metadata checks passed.")
        print("Further geometry and pixel validation is still required.")
    else:
        print("Not ready. Resolve metadata issues first.")


def main():
    print("DICOM MULTI-SLICE SERIES INSPECTION")
    print("=" * 75)

    if not DATA_DIR.exists():
        print(f"Directory not found: {DATA_DIR}")
        return

    files = sorted(DATA_DIR.glob("*.dcm"))

    if not files:
        print("No DICOM files found.")
        return

    print("Found DICOM files:", len(files))

    datasets = []

    for file_path in files:
        ds = inspect_dicom_file(file_path)

        if ds is not None:
            datasets.append(ds)

    inspect_series(datasets)

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
