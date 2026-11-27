
import numpy as np

from app.services.dicom_volume_service import build_ct_volume
from app.services.volume_geometry_service import (
    build_dicom_affine,
    convert_volume_to_ras,
    restore_prediction_to_original,
)


ORTHANC_STUDY_ID = (
    "0c43de50-9f1ad743-82e30319-09fbd0ce-17af3940"
)


def inspect_original_volume(volume, metadata):
    print("\n" + "=" * 60)
    print("TEST 1: ORIGINAL DICOM VOLUME")
    print("=" * 60)

    print("Shape:", volume.shape)
    print("Data type:", volume.dtype)
    print("Voxel spacing:", metadata["pixel_spacing"])
    print("Slice spacing:", metadata["slice_spacing"])
    print("Intensity minimum:", float(volume.min()))
    print("Intensity maximum:", float(volume.max()))

    assert volume.ndim == 3
    assert volume.shape == (10, 512, 512)
    assert np.isfinite(volume).all()

    print("PASS: Original DICOM volume is valid.")


def test_affine_construction(metadata):
    print("\n" + "=" * 60)
    print("TEST 2: DICOM AFFINE CONSTRUCTION")
    print("=" * 60)

    affine = build_dicom_affine(
        image_orientation=metadata["image_orientation"],
        first_image_position=metadata["first_image_position"],
        pixel_spacing=metadata["pixel_spacing"],
        slice_spacing=metadata["slice_spacing"],
    )

    print("RAS affine:")
    print(affine)

    assert affine.shape == (4, 4)
    assert np.isfinite(affine).all()
    assert np.isclose(affine[3, 3], 1.0)

    print("PASS: Affine construction successful.")

    return affine


def test_ras_conversion(volume, affine):
    print("\n" + "=" * 60)
    print("TEST 3: RAS ORIENTATION CONVERSION")
    print("=" * 60)

    converted = convert_volume_to_ras(
        volume,
        affine,
    )

    ras_volume = converted["volume"]

    orientation = converted["canonical_orientation"]

    axis_codes = tuple(
        __import__("nibabel").orientations.ornt2axcodes(
            orientation
        )
    )

    print("Original shape:", volume.shape)
    print("RAS shape:", ras_volume.shape)
    print("RAS axis codes:", axis_codes)

    print("RAS affine:")
    print(converted["affine"])

    assert ras_volume.ndim == 3
    assert axis_codes == ("R", "A", "S")
    assert ras_volume.size == volume.size
    assert np.isfinite(ras_volume).all()

    print("PASS: RAS orientation conversion successful.")

    return converted


def test_intensity_preservation(volume, converted):
    print("\n" + "=" * 60)
    print("TEST 4: INTENSITY PRESERVATION")
    print("=" * 60)

    ras_volume = converted["volume"]

    print("Original minimum:", float(volume.min()))
    print("RAS minimum:", float(ras_volume.min()))

    print("Original maximum:", float(volume.max()))
    print("RAS maximum:", float(ras_volume.max()))

    assert np.isclose(
        volume.min(),
        ras_volume.min(),
    )

    assert np.isclose(
        volume.max(),
        ras_volume.max(),
    )

    print("PASS: Orientation conversion preserved intensity values.")



def test_voxel_round_trip(volume, affine, converted):
    print("\n" + "=" * 60)
    print("TEST 5: EXACT VOXEL ROUND-TRIP")
    print("=" * 60)

    # Generate a deterministic binary mask in original DICOM ordering.
    original_mask = (
        np.arange(volume.size, dtype=np.int64)
        .reshape(volume.shape) % 2
    ).astype(np.uint8)

    # Convert using the ORIGINAL DICOM affine.
    converted_mask = convert_volume_to_ras(
        original_mask,
        affine,
    )

    ras_mask = converted_mask["volume"].astype(np.uint8)

    print("Original mask shape:", original_mask.shape)
    print("RAS mask shape:", ras_mask.shape)

    # Restore using the inverse transform from the same conversion.
    restored_mask = restore_prediction_to_original(
        ras_mask,
        converted_mask["inverse_transform"],
    )

    print("Restored mask shape:", restored_mask.shape)

    exact_match = np.array_equal(
        original_mask,
        restored_mask,
    )

    print("Exact voxel match:", exact_match)

    assert ras_mask.shape == converted["volume"].shape
    assert restored_mask.shape == original_mask.shape
    assert exact_match

    print("PASS: Every voxel was restored to its original position.")



def test_prediction_shape(volume, converted):
    print("\n" + "=" * 60)
    print("TEST 6: PREDICTION OUTPUT GEOMETRY")
    print("=" * 60)

    # Simulate a binary prediction in RAS orientation.
    ras_shape = converted["volume"].shape

    simulated_prediction = np.zeros(
        ras_shape,
        dtype=np.uint8,
    )

    simulated_prediction[
        ras_shape[0] // 2,
        ras_shape[1] // 2,
        ras_shape[2] // 2,
    ] = 1

    restored_prediction = restore_prediction_to_original(
        simulated_prediction,
        converted["inverse_transform"],
    )

    print("Expected shape:", volume.shape)
    print("Restored prediction shape:", restored_prediction.shape)
    print("Predicted foreground voxels:", int(restored_prediction.sum()))

    assert restored_prediction.shape == volume.shape
    assert restored_prediction.dtype == np.uint8
    assert set(np.unique(restored_prediction)).issubset({0, 1})

    print("PASS: Prediction geometry is compatible with DICOM viewer.")


def main():
    print("\nMEDISCAN AI - VOLUME GEOMETRY TESTS")

    # Retrieve actual CT data and metadata from Orthanc.
    volume_result = build_ct_volume(
        ORTHANC_STUDY_ID
    )

    volume = volume_result["volume"]

    # Test 1
    inspect_original_volume(
        volume,
        volume_result,
    )

    # Test 2
    affine = test_affine_construction(
        volume_result,
    )

    # Test 3
    converted = test_ras_conversion(
        volume,
        affine,
    )

    # Test 4
    test_intensity_preservation(
        volume,
        converted,
    )

    # Test 5
    test_voxel_round_trip(
        volume,
        affine,
        converted,
    )

    # Test 6
    test_prediction_shape(
        volume,
        converted,
    )

    print("\n" + "=" * 60)
    print("ALL GEOMETRY TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
