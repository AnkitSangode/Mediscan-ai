from backend.app.services.dicom_volume_service import build_ct_volume


ORTHANC_STUDY_ID = (
    "0c43de50-9f1ad743-82e30319-09fbd0ce-17af3940"
)


def main():
    print("Testing backend 3D CT retrieval...")

    result = build_ct_volume(ORTHANC_STUDY_ID)

    print("Series ID:", result["orthanc_series_id"])
    print("Volume shape:", result["shape"])
    print("Number of slices:", result["num_slices"])
    print("Slice spacing:", result["slice_spacing"])
    print("Pixel spacing:", result["pixel_spacing"])
    print("Intensity range:", (
        result["intensity_min"],
        result["intensity_max"],
    ))

    assert result["volume"].ndim == 3
    assert result["num_slices"] >= 2

    print("\nBACKEND 3D CT RETRIEVAL PASSED")


if __name__ == "__main__":
    main()