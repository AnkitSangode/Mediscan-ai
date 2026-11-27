
from app.services.dicom_volume_service import (
    get_ct_series_instances,
)
from app.services.dicom_service import retrieve_dicom_dataset


ORTHANC_STUDY_ID = "0c43de50-9f1ad743-82e30319-09fbd0ce-17af3940"


def inspect_dicom_tags():
    _, instance_ids = get_ct_series_instances(
        ORTHANC_STUDY_ID
    )

    print(f"Number of instances: {len(instance_ids)}")

    for index, instance_id in enumerate(instance_ids[:3]):
        dataset = retrieve_dicom_dataset(instance_id)

        print("\n" + "=" * 55)
        print(f"INSTANCE {index + 1}")
        print("=" * 55)

        tags = [
            "Modality",
            "SOPClassUID",
            "TransferSyntaxUID",
            "Rows",
            "Columns",
            "PixelSpacing",
            "SliceThickness",
            "SpacingBetweenSlices",
            "ImagePositionPatient",
            "ImageOrientationPatient",
            "RescaleSlope",
            "RescaleIntercept",
            "RescaleType",
            "PixelPaddingValue",
            "PixelPaddingRangeLimit",
            "BitsAllocated",
            "BitsStored",
            "PixelRepresentation",
            "PhotometricInterpretation",
            "WindowCenter",
            "WindowWidth",
        ]

        for tag in tags:
            value = getattr(dataset, tag, "NOT PRESENT")
            print(f"{tag}: {value}")

        pixels = dataset.pixel_array

        print("\nDecoded pixel statistics:")
        print("Shape:", pixels.shape)
        print("Dtype:", pixels.dtype)
        print("Minimum:", int(pixels.min()))
        print("Maximum:", int(pixels.max()))


if __name__ == "__main__":
    inspect_dicom_tags()
