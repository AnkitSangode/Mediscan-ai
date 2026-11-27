
from app.services.dicom_service import (
    get_first_instance_id,
    retrieve_dicom_dataset,
)

ORTHANC_STUDY_ID = (
    "b26a759f-296c8432-f0f269c8-0871dab1-362130f8"
)


def main():
    instance_id = get_first_instance_id(ORTHANC_STUDY_ID)
    dataset = retrieve_dicom_dataset(instance_id)

    tags = [
        "Modality",
        "SOPClassUID",
        "Rows",
        "Columns",
        "BitsAllocated",
        "BitsStored",
        "HighBit",
        "PixelRepresentation",
        "PhotometricInterpretation",
        "RescaleSlope",
        "RescaleIntercept",
        "RescaleType",
        "WindowCenter",
        "WindowWidth",
        "PixelSpacing",
        "SliceThickness",
        "ImagePositionPatient",
        "ImageOrientationPatient",
        "NumberOfFrames",
        "SamplesPerPixel",
    ]

    print("\nDICOM METADATA INSPECTION")
    print("=" * 55)

    for tag in tags:
        print(f"{tag:30}: {dataset.get(tag, 'Not available')}")

    print("\nPixel array information")
    print("=" * 55)

    pixels = dataset.pixel_array

    print("Shape:", pixels.shape)
    print("Data type:", pixels.dtype)
    print("Minimum:", pixels.min())
    print("Maximum:", pixels.max())


if __name__ == "__main__":
    main()
