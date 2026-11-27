
import numpy as np

from app.services.dicom_volume_service import build_ct_volume


ORTHANC_STUDY_ID = "0c43de50-9f1ad743-82e30319-09fbd0ce-17af3940"


def inspect_intensity():
    result = build_ct_volume(ORTHANC_STUDY_ID)
    volume = result["volume"]

    print("\nCT VOLUME INTENSITY ANALYSIS")
    print("=" * 60)

    for index, slice_data in enumerate(volume):
        total_pixels = slice_data.size
        padding_count = int(np.sum(slice_data == -2048))
        padding_percentage = padding_count / total_pixels * 100

        print(f"\nSlice {index}")
        print("Minimum:", float(slice_data.min()))
        print("Maximum:", float(slice_data.max()))
        print("Mean:", float(slice_data.mean()))
        print("Median:", float(np.median(slice_data)))
        print("-2048 pixel count:", padding_count)
        print("-2048 percentage:", round(padding_percentage, 3), "%")

    print("\nOVERALL VOLUME")
    print("=" * 60)

    print("Shape:", volume.shape)
    print("Percentiles:", np.percentile(
        volume,
        [0, 1, 5, 25, 50, 75, 95, 99, 100]
    ))

    print(
        "Percentage below -1000 HU:",
        round(np.mean(volume < -1000) * 100, 3),
        "%"
    )

    print(
        "Percentage below -1024 HU:",
        round(np.mean(volume < -1024) * 100, 3),
        "%"
    )


if __name__ == "__main__":
    inspect_intensity()
