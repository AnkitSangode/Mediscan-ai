
import numpy as np
import matplotlib.pyplot as plt

from app.services.dicom_volume_service import build_ct_volume

ORTHANC_STUDY_ID = "0c43de50-9f1ad743-82e30319-09fbd0ce-17af3940"


def main():
    result = build_ct_volume(ORTHANC_STUDY_ID)
    volume = result["volume"]

    # Identify pixels containing the unusual minimum value.
    background_mask = volume == -2048

    print("Background mask shape:", background_mask.shape)

    # Compare the spatial distribution across slices.
    reference_mask = background_mask[0]

    for index in range(1, volume.shape[0]):
        same = np.array_equal(
            reference_mask,
            background_mask[index],
        )

        print(
            f"Slice 0 vs Slice {index}: "
            f"identical mask = {same}"
        )

    # Find the bounding box of the unusual-value region.
    rows, columns = np.where(reference_mask)

    if len(rows):
        print("\n-2048 region bounding box:")
        print("Row range:", int(rows.min()), int(rows.max()))
        print("Column range:", int(columns.min()), int(columns.max()))

    # Plot the first slice and its -2048 mask.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(volume[0], cmap="gray", vmin=-1000, vmax=1000)
    axes[0].set_title("Original CT slice")

    axes[1].imshow(reference_mask, cmap="gray")
    axes[1].set_title("-2048 pixel distribution")

    for axis in axes:
        axis.axis("off")

    plt.tight_layout()

    output_path = "data/processed/ct_background_inspection.png"
    plt.savefig(output_path, dpi=150)
    plt.close()

    print("\nSaved visualization:", output_path)

    from scipy import ndimage

    labeled_mask, component_count = ndimage.label(
        reference_mask
    )

    component_sizes = np.bincount(
        labeled_mask.ravel()
    )[1:]

    print("\nConnected components:", component_count)

    if len(component_sizes):
        print(
            "Largest component sizes:",
            sorted(component_sizes, reverse=True)[:10]
        )


if __name__ == "__main__":
    main()
