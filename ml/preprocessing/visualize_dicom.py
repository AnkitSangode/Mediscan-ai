
import matplotlib.pyplot as plt

from app.services.dicom_service import (
    extract_first_image_from_orthanc,
)

ORTHANC_STUDY_ID = (
    "b26a759f-296c8432-f0f269c8-0871dab1-362130f8"
)


def main():
    result = extract_first_image_from_orthanc(
        ORTHANC_STUDY_ID
    )

    image = result["image"]

    print("Modality:", result["modality"])
    print("Image shape:", image.shape)
    print("Data type:", image.dtype)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Processed CT Image")
    axes[0].axis("off")

    axes[1].hist(image.flatten(), bins=50)
    axes[1].set_title("Normalized Pixel Distribution")
    axes[1].set_xlabel("Pixel intensity")
    axes[1].set_ylabel("Frequency")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
