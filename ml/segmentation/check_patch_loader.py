
import torch

from ml.segmentation.dataset import (
    create_patch_train_loader,
    PATCH_SIZE,
)


def main():
    print("Testing segmentation patch loader")
    print("=" * 50)

    dataset, loader = create_patch_train_loader()

    print("Patch dataset size:", len(dataset))
    print("Expected patch size:", PATCH_SIZE)

    foreground_patches = 0
    background_patches = 0
    total_cancer_voxels = 0

    number_of_patches = 10

    print(f"\nInspecting {number_of_patches} patches...\n")

    for index, batch in enumerate(loader):

        if index >= number_of_patches:
            break

        image = batch["image"]
        label = batch["label"]

        cancer_voxels = torch.count_nonzero(label > 0).item()

        if cancer_voxels > 0:
            foreground_patches += 1
        else:
            background_patches += 1

        total_cancer_voxels += cancer_voxels

        print(
            f"Patch {index + 1}: "
            f"image={tuple(image.shape)}, "
            f"mask={tuple(label.shape)}, "
            f"cancer_voxels={cancer_voxels}"
        )

        assert image.shape == label.shape
        assert image.shape[2:] == PATCH_SIZE

        assert torch.isfinite(image).all()
        assert torch.isfinite(label).all()

        unique_labels = set(torch.unique(label).tolist())

        assert unique_labels.issubset({0.0, 1.0})

    inspected_patches = foreground_patches + background_patches

    assert inspected_patches > 0, "No patches were inspected."

    print("\nSampling summary")
    print("-" * 40)
    print("Patches inspected:", inspected_patches)
    print("Foreground patches:", foreground_patches)
    print("Background patches:", background_patches)
    print("Total cancer voxels:", total_cancer_voxels)

    print("\nPATCH SAMPLING INSPECTION COMPLETED")


if __name__ == "__main__":
    main()
