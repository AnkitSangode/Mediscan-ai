from collections import Counter

import torch
from monai.data import Dataset
from monai.transforms import (
    Compose,
    RandCropByPosNegLabeld,
)

from ml.segmentation.dataset import (
    split_dataset,
    get_common_preprocessing,
    PATCH_SIZE,
)

# If your dataset module is located elsewhere,
# adjust the import above to its actual Python path.


def main():
    training_data, _ = split_dataset()

    preprocessing = Compose(get_common_preprocessing())

    sampler = RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=PATCH_SIZE,
        pos=3,
        neg=1,
        num_samples=4,
        allow_smaller=False,
    )

    sampler.set_random_state(seed=42)

    dataset = Dataset(
        data=training_data,
        transform=preprocessing,
    )

    total_empty = 0
    total_nonempty = 0

    print("\nREAL DATASET SAMPLER DIAGNOSTIC")
    print("=" * 65)

    for index in range(len(dataset)):
        item = dataset[index]

        image = item["image"]
        label = item["label"]

        source_foreground = int((label > 0).sum().item())

        print(f"\nVolume {index + 1}")
        print("-" * 45)
        print("Image shape:", tuple(image.shape))
        print("Label shape:", tuple(label.shape))
        print("Unique labels:", torch.unique(label).tolist())
        print("Source foreground voxels:", source_foreground)

        if image.shape != label.shape:
            print("ERROR: Image and label shapes differ!")
            continue

        if source_foreground == 0:
            print("WARNING: No foreground after preprocessing.")
            continue

        patches = sampler(item)

        empty = 0
        nonempty = 0

        for patch_index, patch in enumerate(patches, start=1):
            patch_foreground = int(
                (patch["label"] > 0).sum().item()
            )

            print(
                f"Patch {patch_index}: "
                f"{patch_foreground:,} foreground voxels"
            )

            if patch_foreground == 0:
                empty += 1
            else:
                nonempty += 1

        total_empty += empty
        total_nonempty += nonempty

        print(
            f"Volume result: {nonempty} nonempty, "
            f"{empty} empty"
        )

    print("\nFINAL SUMMARY")
    print("=" * 65)
    print("Nonempty patches:", total_nonempty)
    print("Empty patches:", total_empty)
    print(
        "Total patches:",
        total_empty + total_nonempty,
    )


if __name__ == "__main__":
    main()