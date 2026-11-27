
import torch

from monai.transforms import RandCropByPosNegLabeld


def main():
    torch.manual_seed(42)

    # Synthetic image and label.
    # One known foreground voxel at the centre.
    image = torch.zeros(1, 64, 64, 64)
    label = torch.zeros(1, 64, 64, 64)

    label[0, 32, 32, 32] = 1

    sampler = RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=(32, 32, 32),
        pos=3,
        neg=1,
        num_samples=4,
    )

    sampler.set_random_state(seed=42)

    samples = sampler({
        "image": image,
        "label": label,
    })

    print("MONAI SAMPLER SYNTHETIC TEST")
    print("=" * 50)

    print("Expected foreground voxels in source:", 1)
    print("Requested patches:", 4)

    empty_patches = 0
    foreground_patches = 0

    for index, sample in enumerate(samples):

        cancer_voxels = int(
            (sample["label"] == 1).sum().item()
        )

        if cancer_voxels == 0:
            empty_patches += 1
        else:
            foreground_patches += 1

        print(
            f"Patch {index + 1}: "
            f"Cancer voxels={cancer_voxels}"
        )

    print("\nRESULTS")
    print("-" * 50)
    print("Foreground-containing patches:", foreground_patches)
    print("Empty patches:", empty_patches)

    if foreground_patches == 0:
        raise RuntimeError(
            "Sampler failed to select the known foreground voxel."
        )

    print("\nSYNTHETIC SAMPLER TEST COMPLETED")


if __name__ == "__main__":
    main()
