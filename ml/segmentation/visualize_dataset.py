
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from ml.segmentation.dataset import create_segmentation_loader


OUTPUT_DIR = Path("data/processed/segmentation_previews")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # The function returns (dataset, loader).
    dataset, loader = create_segmentation_loader()

    print("Dataset size:", len(dataset))
    print("Loader type:", type(loader))

    print("\nSearching for a volume with cancer annotations...")

    selected_sample = None
    selected_index = None

    # Inspect one patient volume at a time.
    for index in range(len(dataset)):
        sample = dataset[index]

        image = sample["image"]
        mask = sample["label"]

        # Remove the channel dimension.
        mask_3d = mask[0]

        # Count foreground voxels along the depth dimension.
        foreground_counts = torch.count_nonzero(
            mask_3d > 0,
            dim=(0, 1),
        )

        total_foreground = int(foreground_counts.sum().item())

        print(
            f"Volume {index + 1}/{len(dataset)}: "
            f"{total_foreground} cancer-labelled voxels"
        )

        if total_foreground > 0:
            selected_sample = sample
            selected_index = index
            break

        del sample, image, mask, mask_3d

    if selected_sample is None:
        raise RuntimeError(
            "No cancer-labelled voxels found in the inspected dataset."
        )

    image = selected_sample["image"][0]
    mask = selected_sample["label"][0]

    foreground_counts = torch.count_nonzero(
        mask > 0,
        dim=(0, 1),
    )

    best_slice = int(torch.argmax(foreground_counts).item())
    max_foreground = int(foreground_counts[best_slice].item())

    image_slice = image[:, :, best_slice].cpu().numpy()
    mask_slice = mask[:, :, best_slice].cpu().numpy()

    print("\nSelected volume:", selected_index)
    print("Selected slice:", best_slice)
    print("Cancer pixels in selected slice:", max_foreground)
    print("CT slice shape:", image_slice.shape)
    print("Mask slice shape:", mask_slice.shape)
    print("Unique mask labels:", torch.unique(mask).tolist())

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image_slice, cmap="gray")
    axes[0].set_title("CT Image")

    axes[1].imshow(mask_slice, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground Truth Cancer Mask")

    axes[2].imshow(image_slice, cmap="gray")
    axes[2].imshow(
        mask_slice,
        cmap="Reds",
        alpha=0.5,
        vmin=0,
        vmax=1,
    )
    axes[2].set_title("CT + Cancer Segmentation")

    for axis in axes:
        axis.axis("off")

    fig.suptitle(
        f"MediScan AI - Patient Volume {selected_index + 1}, "
        f"Slice {best_slice}"
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / "segmentation_preview.png"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nPreview saved:", output_path)


if __name__ == "__main__":
    main()
