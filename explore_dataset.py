"""
FIRESENSE Dataset Explorer
Run this first to understand and visualise the dataset.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

DATASET_DIR = "firesense_dataset"
CLASSES     = ["fire", "normal", "smoke"]
CLASS_COLORS = {"fire": "#FF4444", "normal": "#44BB44", "smoke": "#888888"}


def dataset_stats():
    """Print and plot dataset statistics."""
    counts = {}
    for cls in CLASSES:
        cls_dir = os.path.join(DATASET_DIR, cls)
        files = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".png"))]
        counts[cls] = len(files)
        print(f"  {cls:8s}: {len(files)} images")
    print(f"  {'TOTAL':8s}: {sum(counts.values())} images")
    return counts


def show_sample_grid(n_per_class=4):
    """Display sample images from each class."""
    fig = plt.figure(figsize=(16, 5 * len(CLASSES)))
    gs = gridspec.GridSpec(len(CLASSES), n_per_class, figure=fig,
                           hspace=0.4, wspace=0.2)

    for row, cls in enumerate(CLASSES):
        cls_dir = os.path.join(DATASET_DIR, cls)
        files   = sorted(os.listdir(cls_dir))[:n_per_class]

        for col, fname in enumerate(files):
            ax = fig.add_subplot(gs[row, col])
            img = Image.open(os.path.join(cls_dir, fname)).resize((224, 224))
            ax.imshow(img)
            ax.set_title(f"{cls.upper()}\n{fname}", fontsize=9,
                         color=CLASS_COLORS[cls], fontweight="bold")
            ax.axis("off")

    fig.suptitle("FIRESENSE Dataset — Sample Images", fontsize=16, fontweight="bold", y=0.98)
    plt.savefig("dataset_samples.png", dpi=150, bbox_inches="tight")
    print("  Saved: dataset_samples.png")
    plt.show()


def plot_class_distribution(counts):
    """Bar chart of class distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Bar
    colors = [CLASS_COLORS[c] for c in CLASSES]
    axes[0].bar(CLASSES, [counts[c] for c in CLASSES], color=colors, edgecolor="white", linewidth=1.5)
    axes[0].set_title("Class Distribution", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Number of Images")
    axes[0].set_ylim(0, max(counts.values()) * 1.2)
    for i, cls in enumerate(CLASSES):
        axes[0].text(i, counts[cls] + 1, str(counts[cls]), ha="center", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    # Pie
    axes[1].pie(
        [counts[c] for c in CLASSES],
        labels=CLASSES,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    axes[1].set_title("Class Split", fontsize=13, fontweight="bold")

    plt.suptitle("FIRESENSE Dataset Statistics", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=150, bbox_inches="tight")
    print("  Saved: class_distribution.png")
    plt.show()


def pixel_intensity_analysis():
    """Plot average pixel intensity histograms per class."""
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(15, 4), sharey=True)

    for ax, cls in zip(axes, CLASSES):
        cls_dir = os.path.join(DATASET_DIR, cls)
        files   = sorted(os.listdir(cls_dir))
        all_r, all_g, all_b = [], [], []

        for fname in files[:50]:  # sample 50 per class for speed
            img = np.array(Image.open(os.path.join(cls_dir, fname)).resize((64, 64)))
            if img.ndim == 3:
                all_r.extend(img[:, :, 0].flatten())
                all_g.extend(img[:, :, 1].flatten())
                all_b.extend(img[:, :, 2].flatten())

        ax.hist(all_r, bins=50, color="red",   alpha=0.5, label="R", density=True)
        ax.hist(all_g, bins=50, color="green", alpha=0.5, label="G", density=True)
        ax.hist(all_b, bins=50, color="blue",  alpha=0.5, label="B", density=True)
        ax.set_title(f"{cls.upper()}", color=CLASS_COLORS[cls], fontweight="bold")
        ax.set_xlabel("Pixel Value")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Density")
    plt.suptitle("RGB Pixel Intensity Distribution per Class", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("pixel_intensity.png", dpi=150, bbox_inches="tight")
    print("  Saved: pixel_intensity.png")
    plt.show()


def main():
    print("=" * 50)
    print("  FIRESENSE Dataset Explorer")
    print("=" * 50)

    print("\n[1] Dataset Statistics:")
    counts = dataset_stats()

    print("\n[2] Generating sample image grid...")
    show_sample_grid(n_per_class=4)

    print("\n[3] Plotting class distribution...")
    plot_class_distribution(counts)

    print("\n[4] Analysing pixel intensities...")
    pixel_intensity_analysis()

    print("\n✅ Exploration complete!")


if __name__ == "__main__":
    main()
