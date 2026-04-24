"""
Fire and Smoke Detection — Demo / Inference
Usage:
    python predict.py --image path/to/image.jpg
    python predict.py --image path/to/image.jpg --model firesense_model.h5
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image

CLASSES  = ["fire", "normal", "smoke"]
IMG_SIZE = (224, 224)

# Colour coding for labels
LABEL_COLORS = {
    "fire":   "#FF4444",
    "smoke":  "#888888",
    "normal": "#44BB44",
}


def preprocess(img_path):
    img = keras_image.load_img(img_path, target_size=IMG_SIZE)
    arr = keras_image.img_to_array(img) / 255.0
    return img, np.expand_dims(arr, axis=0)


def predict(model, img_path):
    img, arr = preprocess(img_path)
    probs = model.predict(arr, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    return img, probs, pred_idx


def show_result(img_path, model):
    img, probs, pred_idx = predict(model, img_path)
    label = CLASSES[pred_idx]
    confidence = probs[pred_idx] * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"FIRESENSE Detection", fontsize=14, fontweight="bold")

    # Left: image with prediction overlay
    axes[0].imshow(img)
    color = LABEL_COLORS[label]
    axes[0].set_title(f"Prediction: {label.upper()} ({confidence:.1f}%)",
                      color=color, fontsize=13, fontweight="bold")
    axes[0].axis("off")

    # Add border colour
    for spine in axes[0].spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(4)

    # Right: bar chart of probabilities
    bar_colors = [LABEL_COLORS[c] for c in CLASSES]
    bars = axes[1].barh(CLASSES, probs * 100, color=bar_colors, edgecolor="white")
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Confidence (%)")
    axes[1].set_title("Class Probabilities")
    axes[1].grid(axis="x", alpha=0.3)

    for bar, prob in zip(bars, probs):
        axes[1].text(prob * 100 + 1, bar.get_y() + bar.get_height() / 2,
                     f"{prob*100:.1f}%", va="center", fontsize=11)

    plt.tight_layout()
    plt.savefig("prediction_result.png", dpi=150, bbox_inches="tight")
    print(f"\n  Prediction : {label.upper()}")
    print(f"  Confidence : {confidence:.2f}%")
    print(f"  Fire       : {probs[0]*100:.2f}%")
    print(f"  Normal     : {probs[1]*100:.2f}%")
    print(f"  Smoke      : {probs[2]*100:.2f}%")
    print("  Saved: prediction_result.png")
    plt.show()


def batch_demo(model, dataset_dir, n=9):
    """Show a grid of random test predictions from the dataset."""
    import os, random
    samples = []
    for cls in CLASSES:
        cls_dir = os.path.join(dataset_dir, cls)
        files = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir)
                 if f.lower().endswith((".jpg", ".png"))]
        samples.extend(random.sample(files, min(3, len(files))))

    random.shuffle(samples)
    samples = samples[:n]

    cols = 3
    rows = (len(samples) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten()

    for ax, path in zip(axes, samples):
        img, probs, pred_idx = predict(model, path)
        true_label = os.path.basename(os.path.dirname(path))
        pred_label = CLASSES[pred_idx]
        conf = probs[pred_idx] * 100
        correct = "✓" if true_label == pred_label else "✗"
        color = "#44BB44" if true_label == pred_label else "#FF4444"
        ax.imshow(img)
        ax.set_title(
            f"{correct} True: {true_label}\nPred: {pred_label} ({conf:.0f}%)",
            color=color, fontsize=10, fontweight="bold"
        )
        ax.axis("off")

    for ax in axes[len(samples):]:
        ax.axis("off")

    plt.suptitle("FIRESENSE — Batch Predictions", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("batch_predictions.png", dpi=150, bbox_inches="tight")
    print("  Saved: batch_predictions.png")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Fire & Smoke Detection — Inference")
    parser.add_argument("--image",   type=str, help="Path to a single image for prediction")
    parser.add_argument("--model",   type=str, default="firesense_model.h5")
    parser.add_argument("--batch",   action="store_true",
                        help="Run batch demo on dataset samples")
    parser.add_argument("--dataset", type=str, default="firesense_dataset",
                        help="Path to dataset folder (used with --batch)")
    args = parser.parse_args()

    print("Loading model:", args.model)
    model = load_model(args.model)

    if args.batch:
        print("Running batch demo...")
        batch_demo(model, args.dataset)
    elif args.image:
        show_result(args.image, model)
    else:
        print("Please provide --image <path> or --batch flag.")
        print("Example: python predict.py --image firesense_dataset/fire/fire_0001.jpg")


if __name__ == "__main__":
    main()
