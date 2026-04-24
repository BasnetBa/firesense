"""
Fire and Smoke Detection - FIRESENSE Dataset
CMS22202 Computer Vision and AI
Model: CNN with Transfer Learning (MobileNetV2)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import json

# ── Config ──────────────────────────────────────────────────────────────────
DATASET_DIR = "firesense_dataset"   # folder with fire/ smoke/ normal/ subdirs
IMG_SIZE    = (224, 224)            # MobileNetV2 expects 224×224
BATCH_SIZE  = 32
EPOCHS      = 30
CLASSES     = ["fire", "normal", "smoke"]
SEED        = 42
MODEL_PATH  = "firesense_model.h5"
# ────────────────────────────────────────────────────────────────────────────

def load_data(dataset_dir):
    """Load image paths and labels from folder structure."""
    paths, labels = [], []
    for label_idx, cls in enumerate(CLASSES):
        cls_dir = os.path.join(dataset_dir, cls)
        if not os.path.exists(cls_dir):
            raise FileNotFoundError(f"Class folder not found: {cls_dir}")
        files = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".png"))]
        for f in files:
            paths.append(os.path.join(cls_dir, f))
            labels.append(label_idx)
        print(f"  {cls}: {len(files)} images")
    return np.array(paths), np.array(labels)


def build_generators(train_paths, val_paths, test_paths,
                     train_labels, val_labels, test_labels):
    """Create ImageDataGenerators with augmentation for training."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        brightness_range=[0.8, 1.2],
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    def make_gen(datagen, paths, labels, shuffle=True):
        return datagen.flow_from_dataframe(
            dataframe=__import__("pandas").DataFrame({"filename": paths, "class": [CLASSES[l] for l in labels]}),
            x_col="filename",
            y_col="class",
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
            classes=CLASSES,
            shuffle=shuffle,
        )

    train_gen = make_gen(train_datagen, train_paths, train_labels, shuffle=True)
    val_gen   = make_gen(val_datagen,   val_paths,   val_labels,   shuffle=False)
    test_gen  = make_gen(val_datagen,   test_paths,  test_labels,  shuffle=False)
    return train_gen, val_gen, test_gen


def build_model(num_classes=3):
    """MobileNetV2 backbone with custom classification head."""
    base = MobileNetV2(weights="imagenet", include_top=False,
                       input_shape=(*IMG_SIZE, 3))
    # Freeze base initially
    base.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


def unfreeze_and_finetune(model, base):
    """Unfreeze top layers of base for fine-tuning."""
    base.trainable = True
    # Only fine-tune last 30 layers
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history, fine_history=None, save_path="training_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Combine histories if fine-tuning was done
    acc  = history.history["accuracy"]
    val_acc  = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    if fine_history:
        acc      += fine_history.history["accuracy"]
        val_acc  += fine_history.history["val_accuracy"]
        loss     += fine_history.history["loss"]
        val_loss += fine_history.history["val_loss"]
        split = len(history.history["accuracy"])
    else:
        split = None

    epochs_range = range(1, len(acc) + 1)

    axes[0].plot(epochs_range, acc,     label="Train Accuracy")
    axes[0].plot(epochs_range, val_acc, label="Val Accuracy")
    if split:
        axes[0].axvline(x=split, color="gray", linestyle="--", label="Fine-tune start")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, loss,     label="Train Loss")
    axes[1].plot(epochs_range, val_loss, label="Val Loss")
    if split:
        axes[1].axvline(x=split, color="gray", linestyle="--", label="Fine-tune start")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"  Saved: {save_path}")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, save_path="confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"  Saved: {save_path}")
    plt.show()


def main():
    print("=" * 60)
    print("  FIRESENSE — Fire & Smoke Detection")
    print("=" * 60)

    # 1. Load data
    print("\n[1] Loading dataset...")
    paths, labels = load_data(DATASET_DIR)
    print(f"  Total images: {len(paths)}")

    # 2. Split: 70% train / 15% val / 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)

    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # 3. Build generators
    print("\n[2] Building data generators with augmentation...")
    train_gen, val_gen, test_gen = build_generators(
        X_train, X_val, X_test, y_train, y_val, y_test)

    # 4. Build model
    print("\n[3] Building MobileNetV2 model...")
    model, base = build_model(num_classes=len(CLASSES))
    model.summary()

    # 5. Train (frozen base)
    print("\n[4] Training classification head (base frozen)...")
    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy"),
        ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor="val_accuracy"),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
    ]
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    # 6. Fine-tune
    print("\n[5] Fine-tuning top layers of MobileNetV2...")
    model = unfreeze_and_finetune(model, base)
    fine_history = model.fit(
        train_gen,
        epochs=15,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    # 7. Evaluate on test set
    print("\n[6] Evaluating on test set...")
    model.load_weights(MODEL_PATH)
    test_loss, test_acc = model.evaluate(test_gen, verbose=0)
    print(f"  Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  Test Loss:     {test_loss:.4f}")

    # Classification report
    test_gen.reset()
    y_pred_probs = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_gen.classes

    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASSES))

    # 8. Plots
    print("\n[7] Saving plots...")
    plot_history(history, fine_history)
    plot_confusion_matrix(y_true, y_pred)

    # 9. Save metrics
    metrics = {
        "test_accuracy": float(test_acc),
        "test_loss":     float(test_loss),
        "classes":       CLASSES,
        "report":        classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True),
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved: metrics.json")

    print("\n✅ Done! Model saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()
