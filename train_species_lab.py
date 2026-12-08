import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = 160
BATCH_SIZE = 32
FAST_LAB_MODE = False  # Set to False for full dataset split
BASE_EPOCHS = 5
HEAD_EPOCHS = 4
FINETUNE_EPOCHS = 3

# 1. Load train / val / test splits from tf_flowers
if FAST_LAB_MODE:
    splits = ["train[:40%]", "train[40%:55%]", "train[55%:70%]"]
else:
    splits = ["train[:65%]", "train[65%:82.5%]", "train[82.5%:]"]

(ds_train, ds_val, ds_test), ds_info = tfds.load(
    "tf_flowers",
    split=splits,
    with_info=True,
    as_supervised=True,
)

class_names = ds_info.features["label"].names
num_classes = len(class_names)
print("Species:", class_names)

# TODO 1: Print class counts in ds_train so you can check class balance
label_counts = Counter(int(label) for _, label in tfds.as_numpy(ds_train))
total = sum(label_counts.values())
print("\nTraining class balance:")
for idx, name in enumerate(class_names):
    count = label_counts.get(idx, 0)
    print(f"  {name:<12} {count:>5}  ({count / total:.1%})")
print(f"  {'TOTAL':<12} {total:>5}\n")


def prep_base(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    return tf.cast(image, tf.float32), label


# TODO 2: Create a Keras Sequential data_augmentation pipeline with
# RandomFlip("horizontal"), RandomRotation(0.15), and RandomZoom(0.15)
data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
    ],
    name="augmentation",
)


def prep_train(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)
    # TODO 3: Apply data_augmentation(image, training=True) and return (aug_img, label)
    aug_img = data_augmentation(image, training=True)
    return aug_img, label


train_ds = (
    ds_train.map(prep_train, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(500)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
val_ds = (
    ds_val.map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
test_ds = (
    ds_test.map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


# 2. Architecture 1: Baseline CNN from scratch
def build_baseline_cnn(input_shape, n_classes):
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)

    # TODO 4: Build 3 Conv2D -> BatchNormalization -> MaxPooling2D blocks
    # (e.g., 32, 64, 128 filters with kernel_size=3 and activation="relu")
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, kernel_size=3, padding="same", activation="relu")(x)
        # momentum=0.9 (default 0.99): the moving mean/variance used at inference
        # converge within a few epochs; with 0.99 they lag and the model predicts
        # a single class on val/test even when training accuracy is good.
        x = tf.keras.layers.BatchNormalization(momentum=0.9)(x)
        x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="baseline_cnn")


# 3. Architecture 2: MobileNetV2 Transfer Learning + Fine-Tuning
def build_mobilenet_model(input_shape, n_classes):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="mobilenet_v2")
    return model, base_model


def evaluate_on_test(model, dataset, labels):
    y_true, y_pred = [], []
    for x_batch, y_batch in dataset:
        probs = model.predict(x_batch, verbose=0)
        y_true.extend(y_batch.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    # TODO 5: Print confusion_matrix(y_true, y_pred) and
    # classification_report(y_true, y_pred, target_names=labels, digits=3)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    print("Confusion matrix (rows = true, cols = predicted):")
    print("            " + " ".join(f"{n[:10]:>10}" for n in labels))
    for name, row in zip(labels, cm):
        print(f"{name[:10]:>10}  " + " ".join(f"{v:>10}" for v in row))

    # Most confused pair = largest off-diagonal cell
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    i, j = np.unravel_index(np.argmax(off_diag), off_diag.shape)
    print(f"\nMost confused pair: {labels[i]} -> {labels[j]} ({off_diag[i, j]} images)\n")

    print(classification_report(y_true, y_pred, target_names=labels, digits=3, zero_division=0))
    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    print(f"Test accuracy: {acc:.2%}")
    return acc


# Train Baseline CNN
t0 = time.time()
baseline_model = build_baseline_cnn((IMG_SIZE, IMG_SIZE, 3), num_classes)
baseline_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
baseline_model.fit(train_ds, validation_data=val_ds, epochs=BASE_EPOCHS, verbose=1)
baseline_time = time.time() - t0
print(f"\n--- Baseline CNN ({baseline_time:.1f}s) ---")
baseline_test_acc = evaluate_on_test(baseline_model, test_ds, class_names)

# Train MobileNetV2 (Head first, then fine-tune top layers)
t1 = time.time()
mobilenet_model, base_model = build_mobilenet_model((IMG_SIZE, IMG_SIZE, 3), num_classes)
mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
mobilenet_model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS, verbose=1)

# TODO 6: Unfreeze base_model, keep all layers except the last 25 frozen
# (layer.trainable = False), recompile with Adam(1e-4), and fit for FINETUNE_EPOCHS
base_model.trainable = True
for layer in base_model.layers[:-25]:
    layer.trainable = False
# Keep BatchNorm layers frozen too, so their running statistics are not disturbed
for layer in base_model.layers[-25:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
mobilenet_model.fit(train_ds, validation_data=val_ds, epochs=FINETUNE_EPOCHS, verbose=1)

mobilenet_time = time.time() - t1
print(f"\n--- MobileNetV2 ({mobilenet_time:.1f}s) ---")
mobilenet_test_acc = evaluate_on_test(mobilenet_model, test_ds, class_names)

# Summary for the lab-questions table
print("\n=========== SUMMARY ===========")
print(f"{'Metric':<20}{'Baseline CNN':>15}{'MobileNetV2':>15}")
print(f"{'Training time (s)':<20}{baseline_time:>15.1f}{mobilenet_time:>15.1f}")
print(f"{'Test accuracy (%)':<20}{baseline_test_acc * 100:>15.1f}{mobilenet_test_acc * 100:>15.1f}")
print(f"{'Parameters':<20}{baseline_model.count_params():>15,}{mobilenet_model.count_params():>15,}")

# Save only the best model to keep repo lightweight for free hosting
best_model = mobilenet_model if mobilenet_test_acc >= baseline_test_acc else baseline_model
best_model.save("best_plant_species_model.keras")
with open("species_labels.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)

print(f"Saved best model ({best_model.name}) -> best_plant_species_model.keras")
