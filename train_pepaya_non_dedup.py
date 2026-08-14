"""
Pelatihan dua model (MobileNetV2 & EfficientNet-B0) pada dataset tanpa dedup
(`dataset_split_tanpa_dedup`) dengan konfigurasi yang sama seperti versi dedup:
- Augmentasi moderat
- Regularisasi
- Fine-tuning dua tahap (freeze lalu unfreeze sebagian)

Perbedaan hanya pada sumber dataset dan penamaan artefak keluaran agar tidak
bertabrakan dengan versi dedup:
- Model: models/*_pepaya_non_dedup.keras
- Riwayat: models/*_history_non_dedup.json

Disiapkan untuk TensorFlow 2.20 + Keras 3.
"""

import os
import json

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # stabilitas CPU ops

import tensorflow as tf
from tensorflow.keras import Input, Model, regularizers
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense, Lambda
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as m_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as e_preprocess


DATASET_DIR = "dataset_split_tanpa_dedup"
MODELS_DIR = "models"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS_STAGE_1 = 8
EPOCHS_STAGE_2 = 12

# Urutan kelas harus konsisten
CLASS_NAMES = ["mature", "partiallymature", "unmature"]

os.makedirs(MODELS_DIR, exist_ok=True)


def build_datasets():
    train_raw = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATASET_DIR, "train"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        class_names=CLASS_NAMES,
        seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATASET_DIR, "val"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        class_names=CLASS_NAMES,
    )

    # Augmentasi moderat dan brightness kecil custom (identik versi dedup)
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
        Lambda(lambda x, training=None: tf.clip_by_value(
            x + tf.where(tf.cast(training, tf.bool), tf.random.uniform(tf.shape(x), -10.0, 10.0), 0.0), 0.0, 255.0
        )),
    ])

    train_ds = train_raw.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


def build_model(base_model, preprocess_fn, n_classes: int) -> tf.keras.Model:
    inputs = Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = preprocess_fn(inputs)
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    outputs = Dense(n_classes, activation="softmax", kernel_regularizer=regularizers.l2(1e-4))(x)
    model = Model(inputs, outputs)
    return model


def unfreeze_top_percentage(base_model: tf.keras.Model, pct: float = 0.2):
    total = len(base_model.layers)
    n_unfreeze = max(int(total * pct), 1)
    for l in base_model.layers[:-n_unfreeze]:
        l.trainable = False
    for l in base_model.layers[-n_unfreeze:]:
        l.trainable = True


def train_two_stage(model: tf.keras.Model, base_model: tf.keras.Model, name: str, train_ds, val_ds):
    ckpt_path = os.path.join(MODELS_DIR, f"{name}_pepaya_non_dedup.keras")

    # Tahap 1: freeze backbone
    base_model.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        EarlyStopping(patience=4, restore_best_weights=True),
        ModelCheckpoint(ckpt_path, save_best_only=True),
        ReduceLROnPlateau(factor=0.2, patience=2),
    ]
    history_1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_STAGE_1, callbacks=callbacks)

    # Tahap 2: fine-tuning top 20% layer
    unfreeze_top_percentage(base_model, 0.2)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history_2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_STAGE_2, callbacks=callbacks)

    # Gabungkan history
    history = {}
    for key in set(history_1.history.keys()).union(history_2.history.keys()):
        history[key] = history_1.history.get(key, []) + history_2.history.get(key, [])
    with open(os.path.join(MODELS_DIR, f"{name}_history_non_dedup.json"), "w", encoding="utf-8") as f:
        json.dump(history, f)

    # Simpan model terakhir (callback juga sudah menyimpan best)
    model.save(ckpt_path)
    print(f"Model {name} (non-dedup) selesai dilatih dan disimpan ke {ckpt_path}")


if __name__ == "__main__":
    tf.get_logger().setLevel("ERROR")
    num_classes = len(CLASS_NAMES)
    print("Kelas dataset (urut tetap):", CLASS_NAMES)
    train_ds, val_ds = build_datasets()

    # MobileNetV2
    mobilenet_base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    mobilenet_model = build_model(mobilenet_base, m_preprocess, num_classes)
    train_two_stage(mobilenet_model, mobilenet_base, "mobilenetv2", train_ds, val_ds)

    # EfficientNet-B0
    efficientnet_base = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    efficientnet_model = build_model(efficientnet_base, e_preprocess, num_classes)
    train_two_stage(efficientnet_model, efficientnet_base, "efficientnetb0", train_ds, val_ds)

    print("Seluruh proses pelatihan (non-dedup) selesai.")
