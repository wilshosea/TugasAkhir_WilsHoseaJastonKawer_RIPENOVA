"""
5-Fold Stratified Cross Validation pada dataset dedup (`dataset_pepaya_bersih`)
tanpa mengubah pipeline utama. Evaluasi dilakukan terpisah untuk dua arsitektur:
- MobileNetV2
- EfficientNet-B0

Spesifikasi singkat:
- k=5, shuffle=True, random_state=42 (StratifiedKFold)
- Setiap fold: model baru, hyperparameter sama antar arsitektur
- Preprocessing sesuai tf.keras.applications (di tf.data pipeline)
- Augmentasi hanya pada data latih
- Test set tidak digunakan (hanya gabungan train+val untuk K-Fold)

Output:
- laporan/mobilenetv2_kfold_results.json
- laporan/efficientnetb0_kfold_results.json
"""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import List, Tuple, Dict

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras import Model, Input, regularizers
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as m_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as e_preprocess


# Konfigurasi konsisten dengan train_pepaya.py
DATASET_DIR = Path("dataset_pepaya_bersih")
LAPORAN_DIR = Path("laporan")
MODELS_DIR = Path("models")
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS_STAGE_1 = 10
EPOCHS_STAGE_2 = 20
CLASS_NAMES = ["mature", "partiallymature", "unmature"]


def _is_image(p: Path) -> bool:
    return p.suffix in {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".JPG", ".JPEG", ".PNG"}


def collect_trainval_paths(base: Path) -> Tuple[List[str], List[int]]:
    """Kumpulkan file path dan label dari train+val (tanpa test)."""
    paths: List[str] = []
    labels: List[int] = []
    for split in ("train", "val"):
        for idx, cls in enumerate(CLASS_NAMES):
            cdir = base / split / cls
            if not cdir.exists():
                continue
            for p in cdir.rglob("*"):
                if p.is_file() and _is_image(p):
                    paths.append(str(p))
                    labels.append(idx)
    return paths, labels


def decode_and_resize(path: tf.Tensor) -> tf.Tensor:
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    img = tf.cast(img, tf.float32)
    return img


def build_tfds(paths: List[str], labels: List[int], preprocess_fn, augment: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _map(path, label):
        img = decode_and_resize(path)
        if augment:
            # Augmentasi ringan: flip horizontal + jitter kecerahan kecil
            img = tf.image.random_flip_left_right(img)
            img = tf.clip_by_value(img + tf.random.uniform(tf.shape(img), -10.0, 10.0), 0.0, 255.0)
        img = preprocess_fn(img)
        return img, label

    if augment:
        ds = ds.shuffle(buffer_size=max(len(paths), 1), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(arch: str, n_classes: int) -> Tuple[Model, Model, callable]:
    """Bangun model dan kembalikan (model, base_model, preprocess_fn)."""
    if arch == "mobilenetv2":
        base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
        preprocess_fn = m_preprocess
    elif arch == "efficientnetb0":
        base = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
        preprocess_fn = e_preprocess
    else:
        raise ValueError("arch harus 'mobilenetv2' atau 'efficientnetb0'")

    inputs = Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    # Preprocessing dilakukan pada tf.data pipeline; jangan ulang di graph model
    # Jangan mengunci 'training' agar BN/Dropout mengikuti fase training saat fine-tuning
    x = base(inputs)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    outputs = Dense(n_classes, activation="softmax", kernel_regularizer=regularizers.l2(1e-4))(x)
    model = Model(inputs, outputs)
    return model, base, preprocess_fn


def unfreeze_top_percentage(base_model: Model, pct: float = 0.2):
    total = len(base_model.layers)
    n_unfreeze = max(int(total * pct), 1)
    for l in base_model.layers[:-n_unfreeze]:
        l.trainable = False
    for l in base_model.layers[-n_unfreeze:]:
        l.trainable = True


def train_two_stage(model: Model, base_model: Model, train_ds, val_ds, ckpt_path: Path | None = None, class_weight: Dict[int, float] | None = None):
    callbacks = [
        EarlyStopping(patience=4, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.2, patience=2),
    ]
    if ckpt_path is not None:
        callbacks.append(ModelCheckpoint(str(ckpt_path), save_best_only=True))

    # Tahap 1: freeze backbone
    base_model.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_STAGE_1, callbacks=callbacks, verbose=0, class_weight=class_weight)

    # Tahap 2: unfreeze top 20%
    unfreeze_top_percentage(base_model, 0.4)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_STAGE_2, callbacks=callbacks, verbose=0, class_weight=class_weight)

    return model


def evaluate_fold(model: Model, val_ds) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    y_true: List[int] = []
    y_prob: List[List[float]] = []
    for x, y in val_ds:
        y_true.extend(y.numpy().tolist())
        probs = model.predict(x, verbose=0)
        y_prob.extend(probs.tolist())
    y_true = np.array(y_true)
    y_pred = np.argmax(np.array(y_prob), axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}, y_true, y_pred


def run_kfold(arch: str) -> Dict:
    paths, labels = collect_trainval_paths(DATASET_DIR)
    if not paths:
        raise SystemExit("Dataset kosong untuk K-Fold (periksa dataset_pepaya_bersih train+val).")
    X = np.array(paths)
    y = np.array(labels)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_results: List[Dict] = []
    all_true: List[int] = []
    all_pred: List[int] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        tf.keras.backend.clear_session()
        model, base, preprocess_fn = build_model(arch, n_classes=len(CLASS_NAMES))

        train_paths = X[tr_idx].tolist()
        train_labels = y[tr_idx].tolist()
        val_paths = X[va_idx].tolist()
        val_labels = y[va_idx].tolist()

        train_ds = build_tfds(train_paths, train_labels, preprocess_fn, augment=True)
        val_ds = build_tfds(val_paths, val_labels, preprocess_fn, augment=False)
        # Class weight untuk menangani ketidakseimbangan label pada training fold
        classes = np.array(sorted(set(train_labels)))
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=np.array(train_labels))
        class_weight = {int(c): float(w) for c, w in zip(classes, weights)}

        train_two_stage(model, base, train_ds, val_ds, ckpt_path=None, class_weight=class_weight)
        metrics, y_true, y_pred = evaluate_fold(model, val_ds)
        fold_results.append({"fold": fold_idx, **metrics})
        print(f"[{arch}] Fold {fold_idx}: acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f}")
        all_true.extend(y_true.tolist())
        all_pred.extend(y_pred.tolist())

    # Agregasi statistik
    def stats(key: str):
        vals = np.array([fr[key] for fr in fold_results], dtype=float)
        return float(vals.mean()), float(vals.std(ddof=0))

    acc_mean, acc_std = stats("accuracy")
    f1_mean, f1_std = stats("f1")
    prec_mean, _ = stats("precision")
    rec_mean, _ = stats("recall")

    # Confusion matrix agregat (berdasarkan seluruh validation folds)
    y_true_all = np.array(all_true, dtype=int)
    y_pred_all = np.array(all_pred, dtype=int)
    cm = confusion_matrix(y_true_all, y_pred_all, labels=list(range(len(CLASS_NAMES))))
    # Normalisasi baris (per-kelas aktual)
    with np.errstate(divide='ignore', invalid='ignore'):
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums!=0)

    # Simpan artefak CM
    LAPORAN_DIR.mkdir(parents=True, exist_ok=True)
    np.save(LAPORAN_DIR / f"{arch}_kfold_confusion_matrix.npy", cm)
    np.save(LAPORAN_DIR / f"{arch}_kfold_confusion_matrix_normalized.npy", cm_norm)

    # Plot CM absolut
    plt.figure(figsize=(5.6, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    cm_png = str(LAPORAN_DIR / f"{arch}_kfold_confusion_matrix.png")
    plt.savefig(cm_png, bbox_inches="tight", dpi=140)
    plt.close()

    # Plot CM normalisasi baris
    plt.figure(figsize=(5.6, 4.8))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0.0, vmax=1.0,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    cmn_png = str(LAPORAN_DIR / f"{arch}_kfold_confusion_matrix_normalized.png")
    plt.savefig(cmn_png, bbox_inches="tight", dpi=140)
    plt.close()

    result = {
        "fold_results": fold_results,
        "accuracy_mean": acc_mean,
        "accuracy_std": acc_std,
        "f1_mean": f1_mean,
        "f1_std": f1_std,
        "precision_mean": prec_mean,
        "recall_mean": rec_mean,
        "confusion_matrix": cm.tolist(),
    }
    return result


def main():
    tf.get_logger().setLevel("ERROR")
    LAPORAN_DIR.mkdir(parents=True, exist_ok=True)

    for arch in ("mobilenetv2", "efficientnetb0"):
        res = run_kfold(arch)
        out_name = f"{arch}_kfold_results.json"
        with open(LAPORAN_DIR / out_name, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"Tersimpan: {LAPORAN_DIR / out_name}")


if __name__ == "__main__":
    main()
