"""
Evaluasi model pada dataset tanpa dedup (split test) dengan metrik lengkap.
Menyimpan JSON metrik per model, gambar confusion matrix (PNG), dan ringkasan perbandingan
dengan nama berkas yang tidak berbenturan dengan versi dedup.

Perbedaan penamaan artefak:
- Metrik JSON: laporan/*_metrics_tanpa_dedup.json
- Confusion matrix: laporan/*_cm_tanpa_dedup.png
- Ringkasan perbandingan: laporan/perbandingan_ringkas_tanpa_dedup.json

Disusun untuk TensorFlow 2.20 dan Keras 3.
"""

import os
import json
import time
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

DATASET_DIR = "dataset_split_tanpa_dedup"
MODELS_DIR = "models"
LAPORAN_DIR = "laporan"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["mature", "partiallymature", "unmature"]


def build_test_ds():
    ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATASET_DIR, "test"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        class_names=CLASS_NAMES,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


def eval_model(model_name: str, test_ds):
    # model file berbeda: *_pepaya_non_dedup.keras
    model_path = os.path.join(MODELS_DIR, f"{model_name}_pepaya_non_dedup.keras")
    if not os.path.exists(model_path):
        return {"error": f"model {model_name} (non_dedup) tidak ditemukan"}

    model = tf.keras.models.load_model(model_path, compile=False)

    # Kumpulkan label dan probabilitas
    y_true: list[int] = []
    y_prob: list[list[float]] = []

    n_images = 0
    t0 = time.time()
    for x, y in test_ds:
        y_true.extend(y.numpy().tolist())
        probs = model.predict(x, verbose=0)
        y_prob.extend(probs.tolist())
        n_images += x.shape[0]
    t1 = time.time()

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = np.argmax(y_prob, axis=1)

    # Metrik utama
    acc = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro"))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted"))
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    os.makedirs(LAPORAN_DIR, exist_ok=True)
    plt.figure(figsize=(5.2, 4.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    out_png = os.path.join(LAPORAN_DIR, f"{model_name}_cm_tanpa_dedup.png")
    plt.savefig(out_png, bbox_inches="tight", dpi=140)
    plt.close()

    # AUC-ROC multiclass OVR (opsional jika valid)
    try:
        auc_ovr = float(roc_auc_score(y_true, y_prob, multi_class="ovr"))
        auc_reason = None
    except Exception as e:
        auc_ovr = None
        auc_reason = str(e)

    # Waktu inferensi
    total_time = float(t1 - t0)
    avg_time = float(total_time / max(n_images, 1))

    # Ukuran model
    try:
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
    except OSError:
        size_mb = None

    return {
        "accuracy": acc,
        "macro_f1": f1_macro,
        "weighted_f1": f1_weighted,
        "auc_ovr": auc_ovr,
        "auc_ovr_note": auc_reason,
        "classification_report": report,
        "confusion_matrix_png": out_png,
        "inference_total_sec": total_time,
        "inference_avg_sec": avg_time,
        "model_size_mb": size_mb,
    }


if __name__ == "__main__":
    tf.get_logger().setLevel("ERROR")
    os.makedirs(LAPORAN_DIR, exist_ok=True)
    test_ds = build_test_ds()

    metrics = {}
    for name in ["mobilenetv2", "efficientnetb0"]:
        result = eval_model(name, test_ds)
        out_json = os.path.join(LAPORAN_DIR, f"{name}_metrics_tanpa_dedup.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Tersimpan: {out_json}")
        metrics[name] = result

    # Perbandingan ringkas
    def safe(v):
        try:
            return float(v) if v is not None else None
        except Exception:
            return None

    comp = {
        "mobilenetv2": {
            "accuracy": safe(metrics.get("mobilenetv2", {}).get("accuracy")),
            "macro_f1": safe(metrics.get("mobilenetv2", {}).get("macro_f1")),
            "inference_avg_sec": safe(metrics.get("mobilenetv2", {}).get("inference_avg_sec")),
            "model_size_mb": safe(metrics.get("mobilenetv2", {}).get("model_size_mb")),
        },
        "efficientnetb0": {
            "accuracy": safe(metrics.get("efficientnetb0", {}).get("accuracy")),
            "macro_f1": safe(metrics.get("efficientnetb0", {}).get("macro_f1")),
            "inference_avg_sec": safe(metrics.get("efficientnetb0", {}).get("inference_avg_sec")),
            "model_size_mb": safe(metrics.get("efficientnetb0", {}).get("model_size_mb")),
        },
    }

    choose = None
    a = comp["mobilenetv2"]
    b = comp["efficientnetb0"]
    if a["macro_f1"] is not None and b["macro_f1"] is not None:
        if a["macro_f1"] > b["macro_f1"] + 1e-6:
            choose = "mobilenetv2"
        elif b["macro_f1"] > a["macro_f1"] + 1e-6:
            choose = "efficientnetb0"
        else:
            if a["inference_avg_sec"] is not None and b["inference_avg_sec"] is not None:
                choose = "mobilenetv2" if a["inference_avg_sec"] <= b["inference_avg_sec"] else "efficientnetb0"
            elif a["model_size_mb"] is not None and b["model_size_mb"] is not None:
                choose = "mobilenetv2" if a["model_size_mb"] <= b["model_size_mb"] else "efficientnetb0"

    summary = {"compare": comp, "recommended_for_deployment": choose}
    with open(os.path.join(LAPORAN_DIR, "perbandingan_ringkas_tanpa_dedup.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Tersimpan: laporan/perbandingan_ringkas_tanpa_dedup.json")
