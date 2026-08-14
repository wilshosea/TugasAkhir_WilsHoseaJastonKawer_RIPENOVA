import os
import csv
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix

DATASET_DIR = "dataset_pepaya_bersih"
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

    file_paths = list(ds.file_paths)
    return ds.prefetch(tf.data.AUTOTUNE), file_paths


def cek_model(model_name, test_ds, file_paths):
    model_path = os.path.join(MODELS_DIR, f"{model_name}_pepaya.keras")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")

    model = tf.keras.models.load_model(model_path, compile=False)

    y_true = []
    y_prob = []

    for x, y in test_ds:
        y_true.extend(y.numpy().tolist())
        probs = model.predict(x, verbose=0)
        y_prob.extend(probs.tolist())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = np.argmax(y_prob, axis=1)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))

    rows = []
    salah = []

    for i, path in enumerate(file_paths):
        actual = CLASS_NAMES[int(y_true[i])]
        pred = CLASS_NAMES[int(y_pred[i])]
        confidence = float(y_prob[i][y_pred[i]]) * 100

        row = {
            "model": model_name,
            "nama_file": os.path.basename(path),
            "path": path,
            "kelas_aktual": actual,
            "prediksi": pred,
            "confidence": round(confidence, 2),
            "status": "Benar" if actual == pred else "Salah",
        }

        rows.append(row)

        if actual != pred:
            salah.append(row)

    return rows, salah, cm


if __name__ == "__main__":
    tf.get_logger().setLevel("ERROR")
    os.makedirs(LAPORAN_DIR, exist_ok=True)

    test_ds, file_paths = build_test_ds()

    semua_rows = []
    semua_salah = {}

    for model_name in ["mobilenetv2", "efficientnetb0"]:
        rows, salah, cm = cek_model(model_name, test_ds, file_paths)

        semua_rows.extend(rows)
        semua_salah[model_name] = salah

        print("\n==============================")
        print(f"MODEL: {model_name}")
        print("==============================")
        print("Confusion Matrix:")
        print(cm)
        print(f"Total data uji: {len(rows)}")
        print(f"Total salah: {len(salah)}")
        print("Data salah:")
        for item in salah:
            print(
                f"- {item['nama_file']} | aktual={item['kelas_aktual']} | "
                f"prediksi={item['prediksi']} | confidence={item['confidence']}%"
            )

    detail_path = os.path.join(LAPORAN_DIR, "prediksi_test_dedup_detail.csv")
    salah_path = os.path.join(LAPORAN_DIR, "sampel_salah_klasifikasi.csv")

    with open(detail_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "model",
            "nama_file",
            "path",
            "kelas_aktual",
            "prediksi",
            "confidence",
            "status",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(semua_rows)

    semua_salah_rows = []
    for model_name, salah_rows in semua_salah.items():
        semua_salah_rows.extend(salah_rows)

    with open(salah_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "model",
            "nama_file",
            "path",
            "kelas_aktual",
            "prediksi",
            "confidence",
            "status",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(semua_salah_rows)

    print("\nSelesai.")
    print(f"Detail prediksi disimpan di: {detail_path}")
    print(f"Sampel salah klasifikasi disimpan di: {salah_path}")