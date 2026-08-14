"""
Aplikasi Streamlit (Bahasa Indonesia) dengan 2 mode:
- Mode Penelitian: menampilkan metrik dari laporan/*.json, confusion matrix, teknologi model, dan grafik pelatihan.
- Mode Uji Gambar: unggah gambar -> probabilitas 3 kelas + Grad-CAM untuk kedua model.
"""

import os
import json
from typing import Dict

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

from gradcam_utils import make_gradcam_heatmap, overlay_heatmap


MODELS_DIR = "models"
LAPORAN_DIR = "laporan"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["mature", "partiallymature", "unmature"]
DISPLAY_NAME = {"mobilenetv2": "MobileNetV2", "efficientnetb0": "EfficientNet-B0"}
INDO_LABEL = {"mature": "Matang", "partiallymature": "Setengah Matang", "unmature": "Mentah"}


@st.cache_resource(show_spinner=False)
def load_model_cached(name: str):
    path = os.path.join(MODELS_DIR, f"{name}_pepaya.keras")
    if os.path.exists(path):
        try:
            return tf.keras.models.load_model(path, compile=False)
        except Exception:
            return None
    return None


@st.cache_data(show_spinner=False)
def load_metrics_json(name: str) -> Dict:
    path = os.path.join(LAPORAN_DIR, f"{name}_metrics.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


@st.cache_data(show_spinner=False)
def load_metrics_json_variant(name: str, variant: str) -> Dict:
    """Load metrik untuk varian: 'dedup' atau 'tanpa_dedup'."""
    suffix = "" if variant == "dedup" else "_tanpa_dedup"
    path = os.path.join(LAPORAN_DIR, f"{name}_metrics{suffix}.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


@st.cache_data(show_spinner=False)
def load_kfold_json(name: str) -> Dict:
    """Load hasil K-Fold untuk model (hanya untuk varian Dedup)."""
    path = os.path.join(LAPORAN_DIR, f"{name}_kfold_results.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def preprocess_image(image: Image.Image):
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = tf.keras.preprocessing.image.img_to_array(image)
    return np.expand_dims(arr, axis=0)


def predict_models(x, models: Dict[str, tf.keras.Model]):
    out = {}
    for name, m in models.items():
        if m is None:
            continue
        preds = m.predict(x, verbose=0)[0]
        idx = int(np.argmax(preds))
        out[name] = {"label": CLASS_NAMES[idx], "confidence": float(preds[idx]), "probs": preds.tolist()}
    return out


def format_pct(v):
    try:
        v = float(v)
    except Exception:
        return "-"
    if 0.0 <= v <= 1.0:
        v *= 100
    return f"{v:.2f}%"


st.set_page_config(
    page_title="Perbandingan MobileNetV2 & EfficientNet-B0 | Klasifikasi Kematangan Pepaya",
    layout="wide",
)

# CSS: rapikan tampilan dan sembunyikan h1 bawaan agar tidak dobel
st.markdown(
    """
    <style>
      h1 { display:none; }
      /* Tambah jarak atas agar hero tidak terpotong */
      .block-container { padding-top: 56px !important; }
      .note {font-size:13px;color:#444}
      .metric-box {border:1.5px solid #E2E8F0; border-left:6px solid #3576F6; border-radius:10px; padding:10px; box-sizing:border-box; overflow:hidden; margin-bottom:12px;}
      .metric-box table { width:100%; max-width:100%; border-collapse:separate; border-spacing:0; table-layout:fixed; }
      .metric-box th, .metric-box td { padding:10px 12px; text-align:center; border-bottom:1px solid #EEF2F7; word-wrap:break-word; }
      .metric-title { font-weight:800; margin:4px 0 10px 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Hero card (header)
st.markdown(
    """
    <div style="padding:18px 22px;border-radius:12px;background:#F5F9FF;border:1.5px solid #CFE1FF; border-left:6px solid #3576F6;">
      <div style="font-size:22px;font-weight:800;color:#0F172A;margin-bottom:6px;">Perbandingan Arsitektur MobileNetV2 dan EfficientNet-B0 Untuk Klasifikasi Tingkat Kematangan Buah Pepaya</div>
      <div style="color:#334155;">Sistem ini membandingkan performa dua arsitektur CNN ringan dalam mengklasifikasikan tingkat kematangan pepaya berbasis citra RGB. Dataset berasal dari Kaggle dan telah dibersihkan (deduplikasi + split anti-kebocoran).</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["Mode Penelitian", "Mode Uji Gambar"])

with tab1:
    # Ringkasan metrik dua kolom
    with st.container():
        st.subheader("Ringkasan Metrik")
        src = st.radio("Sumber metrik", ["Dedup", "Tanpa Dedup"], horizontal=True)
        variant = "dedup" if src == "Dedup" else "tanpa_dedup"
        rm1, rm2 = st.columns(2)
        if variant == "dedup":
            k_m = load_kfold_json("mobilenetv2")
            k_e = load_kfold_json("efficientnetb0")
            # Ambil waktu inferensi dari laporan holdout dedup
            m_m_hold = load_metrics_json_variant("mobilenetv2", "dedup")
            m_e_hold = load_metrics_json_variant("efficientnetb0", "dedup")
        else:
            m_m = load_metrics_json_variant("mobilenetv2", variant)
            m_e = load_metrics_json_variant("efficientnetb0", variant)

        def render_metric_box(title, m):
            if not m:
                st.info("Belum ada laporan evaluasi. Jalankan evaluasi_model.py.")
                return
            acc = format_pct(m.get("accuracy"))
            f1m = format_pct(m.get("macro_f1"))
            auc = f"{m['auc_ovr']:.3f}" if m.get("auc_ovr") is not None else "-"
            size = f"{m.get('model_size_mb', '-'):.2f} MB" if m.get('model_size_mb') is not None else "-"
            inf = f"{m.get('inference_avg_sec', '-'):.4f} dtk" if m.get('inference_avg_sec') is not None else "-"
            st.markdown(
                f"""
                <div class='metric-box'>
                  <div class='metric-title'>{title}</div>
                  <table>
                    <thead><tr><th>Akurasi</th><th>F1-Score</th><th>AUC-ROC</th><th>Ukuran Model</th><th>Waktu Inferensi</th></tr></thead>
                    <tbody><tr><td>{acc}</td><td>{f1m}</td><td>{auc}</td><td>{size}</td><td>{inf}</td></tr></tbody>
                  </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

        def render_metric_box_nondedup(title, m):
            if not m:
                st.info("Belum ada laporan evaluasi. Jalankan evaluasi_model_non_dedup.py.")
                return
            acc = format_pct(m.get("accuracy"))
            f1m = format_pct(m.get("macro_f1"))
            # Ambil precision/recall macro dari classification_report jika tersedia
            cr = m.get("classification_report", {}) if isinstance(m.get("classification_report"), dict) else {}
            macro = cr.get("macro avg", {}) if isinstance(cr.get("macro avg"), dict) else {}
            prec = format_pct(macro.get("precision")) if macro else "-"
            rec = format_pct(macro.get("recall")) if macro else "-"
            inf = "-"
            if m.get("inference_avg_sec") is not None:
                try:
                    inf = f"{float(m['inference_avg_sec']):.4f} dtk"
                except Exception:
                    inf = "-"
            st.markdown(
                f"""
                <div class='metric-box'>
                  <div class='metric-title'>{title}</div>
                  <table>
                    <thead><tr><th>Akurasi</th><th>F1-Score (Macro)</th><th>Precision (Macro)</th><th>Recall (Macro)</th><th>Waktu Inferensi</th></tr></thead>
                    <tbody><tr><td>{acc}</td><td>{f1m}</td><td>{prec}</td><td>{rec}</td><td>{inf}</td></tr></tbody>
                  </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

        def render_metric_box_kfold(title, k, holdout_metrics: Dict):
            if not k:
                st.info("Belum ada hasil K-Fold. Jalankan kfold_cv_pepaya.py.")
                return
            acc_mean = format_pct(k.get("accuracy_mean"))
            acc_std = format_pct(k.get("accuracy_std")) if k.get("accuracy_std") is not None else "-"
            f1_mean = format_pct(k.get("f1_mean"))
            f1_std = format_pct(k.get("f1_std")) if k.get("f1_std") is not None else "-"
            prec_mean = format_pct(k.get("precision_mean"))
            rec_mean = format_pct(k.get("recall_mean"))
            inf = "-"
            if isinstance(holdout_metrics, dict) and holdout_metrics.get("inference_avg_sec") is not None:
                try:
                    inf = f"{float(holdout_metrics['inference_avg_sec']):.4f} dtk"
                except Exception:
                    inf = "-"
            st.markdown(
                f"""
                <div class='metric-box'>
                  <div class='metric-title'>{title}</div>
                  <table>
                    <thead><tr><th>Akurasi (meanÂ±std)</th><th>F1-Score (meanÂ±std)</th><th>Precision (macro)</th><th>Recall (macro)</th><th>Waktu Inferensi</th></tr></thead>
                    <tbody><tr><td>{acc_mean} Â± {acc_std}</td><td>{f1_mean} Â± {f1_std}</td><td>{prec_mean}</td><td>{rec_mean}</td><td>{inf}</td></tr></tbody>
                  </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if variant == "dedup":
            with rm1:
                render_metric_box_kfold("Ringkasan K-Fold - MobileNetV2", k_m, m_m_hold)
            with rm2:
                render_metric_box_kfold("Ringkasan K-Fold - EfficientNet-B0", k_e, m_e_hold)
        else:
            with rm1:
                render_metric_box_nondedup("Ringkasan Metrik - MobileNetV2 (Tanpa Dedup)", m_m)
            with rm2:
                render_metric_box_nondedup("Ringkasan Metrik - EfficientNet-B0 (Tanpa Dedup)", m_e)

    # Confusion matrix di bawah Ringkasan Metrik
    st.subheader("Confusion Matrix")
    cm1, cm2 = st.columns(2)
    with cm1:
        m = load_metrics_json_variant("mobilenetv2", variant)
        st.caption(DISPLAY_NAME["mobilenetv2"])
        if variant == "dedup":
            # Tampilkan CM K-Fold jika tersedia
            cm_path = os.path.join(LAPORAN_DIR, "mobilenetv2_kfold_confusion_matrix.png")
            cmn_path = os.path.join(LAPORAN_DIR, "mobilenetv2_kfold_confusion_matrix_normalized.png")
            shown = False
            if os.path.exists(cm_path):
                st.image(cm_path, caption="Confusion Matrix (K-Fold, absolut)", use_column_width=True)
                shown = True
            if os.path.exists(cmn_path):
                st.image(cmn_path, caption="Confusion Matrix (K-Fold, normalized)", use_column_width=True)
                shown = True
            if not shown:
                st.info("Gambar confusion matrix K-Fold belum tersedia. Jalankan kfold_cv_pepaya.py.")
        elif m and m.get("confusion_matrix_png") and os.path.exists(m["confusion_matrix_png"]):
            st.image(m["confusion_matrix_png"], use_column_width=True)
        else:
            st.info("Gambar confusion matrix belum tersedia.")

    
    with cm2:
        m = load_metrics_json_variant("efficientnetb0", variant)
        st.caption(DISPLAY_NAME["efficientnetb0"])
        if variant == "dedup":
            cm_path = os.path.join(LAPORAN_DIR, "efficientnetb0_kfold_confusion_matrix.png")
            cmn_path = os.path.join(LAPORAN_DIR, "efficientnetb0_kfold_confusion_matrix_normalized.png")
            shown = False
            if os.path.exists(cm_path):
                st.image(cm_path, caption="Confusion Matrix (K-Fold, absolut)", use_column_width=True)
                shown = True
            if os.path.exists(cmn_path):
                st.image(cmn_path, caption="Confusion Matrix (K-Fold, normalized)", use_column_width=True)
                shown = True
            if not shown:
                st.info("Gambar confusion matrix K-Fold belum tersedia. Jalankan kfold_cv_pepaya.py.")
        elif m and m.get("confusion_matrix_png") and os.path.exists(m["confusion_matrix_png"]):
            st.image(m["confusion_matrix_png"], use_column_width=True)
        else:
            st.info("Gambar confusion matrix belum tersedia.")

    # Tentang sistem
    st.subheader("Tentang Sistem Ini")
    st.write("Antarmuka ini dirancang ringkas, informatif, dan siap digunakan untuk evaluasi akademis maupun praktis.")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown("""
        <div style='border:1.5px solid #E2E8F0;border-radius:12px;padding:14px;'>
          <div style='font-weight:800;margin-bottom:6px;'>Akurasi Teruji</div>
          <div>Evaluasi pada test set bersih dengan macroâ€‘F1 dan confusion matrix.</div>
        </div>
        """, unsafe_allow_html=True)
    with f2:
        st.markdown("""
        <div style='border:1.5px solid #E2E8F0;border-radius:12px;padding:14px;'>
          <div style='font-weight:800;margin-bottom:6px;'>Proses Cepat</div>
          <div>Inferensi ringan berkat arsitektur MobileNetV2 dan EfficientNet-B0.</div>
        </div>
        """, unsafe_allow_html=True)
    with f3:
        st.markdown("""
        <div style='border:1.5px solid #E2E8F0;border-radius:12px;padding:14px;'>
          <div style='font-weight:800;margin-bottom:6px;'>Mudah Digunakan</div>
          <div>Antarmuka intuitif, ramah pengguna umum maupun penyaji akademis.</div>
        </div>
        """, unsafe_allow_html=True)

    # Teknologi Model
    st.subheader("Teknologi Model")
    tm1, tm2 = st.columns(2)
    model_m = load_model_cached("mobilenetv2")
    model_e = load_model_cached("efficientnetb0")
    met_m = load_metrics_json_variant("mobilenetv2", variant)
    met_e = load_metrics_json_variant("efficientnetb0", variant)

    def tech_card(title, model, met):
        params = f"{model.count_params():,}" if model is not None else "-"
        size = f"{met.get('model_size_mb', '-'):.2f} MB" if met.get('model_size_mb') is not None else "-"
        tavg = f"{met.get('inference_avg_sec', '-'):.4f} dtk" if met.get('inference_avg_sec') is not None else "-"
        acc = f"{met.get('accuracy')*100:.2f}%" if isinstance(met.get('accuracy'), (int, float)) else "-"
        st.markdown(
            f"""
            <div style='border:1.5px solid #E2E8F0;border-radius:12px;padding:14px;'>
              <div style='font-weight:800;font-size:18px;margin-bottom:8px;'>{title}</div>
              <div style='display:grid;grid-template-columns:180px 1fr;gap:6px;'>
                <div><b>Input</b></div><div>224Ã—224Ã—3</div>
                <div><b>Backbone</b></div><div>{title}</div>
                <div><b>Pooling</b></div><div>Global Average Pooling</div>
                <div><b>Klasifikasi</b></div><div>Dense + Softmax</div>
                <div><b>Perkiraan Parameter</b></div><div>{params}</div>
                <div><b>Akurasi Global</b></div><div>{acc}</div>
                <div><b>Waktu Inferensi</b></div><div>{tavg}</div>
                <div><b>Ukuran Model</b></div><div>{size}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tm1:
        tech_card("MobileNetV2", model_m, met_m)
    with tm2:
        tech_card("EfficientNet-B0", model_e, met_e)

    # Grafik Pelatihan
    st.subheader("Grafik Pelatihan")

    def load_history_variant(name: str, variant: str):
        suffix = "" if variant == "dedup" else "_non_dedup"
        p = os.path.join(MODELS_DIR, f"{name}_history{suffix}.json")
        if not os.path.exists(p):
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                h = json.load(f)
            epochs = max(len(h.get("accuracy", [])), len(h.get("loss", [])))
            if epochs == 0:
                return None
            df = pd.DataFrame({
                "epoch": list(range(1, epochs + 1)),
                "accuracy": h.get("accuracy", [])[:epochs],
                "val_accuracy": h.get("val_accuracy", [])[:epochs],
                "loss": h.get("loss", [])[:epochs],
                "val_loss": h.get("val_loss", [])[:epochs],
            })
            return df
        except Exception:
            return None

    h_m = load_history_variant("mobilenetv2", variant)
    h_e = load_history_variant("efficientnetb0", variant)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**MobileNetV2 - Akurasi**")
        if h_m is not None and not h_m.empty:
            st.line_chart(h_m.set_index("epoch")[ ["accuracy", "val_accuracy"] ])
        else:
            st.info("History tidak tersedia.")
        st.markdown("**MobileNetV2 - Loss**")
        if h_m is not None and not h_m.empty:
            st.line_chart(h_m.set_index("epoch")[ ["loss", "val_loss"] ])
        else:
            st.info("History tidak tersedia.")
    with c2:
        st.markdown("**EfficientNet-B0 - Akurasi**")
        if h_e is not None and not h_e.empty:
            st.line_chart(h_e.set_index("epoch")[ ["accuracy", "val_accuracy"] ])
        else:
            st.info("History tidak tersedia.")
        st.markdown("**EfficientNet-B0 - Loss**")
        if h_e is not None and not h_e.empty:
            st.line_chart(h_e.set_index("epoch")[ ["loss", "val_loss"] ])
        else:
            st.info("History tidak tersedia.")

    st.subheader("Catatan Metodologi")
    st.write(
        "- Dataset Kaggle: 3 kelas (mature, partiallymature, unmature).\n"
        "- Deduplikasi SHA-256, split 60/20/20 pada level konten unik.\n"
        "- Audit menjamin tidak ada intersection hash antar train/val/test.\n"
        "- Metrik hanya dari test set bersih."
    )

with tab2:
    st.subheader("Uji Gambar (Upload)")
    st.info("Gunakan gambar pepaya dari domain yang mirip dataset. Prediksi di luar ruang lingkup data latih dapat tidak akurat.")
    file = st.file_uploader("Unggah gambar (jpg/jpeg/png)", type=["jpg", "jpeg", "png"])
    if file is not None:
        img = Image.open(file)
        x = preprocess_image(img)
        model_m = load_model_cached("mobilenetv2")
        model_e = load_model_cached("efficientnetb0")
        preds = predict_models(x, {"mobilenetv2": model_m, "efficientnetb0": model_e})

        # Status + tabel ringkasan
        rows = []
        for key in ("mobilenetv2", "efficientnetb0"):
            if key in preds:
                rows.append({
                    "Nama Model": DISPLAY_NAME[key],
                    "Prediksi": INDO_LABEL[preds[key]["label"]],
                    "Confidence (%)": f"{preds[key]['confidence']*100:.2f}",
                })
        if rows:
            best = max(rows, key=lambda r: float(r["Confidence (%)"]))
            st.markdown(
                f"""
                <div style='background:#F0FDF4;border:1.5px solid #BBF7D0;border-radius:10px;padding:14px;margin:6px 0;'>
                  <b>Status: Analisis Selesai</b><br/>
                  Untuk citra ini, model yang paling optimal adalah <b>{best['Nama Model']}</b> dengan prediksi: <b>{best['Prediksi']}</b> ({best['Confidence (%)']}%).
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

                # Probabilitas dan Grad-CAM berdampingan
        c1, c2 = st.columns(2)
        if "mobilenetv2" in preds and model_m is not None:
            with c1:
                st.markdown("**MobileNetV2 - Probabilitas**")
                probs = np.array(preds["mobilenetv2"]["probs"])
                st.bar_chart({"Kelas": CLASS_NAMES, "Probabilitas": probs}, x="Kelas", y="Probabilitas")
                try:
                    heatmap = make_gradcam_heatmap(x, model_m)
                    overlay = overlay_heatmap(np.array(img.convert("RGB")), heatmap, alpha=0.45)
                    st.image(overlay, caption="Peta Grad-CAM MobileNetV2", use_column_width=True)
                except Exception as e:
                    st.info(f"Grad-CAM MobileNetV2 tidak tersedia. ({e})")
        if "efficientnetb0" in preds and model_e is not None:
            with c2:
                st.markdown("**EfficientNet-B0 - Probabilitas**")
                probs = np.array(preds["efficientnetb0"]["probs"])
                st.bar_chart({"Kelas": CLASS_NAMES, "Probabilitas": probs}, x="Kelas", y="Probabilitas")
                try:
                    heatmap = make_gradcam_heatmap(x, model_e)
                    overlay = overlay_heatmap(np.array(img.convert("RGB")), heatmap, alpha=0.45)
                    st.image(overlay, caption="Peta Grad-CAM EfficientNet-B0", use_column_width=True)
                except Exception as e:
                    st.info(f"Grad-CAM EfficientNet-B0 tidak tersedia. ({e})")# Footer profesional
st.markdown(
    """
    <div style='margin-top:28px;padding:12px;text-align:center;background:#F8FAFC;border-top:2px solid #E2E8F0;color:#334155;'>
      &copy; 2026 Wils Hosea &middot; Tugas Akhir Teknik Informatika &middot; Institut Teknologi dan Bisnis Asia Malang
    </div>
    """,
    unsafe_allow_html=True,
)






