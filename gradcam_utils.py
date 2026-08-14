import tensorflow as tf
import numpy as np


def find_last_conv_layer(model):
    """
    Mencari layer terakhir yang menghasilkan feature map 4D (H, W, C) pada jalur utama.
    """
    for l in reversed(model.layers):
        try:
            out = l.output
            if hasattr(out, "shape") and len(out.shape) == 4:
                return l
        except Exception:
            continue
    raise ValueError("Tidak ditemukan layer feature map 4D untuk Grad-CAM.")


def find_cam_target_tensor(model):
    """Mengambil tensor fitur 4D yang menjadi input GlobalAveragePooling2D (GAP)."""
    from tensorflow.keras.layers import GlobalAveragePooling2D

    for l in model.layers:
        try:
            if isinstance(l, GlobalAveragePooling2D):
                t = l.input
                if hasattr(t, "shape") and len(t.shape) == 4:
                    return t
        except Exception:
            continue
    # Fallback ke last conv layer
    return find_last_conv_layer(model).output


def make_gradcam_heatmap(img_array, model, last_conv_layer_name=None):
    """
    Grad-CAM yang tahan terhadap pola umum: preprocess → base_model → GAP → Dense.
    Mencoba dua strategi sumber fitur: (1) input ke GAP, (2) layer 4D terakhir.
    """
    img_array = tf.cast(img_array, tf.float32)

    def compute(conv_tensor):
        grad_model = tf.keras.models.Model(inputs=model.input, outputs=[conv_tensor, model.output])
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array, training=False)
            try:
                tape.watch(conv_outputs)
            except Exception:
                pass
            pred_index = tf.argmax(predictions[0])
            loss = predictions[:, pred_index]
        grads = tape.gradient(loss, conv_outputs)
        return grads, conv_outputs

    grads = None
    conv_outputs = None

    # Strategy 1: tensor input ke GAP (atau layer yang diminta user)
    try:
        conv_tensor = (
            model.get_layer(last_conv_layer_name).output
            if last_conv_layer_name is not None
            else find_cam_target_tensor(model)
        )
        grads, conv_outputs = compute(conv_tensor)
    except Exception:
        grads = None

    # Strategy 2: last 4D layer
    if grads is None:
        conv_tensor = find_last_conv_layer(model).output
        grads, conv_outputs = compute(conv_tensor)
        if grads is None:
            raise RuntimeError("Grad-CAM gagal: gradien None di kedua strategi.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0].numpy()
    pooled_grads = pooled_grads.numpy()

    for i in range(pooled_grads.shape[0]):
        conv_outputs[:, :, i] *= pooled_grads[i]

    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap /= (heatmap.max() + 1e-8)
    return heatmap


def overlay_heatmap(orig_img, heatmap, alpha=0.45):
    """
    Menimpa (overlay) heatmap ke citra asli tanpa ketergantungan OpenCV.
    Menggunakan PIL dan colormap dari matplotlib untuk menjaga kompatibilitas.
    """
    from PIL import Image
    import matplotlib.cm as cm

    h, w = orig_img.shape[:2]
    # Resize heatmap via PIL
    heat_img = Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h), resample=Image.BILINEAR)
    heat_arr = np.asarray(heat_img) / 255.0
    # Apply colormap (JET)
    jet = cm.get_cmap('jet')
    heat_rgba = (jet(heat_arr) * 255).astype(np.uint8)  # (H,W,4)
    heat_rgb = heat_rgba[..., :3]
    # Blend: alpha * heat + (1-alpha) * orig
    overlay = (alpha * heat_rgb + (1 - alpha) * orig_img).astype(np.uint8)
    return overlay
