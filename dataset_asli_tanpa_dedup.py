"""
Pembagian stratified (tanpa dedup) untuk dataset pepaya.

Fitur utama:
- Tanpa hashing/deduplikasi.
- Validasi berkas gambar (lewati yang rusak/tidak terbaca).
- Resize ke 224×224 (RGB) saat disalin ke folder keluaran.
- Stratified split 60/20/20 memakai sklearn (random_state tetap).
- Struktur output kompatibel dengan train_pepaya.py dan evaluasi_model.py
  (struktur folder train/val/test dengan nama kelas tetap).
- Menyimpan ringkasan distribusi ke laporan/ringkasan_dataset_tanpa_dedup.json

Catatan:
- Normalisasi untuk MobileNet/EfficientNet dilakukan saat training oleh
  fungsi preprocess bawaan. Di sini gambar hanya disimpan sebagai RGB 8‑bit
  setelah di‑resize ke 224×224.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image
from sklearn.model_selection import train_test_split


# Kelas dataset (urut dan nama HARUS konsisten dengan proyek)
CLASS_NAMES: List[str] = ["mature", "partiallymature", "unmature"]
IMG_SIZE: Tuple[int, int] = (224, 224)


def is_image_file(p: Path) -> bool:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".JPG", ".JPEG", ".PNG"}
    return p.suffix in exts


def list_valid_images(input_dir: Path) -> List[Tuple[Path, str]]:
    """Kumpulkan daftar (path, label) hanya untuk gambar yang valid.

    Struktur input diharapkan: input_dir/<class>/**/*
    Hanya label dalam CLASS_NAMES yang dipakai.
    """
    pairs: List[Tuple[Path, str]] = []
    for cls in CLASS_NAMES:
        cdir = input_dir / cls
        if not cdir.exists():
            continue
        for p in cdir.rglob("*"):
            if not (p.is_file() and is_image_file(p)):
                continue
            # Validasi file gambar (skip yang korup)
            try:
                with Image.open(p) as im:
                    im.verify()
                # Re-open untuk memastikan bisa di-load setelah verify()
                with Image.open(p) as _:
                    _.load()
            except Exception:
                continue
            pairs.append((p, cls))
    return pairs


def stratified_split_no_dedup(
    pairs: Sequence[Tuple[Path, str]], seed: int = 42
) -> Dict[str, List[Tuple[Path, str]]]:
    """Bagi (path, label) menjadi train/val/test dengan stratifikasi label.

    Rasio: 60% train, 20% val, 20% test.
    Tidak ada group-by-hash; murni stratified per label.
    """
    if not pairs:
        return {"train": [], "val": [], "test": []}

    X = [p for p, _ in pairs]
    y = [lbl for _, lbl in pairs]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed
    )
    # Bagi sisa (40%) menjadi val (20%) dan test (20%)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    def pack(xs: Sequence[Path], ys: Sequence[str]) -> List[Tuple[Path, str]]:
        return list(zip(xs, ys))

    return {
        "train": pack(X_train, y_train),
        "val": pack(X_val, y_val),
        "test": pack(X_test, y_test),
    }


def build_directory_structure(output_dir: Path):
    """Buat direktori train/val/test beserta subfolder kelas."""
    for split in ("train", "val", "test"):
        for cls in CLASS_NAMES:
            (output_dir / split / cls).mkdir(parents=True, exist_ok=True)


def _save_resized_image(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        im = im.resize(IMG_SIZE, Image.BILINEAR)
        # Simpan dengan ekstensi asli jika memungkinkan; fallback ke .jpg
        ext = dst.suffix.lower()
        if ext in {".jpg", ".jpeg"}:
            im.save(dst, format="JPEG", quality=95, subsampling=0)
        elif ext == ".png":
            im.save(dst, format="PNG")
        else:
            # gunakan JPEG jika ekstensi kurang umum
            dst = dst.with_suffix(".jpg")
            im.save(dst, format="JPEG", quality=95, subsampling=0)
    return dst


def _copy_split_items(split_items: List[Tuple[Path, str]], out_split_dir: Path) -> Dict[str, int]:
    """Salin (resize) item ke folder out_split_dir/<class>/file, kembalikan hitungan per kelas."""
    counts: Dict[str, int] = {c: 0 for c in CLASS_NAMES}
    for src, cls in split_items:
        dst = out_split_dir / cls / src.name
        try:
            _save_resized_image(src, dst)
            counts[cls] += 1
        except Exception:
            # lewati file yang gagal diproses
            continue
    return counts


def generate_summary_report(
    total: int,
    train_counts: Dict[str, int],
    val_counts: Dict[str, int],
    test_counts: Dict[str, int],
    out_path: Path,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "total": int(total),
        "train": {k: int(v) for k, v in train_counts.items()},
        "val": {k: int(v) for k, v in val_counts.items()},
        "test": {k: int(v) for k, v in test_counts.items()},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="Stratified split tanpa dedup untuk dataset pepaya.")
    parser.add_argument("--input", required=True, help="Folder dataset sumber (berisi subfolder kelas). Contoh: dataset_asli")
    parser.add_argument(
        "--output",
        required=True,
        help=(
            "Folder keluaran untuk dataset split tanpa dedup. "
            "Struktur: <output>/(train|val|test)/(mature|partiallymature|unmature)"
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Random state untuk stratified split (default: 42)")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    laporan_path = Path("laporan") / "ringkasan_dataset_tanpa_dedup.json"

    if not input_dir.exists():
        raise SystemExit(f"Input folder tidak ditemukan: {input_dir}")

    print(f"Memindai dan memvalidasi gambar dari: {input_dir}")
    pairs = list_valid_images(input_dir)
    if not pairs:
        raise SystemExit("Tidak ditemukan gambar valid pada folder input.")
    total_valid = len(pairs)
    print(f"Total gambar valid: {total_valid}")

    print("Melakukan stratified split 60/20/20 (tanpa dedup)...")
    splits = stratified_split_no_dedup(pairs, seed=args.seed)

    print(f"Membangun struktur direktori keluaran di: {output_dir}")
    build_directory_structure(output_dir)

    print("Menyalin & resize gambar ke 224x224...")
    train_counts = _copy_split_items(splits["train"], output_dir / "train")
    val_counts = _copy_split_items(splits["val"], output_dir / "val")
    test_counts = _copy_split_items(splits["test"], output_dir / "test")

    print(f"Menulis ringkasan ke: {laporan_path}")
    generate_summary_report(total_valid, train_counts, val_counts, test_counts, laporan_path)

    print("Selesai. Dataset tanpa dedup tersedia di:", output_dir)
    print("Ringkasan distribusi tersimpan di:", laporan_path)


if __name__ == "__main__":
    main()
