import csv
import hashlib
from pathlib import Path

ROOT = Path("dataset_pepaya_bersih/test")
OUT = Path("utilitas/daftar_uji.csv")
CLASSES = ["mature", "partiallymature", "unmature"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".JPG", ".JPEG", ".PNG"}


def is_image(p: Path) -> bool:
    # Filter hanya berkas gambar dengan ekstensi yang didukung
    return p.suffix in IMG_EXTS


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in CLASSES:
        cdir = ROOT / c
        if not cdir.exists():
            continue
        for p in cdir.glob("**/*"):
            if p.is_file() and is_image(p):
                try:
                    h = sha256_file(p)
                except Exception:
                    continue
                rows.append({"path": str(p), "class": c, "sha256": h})

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "sha256"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Daftar uji ditulis ke {OUT} ({len(rows)} baris)")


if __name__ == "__main__":
    main()
