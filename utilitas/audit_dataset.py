import os
import json
import hashlib
from pathlib import Path
from typing import Dict, Set


ROOT = Path("dataset_pepaya_bersih")
LAPORAN_DIR = Path("laporan")
CLASSES = ["mature", "partiallymature", "unmature"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".JPG", ".JPEG", ".PNG"}


def is_image(p: Path) -> bool:
    # Hanya terima ekstensi gambar umum
    return p.suffix in IMG_EXTS


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_hashes(split: str) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {c: set() for c in CLASSES}
    base = ROOT / split
    if not base.exists():
        return out
    for c in CLASSES:
        cdir = base / c
        if not cdir.exists():
            continue
        for root, _, files in os.walk(cdir):
            for fname in files:
                p = Path(root) / fname
                if not is_image(p):
                    continue
                try:
                    out[c].add(sha256_file(p))
                except Exception:
                    pass
    return out


def main():
    # Kumpulkan hash per split
    train = collect_hashes("train")
    val = collect_hashes("val")
    test = collect_hashes("test")

    u_train = set().union(*train.values())
    u_val = set().union(*val.values())
    u_test = set().union(*test.values())

    inter_tv = len(u_train & u_val)
    inter_tt = len(u_train & u_test)
    inter_vt = len(u_val & u_test)

    audit = {
        "split_unique_counts": {
            "train": sum(len(train[c]) for c in CLASSES),
            "val": sum(len(val[c]) for c in CLASSES),
            "test": sum(len(test[c]) for c in CLASSES),
        },
        "per_class": {
            "train": {c: len(train[c]) for c in CLASSES},
            "val": {c: len(val[c]) for c in CLASSES},
            "test": {c: len(test[c]) for c in CLASSES},
        },
        "intersections": {
            "train_val": inter_tv,
            "train_test": inter_tt,
            "val_test": inter_vt,
        },
    }

    LAPORAN_DIR.mkdir(parents=True, exist_ok=True)
    with open(LAPORAN_DIR / "audit_split.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    if inter_tv or inter_tt or inter_vt:
        raise SystemExit(
            f"ERROR: Kebocoran antar-split terdeteksi (train_val={inter_tv}, train_test={inter_tt}, val_test={inter_vt})."
        )

    print("Audit lolos: tidak ada intersection hash antar split.")


if __name__ == "__main__":
    main()
