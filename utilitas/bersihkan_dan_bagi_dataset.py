import os
import csv
import json
import shutil
import hashlib
import random
from pathlib import Path
from typing import Dict, List, Tuple


SOURCE_DIR = Path("dataset_pepaya")
TARGET_DIR = Path("dataset_pepaya_bersih")
LAPORAN_DIR = Path("laporan")
UTIL_DIR = Path("utilitas")

CLASSES = ["mature", "partiallymature", "unmature"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".JPG", ".JPEG", ".PNG"}

# Target rasio pembagian train/val/test
RATIOS = (0.6, 0.2, 0.2)
SEED = 42


def is_image(p: Path) -> bool:
    return p.suffix in IMG_EXTS


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_source() -> List[Dict]:
    rows = []
    for c in CLASSES:
        cdir = SOURCE_DIR / c
        if not cdir.exists():
            continue
        for root, _, files in os.walk(cdir):
            for fname in files:
                p = Path(root) / fname
                if not is_image(p):
                    continue
                try:
                    h = sha256_file(p)
                except Exception:
                    continue
                rows.append({"path_in": str(p), "class": c, "sha256": h})
    return rows


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def dedup_by_hash(rows: List[Dict]) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Dict[str, int]]]:
    """
    Return:
      rep_map[class][hash] = representative_path
      stats[class] = {total, unique, dup_within}
    """
    rep_map: Dict[str, Dict[str, str]] = {c: {} for c in CLASSES}
    per_class_counts: Dict[str, Dict[str, int]] = {c: {"total": 0, "unique": 0, "dup_within": 0} for c in CLASSES}
    for r in rows:
        c = r["class"]
        per_class_counts[c]["total"] += 1
        h = r["sha256"]
        if h not in rep_map[c]:
            rep_map[c][h] = r["path_in"]
            per_class_counts[c]["unique"] += 1
        else:
            per_class_counts[c]["dup_within"] += 1
    return rep_map, per_class_counts


def stratified_group_split(rep_map: Dict[str, Dict[str, str]]) -> Dict[str, List[Tuple[str, str]]]:
    """
    Split di level group=hash per kelas. Kembalikan mapping split -> list of (class, hash).
    """
    rng = random.Random(SEED)
    assign: Dict[str, List[Tuple[str, str]]] = {"train": [], "val": [], "test": []}

    for c in CLASSES:
        hashes = list(rep_map[c].keys())
        rng.shuffle(hashes)
        n = len(hashes)
        n_train = int(round(RATIOS[0] * n))
        n_val = int(round(RATIOS[1] * n))
        # Pastikan total pas (toleransi ±1 via sisa ke test)
        used = n_train + n_val
        if used > n:
            # fallback konservatif
            n_train = int(RATIOS[0] * n)
            n_val = int(RATIOS[1] * n)
            used = n_train + n_val
        n_test = max(n - used, 0)

        # Redistribusi kecil untuk memastikan tidak ada nilai negatif
        if n_train < 0 or n_val < 0 or n_test < 0:
            n_train = int(RATIOS[0] * n)
            n_val = int(RATIOS[1] * n)
            n_test = n - (n_train + n_val)

        train_hashes = hashes[:n_train]
        val_hashes = hashes[n_train:n_train + n_val]
        test_hashes = hashes[n_train + n_val:]

        for h in train_hashes:
            assign["train"].append((c, h))
        for h in val_hashes:
            assign["val"].append((c, h))
        for h in test_hashes:
            assign["test"].append((c, h))

    return assign


def ensure_clean_target():
    if TARGET_DIR.exists():
        shutil.rmtree(TARGET_DIR)
    for split in ("train", "val", "test"):
        for c in CLASSES:
            (TARGET_DIR / split / c).mkdir(parents=True, exist_ok=True)
    LAPORAN_DIR.mkdir(parents=True, exist_ok=True)
    UTIL_DIR.mkdir(parents=True, exist_ok=True)


def copy_representatives(assign: Dict[str, List[Tuple[str, str]]], rep_map: Dict[str, Dict[str, str]]) -> List[Dict]:
    out_rows: List[Dict] = []
    for split, items in assign.items():
        for c, h in items:
            src = Path(rep_map[c][h])
            dst = TARGET_DIR / split / c / src.name
            shutil.copy2(src, dst)
            out_rows.append({
                "path_out": str(dst),
                "class": c,
                "sha256": h,
                "split": split,
            })
    return out_rows


def audit_and_write_reports(source_rows: List[Dict], rep_map: Dict[str, Dict[str, str]], split_rows: List[Dict]):
    # Ringkasan dataset sumber dan unik
    total_files = len(source_rows)
    uniq_per_class = {c: len(rep_map[c]) for c in CLASSES}
    total_unique = sum(uniq_per_class.values())
    ringkasan = {
        "source_total_files": total_files,
        "unique_total": total_unique,
        "unique_per_class": uniq_per_class,
    }
    with open(LAPORAN_DIR / "ringkasan_dataset.json", "w", encoding="utf-8") as f:
        json.dump(ringkasan, f, indent=2, ensure_ascii=False)

    # Audit split: hitung unique hash per split dan cek intersection
    per_split_hashes: Dict[str, Dict[str, set]] = {s: {c: set() for c in CLASSES} for s in ("train", "val", "test")}
    for r in split_rows:
        per_split_hashes[r["split"]][r["class"]].add(r["sha256"])

    def union_split(s: str) -> set:
        u = set()
        for c in CLASSES:
            u |= per_split_hashes[s][c]
        return u

    u_train = union_split("train")
    u_val = union_split("val")
    u_test = union_split("test")

    inter_tv = list(u_train & u_val)
    inter_tt = list(u_train & u_test)
    inter_vt = list(u_val & u_test)

    audit = {
        "split_unique_counts": {
            "train": sum(len(per_split_hashes["train"][c]) for c in CLASSES),
            "val": sum(len(per_split_hashes["val"][c]) for c in CLASSES),
            "test": sum(len(per_split_hashes["test"][c]) for c in CLASSES),
        },
        "per_class": {
            s: {c: len(per_split_hashes[s][c]) for c in CLASSES} for s in ("train", "val", "test")
        },
        "intersections": {
            "train_val": len(inter_tv),
            "train_test": len(inter_tt),
            "val_test": len(inter_vt),
        },
    }
    with open(LAPORAN_DIR / "audit_split.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    # Guard rails
    if inter_tv or inter_tt or inter_vt:
        raise SystemExit(
            f"ERROR: Ditemukan kebocoran antar-split (train_val={len(inter_tv)}, train_test={len(inter_tt)}, val_test={len(inter_vt)}). Proses dihentikan."
        )


def main():
    print("Memindai dataset_pepaya dan menghitung SHA-256...")
    source_rows = scan_source()
    if not source_rows:
        raise SystemExit("Tidak ditemukan file gambar pada dataset_pepaya.")

    # Tulis manifest sumber
    write_csv(UTIL_DIR / "manifest_sumber.csv", source_rows, ["path_in", "class", "sha256"])

    # Dedup per kelas
    rep_map, per_class_stats = dedup_by_hash(source_rows)

    total_unique = sum(len(rep_map[c]) for c in CLASSES)
    print(f"Total unik: {total_unique} (per kelas: " + ", ".join(f"{c}={len(rep_map[c])}" for c in CLASSES) + ")")

    # Siapkan target
    ensure_clean_target()

    # Split group-wise
    assign = stratified_group_split(rep_map)

    # Copy representative files
    split_rows = copy_representatives(assign, rep_map)

    # Manifest split
    write_csv(UTIL_DIR / "manifest_split.csv", split_rows, ["path_out", "class", "sha256", "split"])

    # Laporan + guard rails
    audit_and_write_reports(source_rows, rep_map, split_rows)

    print("Selesai. Dataset bersih tersedia di 'dataset_pepaya_bersih/'.")
    print("Laporan tersimpan di folder 'laporan/'.")


if __name__ == "__main__":
    random.seed(SEED)
    main()
