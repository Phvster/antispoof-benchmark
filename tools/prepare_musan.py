"""Gộp MUSAN (noise + music) thành kho nhiễu cho augment A1 — chạy MỘT LẦN (CPU), vd trong kaggle/prepare_musan.ipynb.

Đầu vào: thư mục MUSAN gốc (musan/noise/..., musan/music/..., musan/speech/... — speech bị BỎ, xem common/augment.py).
Đầu ra (--out_dir):
  musan_split.csv                         rel_path,category,split,n_samples — danh sách chia, CHÉP VÀO protocols/
  musan_train.npy   musan_train_index.csv     80 %: int16 1-D nối liền + rel_path,category,offset,length
  musan_heldout.npy musan_heldout_index.csv   20 %: để dành cho bộ CHẤM có nhiễu sau này, không bao giờ dùng để train

Chia theo hash: md5(rel_path) -> số trong [0, 1); < --heldout_frac là heldout. Không phụ thuộc thứ tự duyệt thư mục
hay máy chạy. Nếu --split_list đã có (protocols/musan_split.csv) thì dùng đúng danh sách đó và báo lỗi nếu tập file
khác -> A và B luôn dùng cùng một cách chia.

Chỉ nhận wav 16 kHz mono (MUSAN gốc đúng như vậy); khác thì báo lỗi, KHÔNG resample. Giá trị int16 giữ nguyên.

Ví dụ:
  python -m tools.prepare_musan --musan_dir /kaggle/input/<musan>/musan --out_dir /kaggle/working/musan_npy \
      --split_list protocols/musan_split.csv
"""
from __future__ import annotations

import argparse
import hashlib
import os

import numpy as np
import pandas as pd
import soundfile as sf

from common.audio import SAMPLE_RATE
from common.data import md5sum

CATEGORIES = ("noise", "music")  # speech bị loại: giọng người thật trộn vào mẫu giả làm mờ nhãn
SPLITS = ("train", "heldout")
HELDOUT_FRAC = 0.2
AUDIO_EXT = (".wav", ".flac")


def hash_split(rel_path: str, heldout_frac: float = HELDOUT_FRAC) -> str:
    u = int(hashlib.md5(rel_path.encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32
    return "heldout" if u < heldout_frac else "train"


def scan(musan_dir: str) -> pd.DataFrame:
    """Liệt kê file audio của noise/ và music/: rel_path (dấu '/'), category, n_samples."""
    rows = []
    for cat in CATEGORIES:
        root = os.path.join(musan_dir, cat)
        if not os.path.isdir(root):
            raise FileNotFoundError(f"thiếu {root} (cần thư mục MUSAN gốc có noise/ và music/)")
        for d, subs, files in os.walk(root):
            subs.sort()
            for f in sorted(files):
                if not f.lower().endswith(AUDIO_EXT):
                    continue
                path = os.path.join(d, f)
                info = sf.info(path)
                if info.samplerate != SAMPLE_RATE or info.channels != 1:
                    raise ValueError(f"{path}: cần {SAMPLE_RATE} Hz mono, có {info.samplerate} Hz, {info.channels} kênh")
                rel = os.path.relpath(path, musan_dir).replace(os.sep, "/")
                rows.append({"rel_path": rel, "category": cat, "n_samples": int(info.frames)})
    if not rows:
        raise ValueError(f"{musan_dir}: không thấy file audio nào trong {CATEGORIES}")
    return pd.DataFrame(rows).sort_values("rel_path", ignore_index=True)


def make_split(found: pd.DataFrame, split_list: str | None, heldout_frac: float) -> pd.DataFrame:
    if split_list and os.path.exists(split_list):
        ref = pd.read_csv(split_list, keep_default_na=False)
        if set(ref["rel_path"]) != set(found["rel_path"]):
            miss = sorted(set(ref["rel_path"]) - set(found["rel_path"]))[:5]
            extra = sorted(set(found["rel_path"]) - set(ref["rel_path"]))[:5]
            raise ValueError(f"tập file MUSAN khác {split_list}: thiếu {miss}..., thừa {extra}...")
        df = found.merge(ref[["rel_path", "split", "n_samples"]], on="rel_path", suffixes=("", "_ref"))
        diff = df[df["n_samples"] != df["n_samples_ref"]]
        if len(diff):
            raise ValueError(f"độ dài file MUSAN khác {split_list} (bản MUSAN khác?), vd {diff['rel_path'].iloc[0]}")
        print(f"dùng danh sách chia có sẵn {split_list} (md5 {md5sum(split_list)})")
    else:
        df = found.copy()
        df["split"] = [hash_split(r, heldout_frac) for r in df["rel_path"]]
        print(f"chia theo hash md5(rel_path), heldout_frac = {heldout_frac}")
    if not set(df["split"]) <= set(SPLITS):
        raise ValueError(f"split phải thuộc {SPLITS}")
    return df[["rel_path", "category", "split", "n_samples"]].sort_values("rel_path", ignore_index=True)


def write_pool(musan_dir: str, df: pd.DataFrame, out_dir: str, split: str) -> tuple[str, str]:
    """Nối các file của `split` thành một .npy int16 (ghi qua memmap, không giữ cả kho trong RAM)."""
    part = df[df["split"] == split].reset_index(drop=True)
    offsets = np.concatenate([[0], np.cumsum(part["n_samples"].to_numpy(np.int64))[:-1]]) if len(part) else []
    total = int(part["n_samples"].sum())
    npy = os.path.join(out_dir, f"musan_{split}.npy")
    arr = np.lib.format.open_memmap(npy + ".tmp.npy", mode="w+", dtype=np.int16, shape=(max(total, 1),))
    for (rel, n), o in zip(part[["rel_path", "n_samples"]].itertuples(index=False), offsets):
        x, sr = sf.read(os.path.join(musan_dir, rel), dtype="int16")
        if x.ndim != 1 or len(x) != n or sr != SAMPLE_RATE:
            raise ValueError(f"{rel}: đọc được {x.shape} @ {sr} Hz, kỳ vọng {n} mẫu mono {SAMPLE_RATE} Hz")
        arr[o:o + n] = x
    arr.flush()
    del arr
    os.replace(npy + ".tmp.npy", npy)
    index = os.path.join(out_dir, f"musan_{split}_index.csv")
    pd.DataFrame({"rel_path": part["rel_path"], "category": part["category"],
                  "offset": np.asarray(offsets, dtype=np.int64), "length": part["n_samples"]}).to_csv(
        index, index=False, lineterminator="\n")
    hours = total / SAMPLE_RATE / 3600
    by_cat = part.groupby("category")["n_samples"].agg(["count", "sum"])
    print(f"[{split}] {len(part)} file, {hours:.2f} giờ, {total * 2 / 2**30:.2f} GB -> {npy}")
    for cat, r in by_cat.iterrows():
        print(f"    {cat}: {r['count']} file, {r['sum'] / SAMPLE_RATE / 3600:.2f} giờ")
    return npy, index


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Gộp MUSAN noise + music thành kho .npy cho augment A1")
    ap.add_argument("--musan_dir", required=True, help="thư mục MUSAN gốc (có noise/, music/)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split_list", default=None,
                    help="protocols/musan_split.csv; có thì dùng đúng danh sách đó, chưa có thì chia theo hash")
    ap.add_argument("--heldout_frac", type=float, default=HELDOUT_FRAC)
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    df = make_split(scan(args.musan_dir), args.split_list, args.heldout_frac)
    split_csv = os.path.join(args.out_dir, "musan_split.csv")
    df.to_csv(split_csv, index=False, lineterminator="\n")
    for s in SPLITS:
        npy, index = write_pool(args.musan_dir, df, args.out_dir, s)
        print(f"    md5 {os.path.basename(index)}: {md5sum(index)}")
    print(f"md5 musan_split.csv: {md5sum(split_csv)}  (chép file này vào protocols/ và ghi md5 vào protocols/README.md)")


if __name__ == "__main__":
    main()
