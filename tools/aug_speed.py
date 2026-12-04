"""Đo augment A1 trên audio thật: tốc độ từng bước (ms/mẫu, 1 nhân CPU) và bitrate Opus thật.

Trả lời hai câu hỏi trước khi train A1 trên Kaggle (4 nhân CPU cho cả 2 seed):
1. Bitrate Opus đo được (kích thước OGG / thời lượng) có nằm đúng khoảng 8–32 kbps không.
2. Mỗi mẫu tốn bao nhiêu ms CPU -> cần bao nhiêu worker để GPU không phải chờ dữ liệu.
Có --opus_bank_dir: đo thêm ms/mẫu của cả Dataset.__getitem__ (đọc file + cắt + augment) cho A0 / A1 / A1b —
đây là con số quyết định GPU có phải chờ hay không.

Ví dụ (Kaggle, sau khi chép dữ liệu):
  python -m tools.aug_speed --protocol <PROTO>/asvspoof2019_la_train.csv --audio_dir /tmp/la_npy/train --ext .npy \
      --musan_dir /tmp/musan_npy --n 200 --target_sps 165 --opus_bank_dir /kaggle/input/<opus-bank>
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from common.audio import NB_SAMP, SAMPLE_RATE, load_audio, pad_random
from common.augment import (AUG_CONFIGS, Augment, MusanPool, mix_snr, opus_codec, peak_guard,
                            rawboost_ssi)
from common.data import AntiSpoofDataset, read_protocol

KBPS_GRID = (8, 12, 16, 20, 24, 28, 32)


def load_crops(protocol: str, audio_dir: str, ext: str, n: int, seed: int = 0) -> list[np.ndarray]:
    df = read_protocol(protocol)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(n, len(df)), replace=False)
    return [pad_random(load_audio(os.path.join(audio_dir, df["file_id"].iloc[i] + ext)), NB_SAMP, rng)
            for i in idx]


def timed(fn, xs) -> float:
    t = time.perf_counter()
    for x in xs:
        fn(x)
    return (time.perf_counter() - t) / len(xs) * 1000


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Đo tốc độ augment A1 + bitrate Opus thật")
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--ext", default=".flac")
    ap.add_argument("--musan_dir", default=None, help="bỏ trống thì không đo MUSAN và chuỗi A1 đầy đủ")
    ap.add_argument("--n", type=int, default=100, help="số đoạn 4 s lấy ngẫu nhiên từ protocol")
    ap.add_argument("--target_sps", type=float, default=165.0,
                    help="mẫu/s GPU cần nạp (RawNet2 trên T4 ~160–175; AASIST-L ~17)")
    ap.add_argument("--opus_bank_dir", default=None, help="có thì đo thêm A1b (cần cả --musan_dir)")
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args(argv)

    cfg = AUG_CONFIGS["A1"]
    xs = load_crops(args.protocol, args.audio_dir, args.ext, args.n)
    print(f"{len(xs)} đoạn x {NB_SAMP} mẫu ({NB_SAMP / SAMPLE_RATE:.2f} s)")
    res: dict = {"n": len(xs), "ms_per_sample": {}, "opus_kbps_measured": {}}

    # ---- bitrate Opus thật: tổng byte OGG * 8 / tổng thời lượng
    dur = len(xs) * NB_SAMP / SAMPLE_RATE
    print("Opus: bitrate danh định -> đo được (gồm vỏ OGG)")
    for k in KBPS_GRID:
        nbytes = sum(opus_codec(x, k)[1] for x in xs)
        res["opus_kbps_measured"][k] = round(nbytes * 8 / dur / 1000, 2)
        print(f"  {k:>3} kbps -> {res['opus_kbps_measured'][k]:6.2f} kbps")

    # ---- tốc độ từng bước (1 tiến trình = 1 nhân)
    rng = np.random.default_rng(1)
    ms = res["ms_per_sample"]
    ms["rawboost"] = timed(lambda x: rawboost_ssi(x.astype(np.float64), rng, **cfg["rawboost"]), xs)
    ms["opus"] = timed(lambda x: opus_codec(x, float(rng.uniform(*cfg["opus"]["kbps"]))), xs)
    if args.musan_dir:
        pool = MusanPool(args.musan_dir, cfg["musan"]["split"], cfg["musan"]["categories"])
        ms["musan"] = timed(lambda x: peak_guard(mix_snr(x, pool.sample(rng, NB_SAMP),
                                                         float(rng.uniform(*cfg["musan"]["snr_db"])))), xs)
        aug = Augment("A1", args.musan_dir)
        ms["A1_chain"] = timed(lambda x: aug(x, rng), xs)
    else:
        print("(không có --musan_dir: bỏ qua MUSAN và chuỗi A1 đầy đủ)")
    # Ước lượng chuỗi A1 trung bình: mỗi bước áp với p
    exp = sum(cfg["p"][s] * ms[s] for s in cfg["order"] if s in ms)
    res["A1_expected_ms"] = exp
    print("ms / mẫu trên 1 nhân CPU (chưa gồm đọc file):")
    for k, v in ms.items():
        print(f"  {k:9s} {v:7.1f}")
    print(f"  kỳ vọng A1 (p = {cfg['p']}): {exp:.1f} ms/mẫu"
          + ("" if "musan" in ms else " (thiếu MUSAN)"))
    per_chain = ms.get("A1_chain", exp)
    cores = args.target_sps * per_chain / 1000
    res["cores_needed_for_target"] = cores
    print(f"Để nạp {args.target_sps:.0f} mẫu/s cần ~{cores:.1f} nhân CPU chỉ cho augment "
          f"(Kaggle: 4 nhân cho cả 2 seed chạy song song).")
    # ---- ms/mẫu của cả Dataset.__getitem__ (đọc file + cắt + augment), 1 tiến trình
    df = read_protocol(args.protocol)
    sel = np.random.default_rng(2).choice(len(df), size=min(args.n, len(df)), replace=False)
    augs = {"A0": None}
    if args.musan_dir:
        augs["A1"] = Augment("A1", args.musan_dir)
        if args.opus_bank_dir:
            augs["A1b"] = Augment("A1b", args.musan_dir, args.opus_bank_dir)
    res["getitem_ms"] = {}
    print("Dataset.__getitem__ ms / mẫu trên 1 nhân CPU (gồm đọc file):")
    for name, aug in augs.items():
        ds = AntiSpoofDataset(df, args.audio_dir, args.ext, mode="train", seed=0, augment=aug)
        ds[int(sel[0])]  # mở memmap / file kho trước khi bấm giờ
        t = time.perf_counter()
        for i in sel:
            ds[int(i)]
        v = (time.perf_counter() - t) / len(sel) * 1000
        res["getitem_ms"][name] = v
        print(f"  {name:4s} {v:7.1f}  -> cần ~{args.target_sps * v / 1000:.1f} nhân cho {args.target_sps:.0f} mẫu/s")
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    return res


if __name__ == "__main__":
    main()
