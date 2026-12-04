"""Tạo tập CHẤM đã nén Opus từ một tập eval (vd ASVspoof 2019 LA eval) — đo đúng cái A1/A1b nhắm tới.

Hai điều kiện (--condition), mỗi điều kiện là một tên test riêng trong tên file điểm:
  opus        chỉ nén Opus ở bitrate CỐ ĐỊNH --kbps                     -> test "<base>opus<kbps>"
  noise_opus  MUSAN phần HELDOUT (không bao giờ dùng để train), SNR đều --snr_db, rồi Opus --kbps
              -> test "<base>noiseopus<kbps>"   (đúng đường đi thật: nhiễu vào micro rồi mới nén khi gọi)
Không RawBoost (nhiễu tổng hợp, không phải điều kiện cuộc gọi thật).

Tất định: rng mỗi file = default_rng([3, cond_id, md5(file_id)]) (cond_id: opus = 0, noise_opus = 1) -> không phụ thuộc
thứ tự, số tiến trình hay máy. Chạy lại được: file đã có thì chỉ đọc lại để tính md5.

Đầu ra (--out_dir):
  flac/<file_id>.flac   16 kHz mono PCM_16 (âm thanh sau giải nén Opus, lượng tử int16 = round(y * 32768)),
                        đọc thẳng bằng load_audio / AntiSpoofDataset như tập gốc (cùng protocol, cùng file_id, nhãn)
  manifest.csv          file_id, n_samples, snr_db, musan_rel_path, kbps, md5_pcm (md5 của mẫu int16)
  config.json           tham số + md5 protocol + md5 index MUSAN heldout + phiên bản libsndfile
md5 của manifest.csv là md5 của cả tập: ghi vào protocols/README.md.

Ví dụ (Kaggle CPU):
  python -m tools.make_opus_eval --protocol <PROTO>/asvspoof2019_la_eval.csv --audio_dir /tmp/la_npy/eval --ext .npy \
      --condition noise_opus --kbps 16 --musan_dir /tmp/musan_npy --out_dir /kaggle/working/la19evalnoiseopus16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf

from common.audio import SAMPLE_RATE, load_audio, pad_random
from common.augment import (SILENCE_RMS, MusanPool, file_hash, mix_snr, opus_decode, opus_encode,
                            peak_guard)
from common.data import md5sum, read_protocol

CONDITIONS = {"opus": 0, "noise_opus": 1}
SEED_TAG = 3
DEFAULT_SNR = (5.0, 20.0)  # cùng khoảng với MUSAN lúc train, nhưng nhiễu là phần heldout
MANIFEST_COLUMNS = ["file_id", "n_samples", "snr_db", "musan_rel_path", "kbps", "md5_pcm"]

_POOL: MusanPool | None = None


def test_name(base: str, condition: str, kbps: float) -> str:
    k = f"{kbps:g}".replace(".", "p")
    return f"{base}{'opus' if condition == 'opus' else 'noiseopus'}{k}"  # không có "_": tên file điểm tách 4 trường từ phải


def to_int16(y: np.ndarray) -> np.ndarray:
    """Nghịch đảo của load_audio (chia 32768)."""
    return np.clip(np.round(np.asarray(y, dtype=np.float64) * 32768.0), -32768, 32767).astype(np.int16)


def _init(musan_dir: str | None) -> None:
    global _POOL
    _POOL = MusanPool(musan_dir, "heldout") if musan_dir else None


def draw_noise(rng: np.random.Generator, n: int, snr_range) -> tuple[np.ndarray | None, str, float]:
    """Chọn đều 1 file MUSAN heldout, cắt ngẫu nhiên n mẫu (ngắn thì lặp), SNR đều trong khoảng.
    Rút số theo thứ tự cố định: (file, vị trí cắt)*, snr."""
    noise, rel = None, ""
    for _ in range(5):
        k = int(rng.integers(len(_POOL)))
        o, L = int(_POOL.offsets[k]), int(_POOL.lengths[k])
        seg = pad_random(np.asarray(_POOL.data[o:o + L]), n, rng).astype(np.float32) / 32768.0
        if np.sqrt(np.mean(np.square(seg, dtype=np.float64))) > SILENCE_RMS:
            noise, rel = seg, _POOL.rel_paths[k]
            break
    snr = float(rng.uniform(*snr_range))
    return noise, rel, snr


def process(args: tuple) -> dict:
    fid, src, dst, condition, kbps, snr_range = args
    x = load_audio(src)
    n = x.shape[0]
    snr, rel = np.nan, ""
    y = np.asarray(x, dtype=np.float64)
    if condition == "noise_opus":
        rng = np.random.default_rng([SEED_TAG, CONDITIONS[condition], file_hash(fid)])
        noise, rel_k, snr_k = draw_noise(rng, n, snr_range)
        if noise is not None and np.sqrt(np.mean(np.square(y))) > SILENCE_RMS:
            y = peak_guard(mix_snr(y, noise, snr_k))
            snr, rel = snr_k, rel_k
    if os.path.exists(dst):
        q, sr = sf.read(dst, dtype="int16")
        if sr != SAMPLE_RATE or q.ndim != 1 or q.shape[0] != n:
            raise ValueError(f"{dst}: có sẵn nhưng sai định dạng/độ dài — xóa rồi chạy lại")
    else:
        z = peak_guard(opus_decode(opus_encode(peak_guard(y), kbps), n))
        q = to_int16(z)
        sf.write(dst + ".tmp.flac", q, SAMPLE_RATE, subtype="PCM_16", format="FLAC")
        os.replace(dst + ".tmp.flac", dst)
    return {"file_id": fid, "n_samples": n, "snr_db": snr, "musan_rel_path": rel, "kbps": kbps,
            "md5_pcm": hashlib.md5(np.ascontiguousarray(q).tobytes()).hexdigest()}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Tạo tập chấm nén Opus (chỉ Opus, hoặc MUSAN heldout -> Opus)")
    ap.add_argument("--protocol", required=True, help="protocol của tập CHẤM gốc (vd asvspoof2019_la_eval.csv)")
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--ext", default=".flac")
    ap.add_argument("--condition", choices=list(CONDITIONS), required=True)
    ap.add_argument("--kbps", type=float, default=16.0, help="bitrate Opus CỐ ĐỊNH cho cả tập")
    ap.add_argument("--snr_db", type=float, nargs=2, default=list(DEFAULT_SNR), help="noise_opus: khoảng SNR (dB)")
    ap.add_argument("--musan_dir", default=None, help="noise_opus: thư mục có musan_heldout.npy + index")
    ap.add_argument("--base_name", default="la19eval", help="tên test của tập gốc")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, default=None, help="chỉ để smoke test")
    args = ap.parse_args(argv)

    df = read_protocol(args.protocol)
    if "train" in set(df["subset"]):
        raise ValueError(f"{args.protocol}: có dòng subset=train — tập chấm không được lấy từ train")
    if args.limit is not None:
        df = df.iloc[:args.limit]
    musan_dir = args.musan_dir if args.condition == "noise_opus" else None
    if args.condition == "noise_opus" and not musan_dir:
        raise ValueError("noise_opus cần --musan_dir (phần heldout của MUSAN)")
    name = test_name(args.base_name, args.condition, args.kbps)
    cfg = {"test_name": name, "condition": args.condition, "kbps": args.kbps,
           "snr_db": args.snr_db if musan_dir else None, "seed_tag": SEED_TAG,
           "source_protocol": os.path.basename(args.protocol), "source_protocol_md5": md5sum(args.protocol),
           "musan_heldout_index_md5": md5sum(os.path.join(musan_dir, "musan_heldout_index.csv")) if musan_dir else None,
           "limit": args.limit, "n_files": len(df), "libsndfile": sf.__libsndfile_version__,
           "quantize": "int16 = round(y * 32768)", "musan_split": "heldout"}
    adir = os.path.join(args.out_dir, "flac")
    os.makedirs(adir, exist_ok=True)
    cpath = os.path.join(args.out_dir, "config.json")
    if os.path.exists(cpath):
        with open(cpath, encoding="utf-8") as f:
            old = json.load(f)
        diff = [k for k in cfg if k != "libsndfile" and old.get(k) != cfg[k]]
        if diff:
            raise ValueError(f"{cpath}: khác lần chạy trước ở {diff} (dùng --out_dir khác)")
    with open(cpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    jobs = [(fid, os.path.join(args.audio_dir, fid + args.ext), os.path.join(adir, fid + ".flac"),
             args.condition, args.kbps, tuple(args.snr_db)) for fid in df["file_id"]]
    print(f"{name}: {len(jobs)} file, {args.workers} tiến trình -> {args.out_dir}", flush=True)
    t0 = last = time.time()
    rows = []
    if args.workers <= 1:
        _init(musan_dir)
        it = map(process, jobs)
    else:
        ex = ProcessPoolExecutor(args.workers, initializer=_init, initargs=(musan_dir,))
        it = ex.map(process, jobs, chunksize=32)
    for i, r in enumerate(it, 1):
        rows.append(r)
        if time.time() - last > 60 or i == len(jobs):
            last = time.time()
            print(f"  {i}/{len(jobs)}  {i / (last - t0):.1f} file/s", flush=True)
    if args.workers > 1:
        ex.shutdown()
    man = os.path.join(args.out_dir, "manifest.csv")
    pd.DataFrame(rows, columns=MANIFEST_COLUMNS).to_csv(man, index=False, lineterminator="\n", float_format="%.6f")
    res = {"test_name": name, "n_files": len(rows), "manifest_md5": md5sum(man),
           "frac_noise": round(float(np.mean([not np.isnan(r["snr_db"]) for r in rows])), 4) if rows else 0,
           "minutes": round((time.time() - t0) / 60, 2)}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"md5 manifest.csv ({name}): {res['manifest_md5']}  -> ghi vào protocols/README.md")
    return res


if __name__ == "__main__":
    main()
