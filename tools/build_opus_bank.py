"""Tạo kho Opus cho augment A1b (common/augment.py) — chạy CPU offline, CHỈ từ tập TRAIN.

Mỗi file train x mỗi biến thể k: chuỗi A1 trên CẢ FILE (cờ RawBoost / MUSAN rút với p = 0,5) rồi LUÔN nén Opus
(bitrate đều 8–32 kbps), lưu byte OGG. rng = default_rng([2, k, md5(file_id)]) -> kết quả không phụ thuộc
số tiến trình, thứ tự chạy, máy hay việc chạy lại.

Đầu ra (--out_dir), định dạng ở common/augment.py (mục "kho Opus"):
  bank_config.json, v000/part0000.bin + .csv, v000/part0001..., v001/...
- Một "phần" = --chunk file liên tiếp của protocol, cho một biến thể. Có .csv = phần đó xong -> chạy lại
  lệnh cũ là đi tiếp (Kaggle bị ngắt phiên vẫn không mất việc đã làm).
- Thêm biến thể sau: --variants 8-15 (vào thư mục cũ hoặc thư mục mới). Lúc train ghép nhiều thư mục bằng dấu phẩy
  trong --opus_bank_dir; K lấy trong AUG_CONFIGS["A1b"]["bank"]["K"].

Ví dụ (Kaggle CPU, sau khi có /tmp/la_npy/train và /tmp/musan_npy):
  python -m tools.build_opus_bank --protocol protocols/asvspoof2019_la_train.csv --audio_dir /tmp/la_npy/train \
      --ext .npy --musan_dir /tmp/musan_npy --out_dir /kaggle/working/opus_bank --variants 0-7 --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import soundfile as sf

from common.audio import SAMPLE_RATE, load_audio
from common.augment import (BANK_COLUMNS, BANK_CONFIG, BANK_FORMAT, Augment, bank_chain_config,
                            bank_part_paths, bank_rng)
from common.data import md5sum, read_protocol

NAME = "A1b"
DEFAULT_CHUNK = 1000

_AUG: Augment | None = None  # một Augment cho mỗi tiến trình (MusanPool mở memmap lười)


def parse_variants(spec: str) -> list[int]:
    """"0-7" -> [0..7]; "0,3,9-10" -> [0, 3, 9, 10]."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = (int(v) for v in part.split("-"))
            out.extend(range(a, b + 1))
        elif part:
            out.append(int(part))
    if not out or min(out) < 0 or len(set(out)) != len(out) or max(out) > 999:
        raise ValueError(f"--variants không hợp lệ: {spec!r}")
    return sorted(out)


def _init(musan_dir: str) -> None:
    global _AUG
    _AUG = Augment(NAME, musan_dir, opus_bank_dir=None)


def build_part(out_dir: str, audio_dir: str, ext: str, file_ids: list[str], variant: int, part: int,
               seed_tag: int) -> dict:
    """Làm một phần (biến thể `variant`, các file `file_ids`). Ghi .bin rồi .csv (đổi tên nguyên tử)."""
    bin_path, csv_path = bank_part_paths(out_dir, variant, part)
    if os.path.exists(csv_path):
        return {"variant": variant, "part": part, "skipped": True}
    os.makedirs(os.path.dirname(bin_path), exist_ok=True)
    t0 = time.perf_counter()
    rows, offset, n_audio = [], 0, 0
    with open(bin_path + ".tmp", "wb") as f:
        for fid in file_ids:
            x = load_audio(os.path.join(audio_dir, fid + ext))
            data, meta = _AUG.bank_entry(x, bank_rng(seed_tag, variant, fid))
            f.write(data)
            rows.append({"file_id": fid, "variant_id": variant, "offset": offset, "nbytes": len(data),
                         "n_samples": int(x.shape[0]), "rawboost": meta["rawboost"],
                         "musan_snr": meta["musan_snr"], "kbps": meta["kbps"]})
            offset += len(data)
            n_audio += int(x.shape[0])
    os.replace(bin_path + ".tmp", bin_path)
    pd.DataFrame(rows, columns=BANK_COLUMNS).to_csv(csv_path + ".tmp", index=False, lineterminator="\n")
    os.replace(csv_path + ".tmp", csv_path)
    return {"variant": variant, "part": part, "skipped": False, "n": len(rows), "bytes": offset,
            "seconds": time.perf_counter() - t0, "audio_s": n_audio / SAMPLE_RATE}


def write_or_check_config(out_dir: str, cfg: dict) -> None:
    path = os.path.join(out_dir, BANK_CONFIG)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        for k in ("format", "aug", "chain", "seed_tag", "musan_index_md5", "train_protocol_md5", "chunk", "limit"):
            if old.get(k) != cfg.get(k):
                raise ValueError(f"{path}: {k} khác lần chạy trước: {old.get(k)} != {cfg.get(k)} "
                                 "(dùng --out_dir khác)")
        if old.get("libsndfile") != cfg["libsndfile"]:
            print(f"CẢNH BÁO: kho cũ tạo bằng libsndfile {old.get('libsndfile')}, giờ {cfg['libsndfile']}")
        return
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def summarize(out_dir: str) -> dict:
    """Thống kê toàn bộ các phần đã xong trong out_dir (để ghi vào notebook / bảng)."""
    csvs = sorted(p for p in (os.path.join(r, f) for r, _, fs in os.walk(out_dir) for f in fs)
                  if p.endswith(".csv") and os.path.basename(p).startswith("part"))
    if not csvs:
        return {"n_entries": 0}
    df = pd.concat([pd.read_csv(p, dtype={"file_id": str}) for p in csvs], ignore_index=True)
    dur = df["n_samples"].sum() / SAMPLE_RATE
    by_v = df.groupby("variant_id").size()
    return {"n_entries": len(df), "variants": {int(k): int(v) for k, v in by_v.items()},
            "gb": round(df["nbytes"].sum() / 2**30, 3),
            "kbps_measured": round(df["nbytes"].sum() * 8 / dur / 1000, 2),
            "frac_rawboost": round(float(df["rawboost"].mean()), 3),
            "frac_musan": round(float(df["musan_snr"].notna().mean()), 3),
            "kbps_nominal_range": [round(float(df["kbps"].min()), 2), round(float(df["kbps"].max()), 2)]}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Tạo kho Opus cho augment A1b (chỉ tập train)")
    ap.add_argument("--protocol", required=True, help="protocol TRAIN (mọi dòng subset = train)")
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--ext", default=".flac")
    ap.add_argument("--musan_dir", required=True, help="thư mục có musan_train.npy + musan_train_index.csv")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--variants", default="0-7", help='vd "0-7"; thêm biến thể sau: "8-15"')
    ap.add_argument("--chunk", type=int, default=DEFAULT_CHUNK, help="số file mỗi phần")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--max_minutes", type=float, default=None,
                    help="dừng nhận phần mới sau N phút (chạy lại lệnh để đi tiếp)")
    ap.add_argument("--limit", type=int, default=None, help="chỉ để smoke test: N file đầu protocol")
    args = ap.parse_args(argv)

    df = read_protocol(args.protocol)
    bad = sorted(set(df["subset"]) - {"train"})
    if bad:
        raise ValueError(f"{args.protocol}: kho A1b chỉ làm từ tập train, protocol có subset {bad}")
    if args.limit is not None:
        df = df.iloc[:args.limit]
    file_ids = df["file_id"].tolist()
    variants = parse_variants(args.variants)

    probe = Augment(NAME, args.musan_dir, opus_bank_dir=None)
    chain = bank_chain_config(NAME)
    cfg = {"format": BANK_FORMAT, **chain, "musan_index_md5": probe.musan_index_md5(),
           "train_protocol": os.path.basename(args.protocol), "train_protocol_md5": md5sum(args.protocol),
           "chunk": args.chunk, "limit": args.limit, "n_files": len(file_ids),
           "libsndfile": sf.__libsndfile_version__, "soundfile": sf.__version__}
    os.makedirs(args.out_dir, exist_ok=True)
    write_or_check_config(args.out_dir, cfg)

    n_parts = (len(file_ids) + args.chunk - 1) // args.chunk
    jobs = [(v, c) for v in variants for c in range(n_parts)
            if not os.path.exists(bank_part_paths(args.out_dir, v, c)[1])]
    print(f"{len(file_ids)} file x biến thể {variants} = {len(variants) * n_parts} phần, còn {len(jobs)} phần, "
          f"{args.workers} tiến trình")
    t0 = time.time()
    deadline = None if args.max_minutes is None else t0 + args.max_minutes * 60
    done, n_files, secs = 0, 0, 0.0

    def submit_args(v, c):
        return (args.out_dir, args.audio_dir, args.ext, file_ids[c * args.chunk:(c + 1) * args.chunk], v, c,
                chain["seed_tag"])

    def report(r):
        nonlocal done, n_files, secs
        done += 1
        if r.get("skipped"):
            return
        n_files += r["n"]
        secs += r["seconds"]
        print(f"  v{r['variant']:03d} part{r['part']:04d}: {r['n']} file, {r['bytes'] / 2**20:.1f} MB, "
              f"{r['seconds'] / r['n'] * 1000:.0f} ms/file ({r['seconds'] / r['audio_s'] * 1000:.1f} ms/giây audio) "
              f"[{done}/{len(jobs)}, {(time.time() - t0) / 60:.1f} phút]", flush=True)

    if args.workers <= 1:
        _init(args.musan_dir)
        for v, c in jobs:
            if deadline and time.time() > deadline:
                break
            report(build_part(*submit_args(v, c)))
    else:
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.musan_dir,)) as ex:
            pending = list(jobs)
            futs = set()
            while pending or futs:
                while pending and len(futs) < args.workers * 2 and not (deadline and time.time() > deadline):
                    futs.add(ex.submit(build_part, *submit_args(*pending.pop(0))))
                if not futs:
                    break
                fut = next(as_completed(futs))
                futs.discard(fut)
                report(fut.result())

    remaining = sum(not os.path.exists(bank_part_paths(args.out_dir, v, c)[1]) for v in variants
                    for c in range(n_parts))
    summ = summarize(args.out_dir)
    summ.update({"remaining_parts": remaining, "wall_minutes": round((time.time() - t0) / 60, 2),
                 "cpu_ms_per_file": round(secs / n_files * 1000, 1) if n_files else None})
    print(json.dumps(summ, indent=2, ensure_ascii=False))
    print("XONG" if remaining == 0 else f"CHƯA XONG: còn {remaining} phần — chạy lại đúng lệnh này để đi tiếp")
    return summ


if __name__ == "__main__":
    main()
