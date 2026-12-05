"""Chuyển meta.csv của In-the-Wild sang protocol chung — DÙNG CHUNG.

In-the-Wild (Müller et al., "Does Audio Deepfake Detection Generalize?", Interspeech 2022): 58 người nổi tiếng,
giọng thật + deepfake thu từ Internet. Theo quy ước: CHỈ để chấm (không train, không chọn epoch/ngưỡng).

Input: thư mục bản phát hành (vd release_in_the_wild/) có meta.csv + <số>.wav, meta.csv có cột
  file,speaker,label     vd: `0.wav,Alec Guinness,spoof`   (label: bona-fide | spoof)
Output: <out_dir>/itw_eval.csv với cột file_id,speaker_id,label,attack_id,subset
  file_id   = tên file bỏ đuôi (vd "0")  -> audio là <audio_dir>/<file_id>.wav
  label     = bona-fide -> 1 (thật), spoof -> 0 (giả)   (quy ước chốt 26/11)
  attack_id = "-" cho file thật, "itw" cho file giả (bộ dữ liệu không ghi công cụ tạo deepfake)
  subset    = "eval"
Tên test trong tên file điểm: "itw" (không có "_").

--scan: đọc header của mọi file audio (sf.info), in phân bố sample rate / số kênh / subtype / độ dài,
lưu JSON. tools/decode_to_npy.py chỉ nhận 16 kHz mono, nên quét trước để biết có cần xử lý thêm không.

Ví dụ (Kaggle):
  python -m protocols.convert_in_the_wild --src /kaggle/input/<itw>/release_in_the_wild --out_dir protocols --scan
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import soundfile as sf

from common.data import COLUMNS, md5sum, read_protocol

OUT_NAME = "itw_eval.csv"
TEST_NAME = "itw"
SPOOF_ATTACK = "itw"
LABEL_MAP = {"bona-fide": 1, "bonafide": 1, "spoof": 0}
# Số liệu của bản phát hành: kiểm để bắt lỗi thiếu file / đảo nhãn (sai -> dừng).
EXPECTED = {"rows": 31779, "bona": 19963}
# Bài báo ghi 58 người; meta.csv của bản trên Kaggle (phvster dùng abdallamohamed312/in-the-wild-audio-deepfake,
# khớp đúng số dòng + số file thật) có 54 tên khác nhau -> số người nói chỉ CẢNH BÁO, không dừng.
SPEAKERS_PAPER = 58


def convert(meta_path: str, dst: str) -> list[dict]:
    meta = pd.read_csv(meta_path, dtype=str, keep_default_na=False)
    need = ["file", "speaker", "label"]
    if [c.strip() for c in meta.columns[:3]] != need:
        raise ValueError(f"{meta_path}: cần cột {need}, có {list(meta.columns)}")
    rows = []
    for n, (fname, spk, lab) in enumerate(meta.iloc[:, :3].itertuples(index=False), 2):
        fname, spk, lab = fname.strip(), spk.strip(), lab.strip().lower()
        if lab not in LABEL_MAP:
            raise ValueError(f"{meta_path}:{n}: nhãn lạ {lab!r}")
        stem, ext = os.path.splitext(fname)
        if ext.lower() != ".wav" or not stem or "/" in stem or "\\" in stem:
            raise ValueError(f"{meta_path}:{n}: tên file lạ {fname!r}")
        if not spk:
            raise ValueError(f"{meta_path}:{n}: thiếu speaker")
        label = LABEL_MAP[lab]
        rows.append({"file_id": stem, "speaker_id": spk, "label": label,
                     "attack_id": "-" if label == 1 else SPOOF_ATTACK, "subset": "eval"})
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def scan(audio_dir: str, file_ids: list[str], ext: str = ".wav", workers: int = 32) -> dict:
    """Header của từng file: sample rate, số kênh, subtype, độ dài. Thiếu file -> báo lỗi."""
    def one(fid):
        i = sf.info(os.path.join(audio_dir, fid + ext))
        return i.samplerate, i.channels, i.subtype, i.frames / i.samplerate

    missing = [f for f in file_ids if not os.path.exists(os.path.join(audio_dir, f + ext))]
    if missing:
        raise FileNotFoundError(f"thiếu {len(missing)} file audio, vd {missing[:5]} trong {audio_dir}")
    with ThreadPoolExecutor(workers) as ex:
        info = list(ex.map(one, file_ids))
    dur = sorted(d for *_, d in info)
    return {"n_files": len(info),
            "sample_rate": {str(k): v for k, v in Counter(i[0] for i in info).most_common()},
            "channels": {str(k): v for k, v in Counter(i[1] for i in info).most_common()},
            "subtype": dict(Counter(i[2] for i in info).most_common()),
            "hours": round(sum(dur) / 3600, 2),
            "seconds_min_median_max": [round(dur[0], 2), round(dur[len(dur) // 2], 2), round(dur[-1], 2)],
            "all_16k_mono": all(i[0] == 16000 and i[1] == 1 for i in info)}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Chuyển meta.csv In-the-Wild sang protocol chung")
    ap.add_argument("--src", required=True, help="thư mục có meta.csv (thường là release_in_the_wild/)")
    ap.add_argument("--audio_dir", default=None, help="thư mục <file_id>.wav (mặc định = --src)")
    ap.add_argument("--out_dir", default="protocols")
    ap.add_argument("--scan", action="store_true", help="quét header mọi file audio, lưu <out_dir>/itw_audio_scan.json")
    ap.add_argument("--no_count_check", action="store_true",
                    help="bỏ kiểm tra số dòng / số người nói công bố (chỉ dùng cho dữ liệu giả)")
    args = ap.parse_args(argv)

    meta = os.path.join(args.src, "meta.csv")
    os.makedirs(args.out_dir, exist_ok=True)
    dst = os.path.join(args.out_dir, OUT_NAME)
    convert(meta, dst)
    df = read_protocol(dst)  # kiểm lại file vừa ghi (cột, nhãn, file_id không trùng)
    n_bona = int((df["label"] == 1).sum())
    res = {"rows": len(df), "bona": n_bona, "spoof": len(df) - n_bona, "speakers": int(df["speaker_id"].nunique()),
           "md5_src": md5sum(meta), "md5_out": md5sum(dst)}
    if not args.no_count_check:
        for k, v in EXPECTED.items():
            if res[k] != v:
                raise ValueError(f"{k} = {res[k]}, bản phát hành công bố {v} -> sai bản / thiếu file / đảo nhãn?")
        if res["speakers"] != SPEAKERS_PAPER:
            print(f"CHÚ Ý: meta.csv có {res['speakers']} tên người nói (bài báo ghi {SPEAKERS_PAPER}); "
                  "số dòng và số file thật khớp nên vẫn tiếp tục.")
    print(f"itw   rows={res['rows']} label1(thật)={res['bona']} label0(giả)={res['spoof']} "
          f"speakers={res['speakers']}")
    print(f"      md5 src {res['md5_src']}  {meta}")
    print(f"      md5 out {res['md5_out']}  {dst}")
    if args.scan:
        res["scan"] = scan(args.audio_dir or args.src, df["file_id"].tolist())
        with open(os.path.join(args.out_dir, "itw_audio_scan.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(res["scan"], f, indent=2, ensure_ascii=False)
        print(json.dumps(res["scan"], indent=2, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
