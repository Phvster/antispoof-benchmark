"""VSASV bản HF 2024: parquet (audio float64) -> .npy int16 16 kHz đóng trong 1 file tar (CPU, một lần).

Quy ước (tài liệu, mục VSASV, B duyệt 09/12/2026):
- VC lưu 40 kHz -> 16 kHz bằng `scipy.signal.resample_poly(x, 2, 5)` trên float64 (tỉ lệ đúng 2/5, tất định;
  cùng tỉ lệ up/down mà `load_audio()` dùng cho file 40 kHz). Loại khác phải đúng 16 kHz, không thì dừng.
- Làm tròn `round(x * 32768)`, cắt về [-32768, 32767], lưu int16 1-D như 2019 LA -> `load_audio(.npy)` không đổi.
- Ghi thống kê theo loại câu (stats.json): tỉ lệ mẫu KHÔNG nằm trên lưới int16 trước khi làm tròn, sai số làm tròn
  (đơn vị LSB = 1/32768), số mẫu bị cắt. Dùng để kiểm "nhiễu AP còn sau làm tròn": AP có phần dư dưới 1 LSB
  đáng kể -> báo lại trước khi train.

Đọc: chỉ những parquet có câu cần lấy; mỗi file tải TRỌN về /tmp (thử lại khi lỗi mạng), tải trước `--prefetch` file
song song trong lúc xử lý, đọc từng row group, xoá file ngay khi xong. Cột `file` của từng dòng phải khớp
vsasv_source.csv (bắt lệch thứ tự dòng / sai revision).

Output:
  --out_tar     <subdir>/<file_id>.npy (tar không nén, mtime 0)
  --manifest    file_id,subdir,utt_type,sr_src,n_samples,md5_int16,offgrid_frac,clipped   (+ md5 in ra)
  --stats_out   JSON thống kê theo utt_type

Ví dụ (Kaggle, secret HF_TOKEN trong biến môi trường):
  python -m tools.decode_vsasv --source protocols/vsasv_source.csv \
      --protocol protocols/vsasv_dev.csv=dev protocols/vsasv_test.csv=test \
      --out_tar /kaggle/working/vsasv_devtest.tar --manifest /kaggle/working/manifest_devtest.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tarfile
import tempfile
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

import common  # noqa: F401  (stdout UTF-8 trên console Windows)
from common.audio import SAMPLE_RATE
from common.data import md5sum, read_protocol
from protocols.convert_vsasv import REPO, REVISION
from tools.inspect_vsasv import audio_field, get_retry, open_fs

RESAMPLE = {16000: None, 40000: (2, 5)}  # sr gốc -> (up, down) về 16 kHz
MANIFEST_FIELDS = ["file_id", "subdir", "utt_type", "sr_src", "n_samples", "md5_int16", "offgrid_frac", "clipped"]


def to_int16(x: np.ndarray, sr: int) -> tuple[np.ndarray, dict]:
    """float [-1, 1] ở sr -> int16 16 kHz. Trả (int16, thống kê)."""
    if sr not in RESAMPLE:
        raise ValueError(f"sample rate {sr} không hỗ trợ (chỉ {sorted(RESAMPLE)})")
    x = np.asarray(x, dtype=np.float64)
    z0 = x * 32768.0
    offgrid = z0 != np.round(z0)  # trước resample: audio gốc có đúng lưới int16 không
    if RESAMPLE[sr] is not None:
        up, down = RESAMPLE[sr]
        x = resample_poly(x, up, down)
    z = x * 32768.0
    r = np.round(z)
    clipped = int(np.count_nonzero((r > 32767) | (r < -32768)))
    q = np.clip(r, -32768, 32767).astype(np.int16)
    err = np.abs(z - q) if z.size else np.zeros(1)
    st = {"n_in": int(z0.size), "offgrid": int(offgrid.sum()),
          "clipped": clipped, "max_err_lsb": float(err.max()),
          "sum_sq_err_lsb": float(np.sum((z - r) ** 2)), "n_out": int(q.size)}
    return q, st


def npy_bytes(q: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, np.ascontiguousarray(q), allow_pickle=False)
    return b.getvalue()


def add_to_tar(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
    tar.addfile(ti, io.BytesIO(data))


class Downloader:
    """Tải trước tối đa `ahead` parquet song song; local fs -> dùng thẳng đường dẫn."""

    def __init__(self, fs, root: str, rels: list[str], ahead: int, tmp_dir: str):
        protos = fs.protocol if isinstance(fs.protocol, (tuple, list)) else (fs.protocol,)
        self.local = "file" in protos
        self.fs, self.root, self.rels, self.tmp_dir = fs, root, rels, tmp_dir
        self.ex = ThreadPoolExecutor(max(1, ahead))
        self.q: deque = deque()
        self.next = 0
        self.ahead = max(1, ahead)

    def _get(self, rel: str) -> str:
        rpath = f"{self.root}/{rel}"
        if self.local:
            return rpath
        fd, lpath = tempfile.mkstemp(suffix=".parquet", dir=self.tmp_dir)
        os.close(fd)
        get_retry(self.fs, rpath, lpath, rel, tries=5)
        return lpath

    def __iter__(self):
        while self.next < len(self.rels) or self.q:
            while self.next < len(self.rels) and len(self.q) < self.ahead:
                rel = self.rels[self.next]
                self.q.append((rel, self.ex.submit(self._get, rel)))
                self.next += 1
            rel, fut = self.q.popleft()
            path = fut.result()
            try:
                yield rel, path
            finally:
                if not self.local and os.path.exists(path):
                    os.remove(path)
        self.ex.shutdown()


def iter_rows(path: str, rows: set[int]):
    """Duyệt các dòng cần trong một parquet, đọc từng row group: (_row, file, array float64, sampling_rate)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    acol, akind = audio_field(pf.schema_arrow)
    if akind != "struct_array":
        raise ValueError(f"{path}: cột audio kiểu {akind}, cần struct{{array, sampling_rate}} (schema VSASV HF)")
    start = 0
    for g in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        want = [r for r in range(start, start + n) if r in rows]
        if want:
            t = pf.read_row_group(g, columns=[acol, "file"])
            col = t.column(acol).combine_chunks()
            arr = col.field("array")
            offs = arr.offsets.to_numpy()
            vals = arr.values.to_numpy(zero_copy_only=False)
            srs = col.field("sampling_rate").to_numpy(zero_copy_only=False)
            files = t.column("file").to_pylist()
            for r in want:
                i = r - start
                yield r, files[i], vals[offs[i]:offs[i + 1]], int(srs[i])
        start += n


def parse_protocol_args(items: list[str]) -> list[tuple[str, str]]:
    out = []
    for it in items:
        if "=" not in it:
            raise ValueError(f"--protocol cần dạng <file.csv>=<subdir>, nhận {it!r}")
        p, sub = it.rsplit("=", 1)
        out.append((p, sub))
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="VSASV HF parquet -> .npy int16 16 kHz trong 1 file tar")
    ap.add_argument("--source", required=True, help="vsasv_source.csv (protocols/convert_vsasv.py)")
    ap.add_argument("--protocol", required=True, nargs="+", help="<protocol.csv>=<subdir trong tar>")
    ap.add_argument("--out_tar", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--stats_out", default=None)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--local_dir", default=None, help="thư mục repo đã tải sẵn (test / chạy local)")
    ap.add_argument("--prefetch", type=int, default=3, help="số parquet tải trước song song")
    ap.add_argument("--tmp_dir", default=None)
    ap.add_argument("--limit_parquet", type=int, default=None, help="chỉ N parquet đầu (chạy thử)")
    args = ap.parse_args(argv)

    src = pd.read_csv(args.source, dtype={"file_id": str, "_parquet": str, "file": str, "utt_type": str},
                      keep_default_na=False).set_index("file_id")
    want = {}  # file_id -> subdir
    for p, sub in parse_protocol_args(args.protocol):
        for fid in read_protocol(p)["file_id"]:
            if fid in want:
                raise ValueError(f"{fid} có trong nhiều protocol")
            want[fid] = sub
    miss = [f for f in want if f not in src.index]
    if miss:
        raise ValueError(f"{len(miss)} file_id không có trong {args.source}, vd {miss[:3]}")
    need = src.loc[list(want)]
    by_pq: dict[str, dict[int, str]] = defaultdict(dict)
    for fid, rel, row in zip(need.index, need["_parquet"], need["_row"]):
        by_pq[rel][int(row)] = fid
    rels = sorted(by_pq)
    if args.limit_parquet:
        rels = rels[:args.limit_parquet]
    n_target = sum(len(by_pq[r]) for r in rels)
    print(f"{len(want)} câu cần, nằm trong {len(by_pq)} parquet; xử lý {len(rels)} parquet / {n_target} câu", flush=True)

    fs, root, sha = open_fs(args.repo, args.revision, args.local_dir)
    if sha is not None and sha != args.revision:
        raise ValueError(f"revision HF {sha} != {args.revision}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out_tar)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.manifest)), exist_ok=True)

    agg = defaultdict(lambda: defaultdict(float))
    done, t0, bytes_out = 0, time.time(), 0
    tmp_tar = args.out_tar + ".tmp"
    with tarfile.open(tmp_tar, "w", format=tarfile.PAX_FORMAT) as tar, \
            open(args.manifest + ".tmp", "w", encoding="utf-8", newline="") as mf:
        mw = csv.DictWriter(mf, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        mw.writeheader()
        for k, (rel, path) in enumerate(Downloader(fs, root, rels, args.prefetch, args.tmp_dir), 1):
            rows = by_pq[rel]
            seen = 0
            for r, fname, x, sr in iter_rows(path, set(rows)):
                fid = rows[r]
                exp = src.at[fid, "file"]
                if fname != exp:
                    raise ValueError(f"{rel} dòng {r}: file {fname!r} != {exp!r} trong {args.source}")
                typ = src.at[fid, "utt_type"]
                if int(src.at[fid, "sampling_rate"]) != sr:
                    raise ValueError(f"{fid}: sample rate {sr} != {src.at[fid, 'sampling_rate']} trong source")
                q, st = to_int16(x, sr)
                data = npy_bytes(q)
                add_to_tar(tar, f"{want[fid]}/{fid}.npy", data)
                bytes_out += len(data)
                a = agg[typ]
                a["n"] += 1
                for key in ("n_in", "offgrid", "clipped", "sum_sq_err_lsb", "n_out"):
                    a[key] += st[key]
                a["max_err_lsb"] = max(a["max_err_lsb"], st["max_err_lsb"])
                a["files_offgrid"] += st["offgrid"] > 0
                mw.writerow({"file_id": fid, "subdir": want[fid], "utt_type": typ, "sr_src": sr,
                             "n_samples": q.size, "md5_int16": hashlib.md5(q.tobytes()).hexdigest(),
                             "offgrid_frac": f"{st['offgrid'] / max(st['n_in'], 1):.6f}", "clipped": st["clipped"]})
                seen += 1
            if seen != len(rows):
                raise ValueError(f"{rel}: lấy được {seen}/{len(rows)} dòng cần")
            done += seen
            if k % 10 == 0 or k == len(rels):
                el = time.time() - t0
                print(f"[{k}/{len(rels)} parquet] {done}/{n_target} câu, {bytes_out / 2**30:.2f} GiB, "
                      f"{el / 60:.1f} phút, còn ~{el / k * (len(rels) - k) / 60:.1f} phút", flush=True)
    os.replace(tmp_tar, args.out_tar)
    os.replace(args.manifest + ".tmp", args.manifest)

    stats = {}
    for typ, a in sorted(agg.items()):
        stats[typ] = {"n_files": int(a["n"]), "files_with_offgrid": int(a["files_offgrid"]),
                      "offgrid_sample_frac": a["offgrid"] / max(a["n_in"], 1),
                      "rms_round_err_lsb": float(np.sqrt(a["sum_sq_err_lsb"] / max(a["n_out"], 1))),
                      "max_err_lsb": a["max_err_lsb"], "clipped_samples": int(a["clipped"]),
                      "hours_16k": a["n_out"] / SAMPLE_RATE / 3600}
    res = {"revision": sha or args.revision, "n_files": done, "tar_bytes": os.path.getsize(args.out_tar),
           "manifest_md5": md5sum(args.manifest), "stats": stats, "minutes": (time.time() - t0) / 60}
    if args.stats_out:
        with open(args.stats_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
