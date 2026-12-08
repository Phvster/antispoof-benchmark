"""Khảo sát VSASV bản Hugging Face 2024 (hustep-lab/VSASV-Dataset) — CHỈ ĐỌC, chưa sinh protocol.

VSASV (Hoang et al., "VSASV: a Vietnamese Dataset for Spoofing-Aware Speaker Verification", Interspeech 2024).
Bản HF: gated (phải đồng ý điều khoản trên HF + token), parquet ~69 GB, CC-BY-NC-4.0; tác giả ghi bản phát hành
THIẾU so với bài báo (lỗi lưu trữ). Chưa biết: có tách test chính thức không, cột nào là nhãn / attack / người nói,
sample rate, độ dài. Script này trả lời các câu đó mà KHÔNG tải toàn bộ audio:

  1. Liệt kê mọi file của repo (kích thước theo đuôi / thư mục); tải các file nhỏ (README, csv, txt, json...).
  2. Mỗi parquet: chỉ đọc footer (số dòng, schema, kích thước cột audio) -> ước lượng tổng giờ audio.
  3. Đọc MỌI cột không phải audio (+ trường `path` của cột audio) -> meta_all.csv.gz (để phân tích tiếp ở local).
  4. Lấy mẫu vài file parquet mỗi thư mục, vài dòng mỗi file: giải mã header audio (sr, kênh, định dạng, độ dài).

Output (--out_dir):
  vsasv_inspect.json   tóm tắt (revision sha của repo HF -> ghim lại cho converter sau)
  meta_all.csv.gz      mọi cột metadata + `_parquet` (đường dẫn file parquet) + `_row` (chỉ số dòng trong file)
  parquet_files.csv    mỗi file parquet: số dòng, số row group, byte cột audio
  audio_sample.csv     các dòng đã giải mã header audio
  raw/<path>           các file nhỏ của repo

Ví dụ (Kaggle, secret HF_TOKEN đã đặt vào biến môi trường HF_TOKEN):
  python -m tools.inspect_vsasv --out_dir /kaggle/working/vsasv_inspect
Local (thư mục đã tải sẵn / dữ liệu giả để test):
  python -m tools.inspect_vsasv --local_dir <thư mục> --out_dir <out>
"""
from __future__ import annotations

import argparse
import io
import json
import os
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf

import common  # noqa: F401  (ép stdout UTF-8 trên console Windows)

# HF trả chậm từng lúc (Kaggle 08/12: "read operation timed out" với mặc định 10 s) -> nới timeout. Đặt TRƯỚC khi
# import huggingface_hub (đọc hằng số lúc import; module này chỉ import nó trong open_fs).
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

DEFAULT_REPO = "hustep-lab/VSASV-Dataset"
SMALL_EXT = {".md", ".csv", ".tsv", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".lst", ".scp"}
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"}
LOWCARD = 50          # cột có <= LOWCARD giá trị khác nhau -> in đủ value_counts + crosstab
NPY_BYTES_PER_SEC = 16000 * 2  # .npy int16 16 kHz mono


# ---------------------------------------------------------------- hệ file (HF hoặc local, cùng giao diện fsspec)
def open_fs(repo: str, revision: str | None, local_dir: str | None):
    """Trả (fs, root, sha). HF: ghim theo sha của revision để mọi lần đọc trong phiên cùng một bản."""
    import fsspec
    if local_dir:
        fs = fsspec.filesystem("file")
        return fs, fs._strip_protocol(os.path.abspath(local_dir)).rstrip("/"), None
    from huggingface_hub import HfApi, HfFileSystem
    try:
        info = HfApi().dataset_info(repo, revision=revision)
    except Exception as e:  # GatedRepoError / RepositoryNotFoundError / 401 ...
        raise SystemExit(
            f"Không đọc được {repo}: {type(e).__name__}: {e}\n"
            "-> Kiểm tra: (1) đã bấm đồng ý điều khoản trên trang dataset bằng tài khoản HF và được duyệt chưa; "
            "(2) secret HF_TOKEN (quyền read) đã bật cho notebook chưa.") from None
    return HfFileSystem(), f"datasets/{repo}@{info.sha}", info.sha


def list_files(fs, root: str) -> list[dict]:
    out = []
    for path, info in fs.find(root, detail=True).items():
        if info.get("type", "file") != "file":
            continue
        if path.startswith(root + "/"):
            rel = path[len(root) + 1:]
        else:  # HfFileSystem có bản trả đường dẫn không kèm "@<sha>"
            base = root.split("@")[0]
            if not path.startswith(base + "/"):
                raise ValueError(f"đường dẫn lạ {path!r} (root {root!r})")
            rel = path[len(base) + 1:]
        out.append({"path": path, "rel": rel, "size": int(info.get("size") or 0),
                    "ext": os.path.splitext(rel)[1].lower()})
    return sorted(out, key=lambda r: r["rel"])


def _dir(rel: str, depth: int = 2) -> str:
    parts = rel.split("/")[:-1]
    return "/".join(parts[:depth]) or "."


# ---------------------------------------------------------------- parquet
def _is_float_list(t) -> bool:
    import pyarrow as pa
    return (pa.types.is_list(t) or pa.types.is_large_list(t)) and pa.types.is_floating(t.value_type)


def _is_heavy(t) -> bool:
    """Kiểu có thể chứa dữ liệu audio (list / binary, kể cả lồng trong struct) -> không bao giờ đọc làm metadata."""
    import pyarrow as pa
    if pa.types.is_struct(t):
        return any(_is_heavy(c.type) for c in t)
    return (pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_binary(t)
            or pa.types.is_large_binary(t))


def audio_field(schema) -> tuple[str | None, str | None]:
    """(tên cột audio, kiểu): struct {bytes, path} (HF Audio, file nén) | struct {array, sampling_rate}
    (HF Audio đã giải mã, vd VSASV bản HF) | binary | array (list số)."""
    import pyarrow as pa
    cands = []
    for f in schema:
        t = f.type
        if pa.types.is_struct(t) and any(c.name == "bytes" for c in t):
            cands.append((0, f.name, "struct_bytes"))
        elif pa.types.is_struct(t) and any(c.name == "array" and _is_float_list(c.type) for c in t):
            cands.append((0, f.name, "struct_array"))
        elif pa.types.is_binary(t) or pa.types.is_large_binary(t):
            cands.append((1, f.name, "binary"))
        elif _is_float_list(t):
            cands.append((2, f.name, "array"))
    if not cands:
        return None, None
    cands.sort(key=lambda c: (c[0], c[1] != "audio"))
    return cands[0][1], cands[0][2]


def parquet_footer(fs, f: dict) -> dict:
    import pyarrow.parquet as pq
    with fs.open(f["path"], "rb", block_size=2 ** 20) as fh:
        pf = pq.ParquetFile(fh)
        md, schema = pf.metadata, pf.schema_arrow
        acol, akind = audio_field(schema)
        audio_bytes = 0
        if acol is not None:
            for i in range(md.num_row_groups):
                rg = md.row_group(i)
                for j in range(rg.num_columns):
                    c = rg.column(j)
                    if c.path_in_schema.split(".")[0] == acol:
                        audio_bytes += c.total_compressed_size
        return {"rel": f["rel"], "dir": _dir(f["rel"]), "size": f["size"], "rows": md.num_rows,
                "row_groups": md.num_row_groups, "audio_col": acol, "audio_kind": akind,
                "audio_bytes": audio_bytes, "schema": str(schema)}


def read_meta(fs, f: dict, acol: str | None, akind: str | None) -> pd.DataFrame:
    """Mọi cột nhẹ (không list / binary) trừ audio; với struct audio lấy thêm trường nhẹ của nó
    (`path` của {bytes, path}, `sampling_rate` của {array, sampling_rate}). Không bao giờ đọc mẫu audio."""
    import pyarrow.parquet as pq
    with fs.open(f["path"], "rb", block_size=2 ** 20) as fh:
        pf = pq.ParquetFile(fh)
        schema = pf.schema_arrow
        cols = [c.name for c in schema if c.name != acol and not _is_heavy(c.type)]
        if acol is not None and akind in ("struct_bytes", "struct_array"):
            cols += [f"{acol}.{c.name}" for c in schema.field(acol).type if not _is_heavy(c.type)]
        n = pf.metadata.num_rows
        t = pf.read(columns=cols) if cols else None
    if t is None:
        df = pd.DataFrame({"_row": np.arange(n)})
    else:
        df = t.flatten().to_pandas()  # struct -> "<cột>.<trường>"
        df.insert(0, "_row", np.arange(len(df)))
    df.insert(0, "_parquet", f["rel"])
    return df


def int16_check(x: np.ndarray) -> dict:
    """Mẫu float có đúng là int16 / 32768 không (đổi về int16 không mất gì -> load_audio(.npy) khớp)."""
    if x.size == 0:
        return {"int16_exact": False, "peak": 0.0}
    y = x.astype(np.float64) * 32768.0
    exact = bool(np.all(y == np.round(y)) and y.min() >= -32768 and y.max() <= 32767)
    return {"int16_exact": exact, "peak": float(np.abs(x).max())}


def get_retry(fs, rpath: str, lpath: str, rel: str, tries: int = 3) -> None:
    """Tải trọn một file, thử lại khi lỗi mạng (chờ 10 s, 20 s ...)."""
    import time
    for k in range(1, tries + 1):
        try:
            fs.get_file(rpath, lpath)
            return
        except Exception as e:
            print(f"  tải {rel} lỗi lần {k}/{tries}: {type(e).__name__}: {e}", flush=True)
            if k == tries:
                raise
            time.sleep(10 * k)


class open_local:
    """Đường dẫn local của file: local -> chính nó; HF -> tải TRỌN file về /tmp (thử lại), xoá khi xong.
    Tải một mạch bền hơn nhiều so với hàng trăm request range khi pyarrow đọc row group qua mạng."""

    def __init__(self, fs, f: dict, tries: int = 3):
        self.fs, self.f, self.tries, self.tmp = fs, f, tries, None

    def __enter__(self) -> str:
        import tempfile
        protos = self.fs.protocol if isinstance(self.fs.protocol, (tuple, list)) else (self.fs.protocol,)
        if "file" in protos:
            return self.f["path"]
        fd, self.tmp = tempfile.mkstemp(suffix=".parquet")
        os.close(fd)
        get_retry(self.fs, self.f["path"], self.tmp, self.f["rel"], self.tries)
        return self.tmp

    def __exit__(self, *exc):
        if self.tmp and os.path.exists(self.tmp):
            os.remove(self.tmp)


def sample_audio(fs, f: dict, acol: str, akind: str, n_rows: int,
                 sr_col: str | None) -> tuple[list[dict], int, float]:
    """Đọc TRỌN row group 0 của cột audio. Trả (bản ghi từng dòng, byte nén của cột audio trong row group 0,
    tổng giây của row group 0): byte / giây đúng như parquet lưu -> ước lượng giờ audio cả bộ từ footer.
    n_rows > 0: chỉ giữ n_rows bản ghi đầu (tỉ lệ vẫn tính trên cả row group)."""
    import pyarrow.parquet as pq
    out = []
    with open_local(fs, f) as path, open(path, "rb") as fh:
        pf = pq.ParquetFile(fh)
        if pf.metadata.num_row_groups == 0:
            return out, 0, 0.0
        rg = pf.metadata.row_group(0)
        rg_bytes = sum(rg.column(j).total_compressed_size for j in range(rg.num_columns)
                       if rg.column(j).path_in_schema.split(".")[0] == acol)
        t = pf.read_row_group(0, columns=[acol] + ([sr_col] if sr_col else []))
    col = t.column(acol).combine_chunks()
    if akind in ("struct_array", "array"):
        # numpy trên buffer arrow, không đổi sang list Python (row group có thể vài trăm MB)
        lst = col.field("array") if akind == "struct_array" else col
        offs = lst.offsets.to_numpy()
        vals = lst.values.to_numpy(zero_copy_only=False)
        if akind == "struct_array" and col.type.get_field_index("sampling_rate") >= 0:
            srs = col.field("sampling_rate").to_numpy(zero_copy_only=False)
        elif sr_col:
            srs = t.column(sr_col).to_numpy()
        else:
            srs = [None] * len(col)
        for i in range(len(col)):
            x = vals[offs[i]:offs[i + 1]]
            sr = int(srs[i]) if srs[i] is not None else None
            rec = {"_parquet": f["rel"], "_row": i, "format": akind, "subtype": str(lst.type.value_type),
                   "samplerate": sr, "channels": 1, "n_samples": len(x),
                   "duration": (len(x) / sr) if sr else None, "n_bytes": None}
            rec.update(int16_check(x))
            out.append(rec)
    else:
        for i, v in enumerate(col.to_pylist()):
            rec = {"_parquet": f["rel"], "_row": i}
            b = v["bytes"] if akind == "struct_bytes" else v
            if akind == "struct_bytes":
                rec["path"] = v.get("path")
            try:
                if b is None:
                    raise ValueError("bytes rỗng (audio chỉ có path?)")
                info = sf.info(io.BytesIO(b))
                rec.update(format=info.format, subtype=info.subtype, samplerate=info.samplerate,
                           channels=info.channels, n_samples=info.frames,
                           duration=info.frames / info.samplerate, n_bytes=len(b))
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            out.append(rec)
    secs = sum(r.get("duration") or 0 for r in out)
    return (out[:n_rows] if n_rows else out), rg_bytes, secs


def pick_spread(items: list, k: int) -> list:
    """k phần tử rải đều (đầu, cuối, giữa) — để mẫu audio không chỉ từ một shard."""
    if len(items) <= k:
        return list(items)
    idx = sorted({round(i * (len(items) - 1) / (k - 1)) for i in range(k)}) if k > 1 else [0]
    return [items[i] for i in idx]


# ---------------------------------------------------------------- tóm tắt metadata
def profile_columns(meta: pd.DataFrame) -> dict:
    prof = {}
    for c in meta.columns:
        if c == "_row":
            continue
        s = meta[c]
        try:
            nun = int(s.nunique(dropna=True))
        except TypeError:  # list / dict trong ô
            s = s.astype(str)
            nun = int(s.nunique(dropna=True))
        p = {"dtype": str(s.dtype), "n_null": int(s.isna().sum()), "nunique": nun}
        if nun <= LOWCARD:
            p["value_counts"] = {str(k): int(v) for k, v in s.value_counts(dropna=False).items()}
        else:
            vc = s.value_counts()
            p["examples"] = [str(x) for x in s.dropna().unique()[:8]]
            p["rows_per_value"] = {"min": int(vc.min()), "median": float(vc.median()), "max": int(vc.max())}
        prof[c] = p
    return prof


def crosstabs(meta: pd.DataFrame) -> dict:
    """Mọi cặp cột ít giá trị (gồm `_dir`): nhãn × attack, split × nhãn... để thấy cấu trúc."""
    low = [c for c in meta.columns if c not in ("_row", "_parquet")
           and meta[c].astype(str).nunique() <= min(LOWCARD, 20)]
    out = {}
    for i, a in enumerate(low):
        for b in low[i + 1:]:
            ct = pd.crosstab(meta[a].astype(str), meta[b].astype(str))
            out[f"{a} x {b}"] = {r: {k: int(v) for k, v in row.items() if v} for r, row in ct.iterrows()}
    return out


def speaker_like(meta: pd.DataFrame) -> dict:
    """Cột có nhiều giá trị (ứng viên speaker_id): số giá trị chung giữa các `_dir` (bắt chồng người nói)."""
    out = {}
    dirs = meta["_dir"].astype(str)
    for c in meta.columns:
        if c in ("_row", "_parquet", "_dir"):
            continue
        s = meta[c].astype(str)
        nun = s.nunique()
        if not (LOWCARD < nun <= 0.5 * len(meta)):
            continue
        sets = {d: set(s[dirs == d]) for d in sorted(dirs.unique())}
        names = list(sets)
        out[c] = {"nunique": int(nun),
                  "per_dir": {d: len(v) for d, v in sets.items()},
                  "overlap": {f"{a} & {b}": len(sets[a] & sets[b])
                              for i, a in enumerate(names) for b in names[i + 1:]}}
    return out


def _speaker_cols(meta: pd.DataFrame) -> list[str]:
    return [c for c in meta.columns if c not in ("_row", "_parquet", "_dir")
            and LOWCARD < meta[c].astype(str).nunique() <= 0.5 * len(meta)]


def _low_cols(meta: pd.DataFrame) -> list[str]:
    return [c for c in meta.columns if c not in ("_row", "_parquet")
            and meta[c].astype(str).nunique() <= min(LOWCARD, 20)]


def group_stats(meta: pd.DataFrame) -> dict:
    """Với mỗi ứng viên người nói S và mỗi cột ít giá trị C (vd utt_type): theo từng giá trị của C, bao nhiêu
    người nói, mỗi người nói bao nhiêu dòng -> chọn K cho lấy mẫu phân tầng, thấy người nói nào thiếu loại nào."""
    out = {}
    for sc in _speaker_cols(meta):
        s = meta[sc].astype(str)
        per_spk = s.value_counts()
        d = {"rows_per_speaker": _stats([float(v) for v in per_spk.values]),
             "quantiles_rows_per_speaker": {str(q): float(per_spk.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}}
        for lc in _low_cols(meta):
            g = {}
            for v, sub in meta.groupby(meta[lc].astype(str)):
                vc = sub[sc].astype(str).value_counts()
                g[v] = {"rows": int(len(sub)), "speakers": int(len(vc)),
                        "rows_per_speaker": _stats([float(x) for x in vc.values])}
            d[f"by_{lc}"] = g
            n_types = meta.groupby(s)[lc].nunique()
            d[f"speakers_by_n_{lc}"] = {str(k): int(v) for k, v in n_types.value_counts().sort_index().items()}
        out[sc] = d
    return out


def path_prefix_match(meta: pd.DataFrame) -> dict:
    """Cột kiểu đường dẫn (vd `file` = idXXXXX/00000.wav): thư mục đầu có trùng cột người nói không."""
    out = {}
    for pc in meta.columns:
        if pc.startswith("_") or not (meta[pc].dtype == object or pd.api.types.is_string_dtype(meta[pc])):
            continue
        v = meta[pc].astype(str)
        if v.str.contains("/").mean() < 0.9:
            continue
        pre = v.str.split("/").str[0]
        out[pc] = {"n_prefix": int(pre.nunique()),
                   "match": {sc: float((pre == meta[sc].astype(str)).mean()) for sc in _speaker_cols(meta)
                             if sc != pc}}
    return out


def _stats(xs: list[float]) -> dict | None:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "min": min(xs), "median": statistics.median(xs),
            "mean": statistics.fmean(xs), "max": max(xs)}


# ---------------------------------------------------------------- main
def inspect(args) -> dict:
    os.makedirs(args.out_dir, exist_ok=True)
    fs, root, sha = open_fs(args.repo, args.revision, args.local_dir)
    print(f"nguồn: {args.local_dir or args.repo}  revision sha: {sha}", flush=True)
    files = list_files(fs, root)
    if not files:
        raise SystemExit(f"không thấy file nào dưới {root}")
    by_ext = defaultdict(lambda: [0, 0])
    by_dir = defaultdict(lambda: [0, 0])
    for f in files:
        by_ext[f["ext"] or "(none)"][0] += 1
        by_ext[f["ext"] or "(none)"][1] += f["size"]
        by_dir[_dir(f["rel"])][0] += 1
        by_dir[_dir(f["rel"])][1] += f["size"]
    total = sum(f["size"] for f in files)
    print(f"{len(files)} file, {total / 1e9:.2f} GB")
    for e, (n, b) in sorted(by_ext.items(), key=lambda kv: -kv[1][1]):
        print(f"  {e:8s} {n:6d} file  {b / 1e9:8.2f} GB")

    # 1. file nhỏ
    small = [f for f in files if f["ext"] in SMALL_EXT and f["size"] <= args.max_small_mb * 2 ** 20]
    small_failed = []
    for f in small:
        dst = os.path.join(args.out_dir, "raw", *f["rel"].split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            get_retry(fs, f["path"], dst, f["rel"])
        except Exception as e:
            small_failed.append(f"{f['rel']}: {type(e).__name__}: {e}")
    print(f"tải {len(small)} file nhỏ vào raw/: {[f['rel'] for f in small][:20]}")

    # 2. footer parquet
    pqs = [f for f in files if f["ext"] == ".parquet"]
    if args.max_parquet:
        pqs = pqs[: args.max_parquet]
    with ThreadPoolExecutor(args.workers) as ex:
        foot = list(ex.map(lambda f: parquet_footer(fs, f), pqs))
    fdf = pd.DataFrame([{k: v for k, v in r.items() if k != "schema"} for r in foot])
    if len(fdf):
        fdf.to_csv(os.path.join(args.out_dir, "parquet_files.csv"), index=False)
    schemas = Counter(r["schema"] for r in foot)
    print(f"{len(pqs)} parquet, {int(fdf['rows'].sum()) if len(fdf) else 0} dòng, {len(schemas)} schema khác nhau")

    # 3. metadata mọi dòng
    meta = pd.DataFrame()
    if foot:
        with ThreadPoolExecutor(args.workers) as ex:
            parts = list(ex.map(lambda fr: read_meta(fs, fr[0], fr[1]["audio_col"], fr[1]["audio_kind"]),
                                zip(pqs, foot)))
        meta = pd.concat(parts, ignore_index=True)
        meta.insert(1, "_dir", meta["_parquet"].map(_dir))
        meta.to_csv(os.path.join(args.out_dir, "meta_all.csv.gz"), index=False)
        print(f"meta_all.csv.gz: {len(meta)} dòng, cột {list(meta.columns)}")

    # 4. mẫu audio: rải đều trong mỗi thư mục
    sample = []
    rg_bytes_tot, rg_secs_tot = 0, 0.0
    sample_failed = []
    groups = defaultdict(list)
    for f, r in zip(pqs, foot):
        if r["audio_col"]:
            groups[r["dir"]].append((f, r))
    jobs = [fr for g in groups.values() for fr in pick_spread(g, args.audio_files_per_dir)]
    for f, r in jobs:
        sr_col = next((c for c in ("sampling_rate", "sample_rate", "sr") if c in meta.columns), None) \
            if r["audio_kind"] == "array" else None
        try:
            recs, rb, rs = sample_audio(fs, f, r["audio_col"], r["audio_kind"], args.audio_rows, sr_col)
        except Exception as e:  # một file mẫu lỗi mạng không được làm mất cả lần khảo sát
            sample_failed.append(f"{f['rel']}: {type(e).__name__}: {e}")
            print(f"BỎ QUA mẫu audio {f['rel']}: {type(e).__name__}: {e}", flush=True)
            continue
        sample += recs
        rg_bytes_tot += rb
        rg_secs_tot += rs
        print(f"mẫu audio {f['rel']}: {len(recs)} dòng, row group 0 = {rb / 1e6:.1f} MB nén, {rs / 60:.1f} phút",
              flush=True)
    loose = [f for f in files if f["ext"] in AUDIO_EXT]  # audio để rời (không trong parquet), nếu có
    for f in pick_spread(loose, args.audio_files_per_dir * max(1, len({_dir(x["rel"]) for x in loose}))):
        rec = {"_parquet": None, "_row": None, "path": f["rel"]}
        try:
            with fs.open(f["path"], "rb") as fh:
                info = sf.info(io.BytesIO(fh.read()))
            rec.update(format=info.format, subtype=info.subtype, samplerate=info.samplerate, channels=info.channels,
                       n_samples=info.frames, duration=info.frames / info.samplerate, n_bytes=f["size"])
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        sample.append(rec)
    sdf = pd.DataFrame(sample)
    for c in ("error", "format", "subtype", "samplerate", "channels", "duration", "n_bytes", "int16_exact"):
        if c not in sdf:
            sdf[c] = None
    if len(sdf):
        sdf.to_csv(os.path.join(args.out_dir, "audio_sample.csv"), index=False)
    ok = sdf[sdf["error"].isna()]

    # 5. ước lượng dung lượng
    warnings = []
    est = {}
    hours = 0.0
    if rg_secs_tot > 0:  # parquet: byte nén cột audio (footer, cả bộ) / tỉ lệ byte nén mỗi giây (row group mẫu)
        bps = rg_bytes_tot / rg_secs_tot
        est["parquet"] = {"bytes_per_sec": bps, "audio_bytes_total": int(fdf["audio_bytes"].sum()),
                          "sample_minutes": rg_secs_tot / 60}
        hours += est["parquet"]["audio_bytes_total"] / bps / 3600
    loose_ok = ok[ok["_parquet"].isna()] if len(ok) else ok
    if len(loose_ok) and loose_ok["duration"].sum() > 0:  # audio để rời: byte file / giây
        bps = float(loose_ok["n_bytes"].sum() / loose_ok["duration"].sum())
        hours += sum(f["size"] for f in loose) / bps / 3600
    if hours:
        est.update(hours_est=hours, npy_int16_gb_est=hours * 3600 * NPY_BYTES_PER_SEC / 1e9,
                   note="ước lượng từ row group mẫu; tỉ lệ nén khác nhau giữa các file nên lệch vài %")
        print(f"ước lượng: {hours:.0f} giờ audio -> .npy int16 ~{est['npy_int16_gb_est']:.0f} GB")
    arr = ok[ok["int16_exact"].notna()] if len(ok) else ok
    if len(arr) and not arr["int16_exact"].astype(bool).all():
        warnings.append(f"{int((~arr['int16_exact'].astype(bool)).sum())}/{len(arr)} mẫu float KHÔNG đúng int16/32768 "
                        "-> đổi sang int16 sẽ làm tròn (xem audio_sample.csv)")
    if len(ok):
        srs = Counter(ok["samplerate"].dropna().astype(int))
        chs = Counter(ok["channels"].dropna().astype(int))
        if set(srs) != {16000}:
            warnings.append(f"sample rate không chỉ 16 kHz: {dict(srs)} -> cần quyết định resample (đổi quy ước? báo B)")
        if set(chs) != {1}:
            warnings.append(f"có file nhiều kênh: {dict(chs)}")
    if len(sdf) and "error" in sdf and sdf["error"].notna().any():
        warnings.append(f"{int(sdf['error'].notna().sum())} mẫu audio không giải mã được (xem audio_sample.csv)")
    if small_failed:
        warnings.append(f"không tải được {len(small_failed)} file nhỏ: {small_failed}")
    if sample_failed:
        warnings.append(f"{len(sample_failed)}/{len(jobs)} parquet mẫu không đọc được (mạng?): {sample_failed}")
    if len(schemas) > 1:
        warnings.append(f"{len(schemas)} schema parquet khác nhau (xem schemas trong JSON)")
    if len(fdf) and fdf["audio_col"].isna().any():
        warnings.append(f"{int(fdf['audio_col'].isna().sum())} parquet không có cột audio nhận ra được")

    res = {
        "source": args.local_dir or args.repo, "revision_sha": sha,
        "n_files": len(files), "total_gb": total / 1e9,
        "by_ext": {e: {"files": n, "gb": b / 1e9} for e, (n, b) in by_ext.items()},
        "by_dir": {d: {"files": n, "gb": b / 1e9} for d, (n, b) in sorted(by_dir.items())},
        "small_files": [f["rel"] for f in small],
        "parquet": {
            "n_files": len(pqs),
            "rows_total": int(fdf["rows"].sum()) if len(fdf) else 0,
            "rows_per_dir": {d: int(v) for d, v in fdf.groupby("dir")["rows"].sum().items()} if len(fdf) else {},
            "schemas": [{"n_files": n, "schema": s} for s, n in schemas.most_common()],
        },
        "columns": profile_columns(meta) if len(meta) else {},
        "crosstabs": crosstabs(meta) if len(meta) else {},
        "speaker_like_overlap": speaker_like(meta) if len(meta) else {},
        "group_stats": group_stats(meta) if len(meta) else {},
        "path_prefix_match": path_prefix_match(meta) if len(meta) else {},
        "audio_sample": {
            "n": int(len(sdf)), "n_error": int(sdf["error"].notna().sum()) if "error" in sdf else 0,
            "format": dict(Counter(ok["format"].dropna())) if len(ok) else {},
            "subtype": dict(Counter(ok["subtype"].dropna())) if "subtype" in ok else {},
            "samplerate": {str(k): v for k, v in Counter(ok["samplerate"].dropna().astype(int)).items()}
            if len(ok) else {},
            "channels": {str(k): v for k, v in Counter(ok["channels"].dropna().astype(int)).items()}
            if len(ok) else {},
            "duration_sec": _stats(list(ok["duration"])) if len(ok) else None,
            "int16_exact": {"n": int(len(arr)), "n_exact": int(arr["int16_exact"].astype(bool).sum())}
            if len(arr) else None,
            "peak": _stats([float(x) for x in arr["peak"]]) if len(arr) and "peak" in arr else None,
        },
        "estimate": est,
        "warnings": warnings,
    }
    with open(os.path.join(args.out_dir, "vsasv_inspect.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1, default=str)
    for w in warnings:
        print("CẢNH BÁO:", w)
    print("xong ->", args.out_dir)
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Khảo sát VSASV (HF 2024) — chỉ đọc")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=None, help="nhánh/sha trên HF; None = main (sha thật ghi vào JSON)")
    ap.add_argument("--local_dir", default=None, help="đọc thư mục local thay vì HF")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--audio_files_per_dir", type=int, default=3)
    ap.add_argument("--audio_rows", type=int, default=0,
                    help="số bản ghi giữ lại mỗi parquet mẫu (0 = cả row group 0)")
    ap.add_argument("--max_small_mb", type=float, default=50)
    ap.add_argument("--max_parquet", type=int, default=None, help="chỉ đọc N parquet đầu (thử nhanh)")
    ap.add_argument("--workers", type=int, default=8)
    return inspect(ap.parse_args(argv))


if __name__ == "__main__":
    main()
