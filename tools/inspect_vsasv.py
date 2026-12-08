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
def audio_field(schema) -> tuple[str | None, str | None]:
    """(tên cột audio, kiểu): struct có `bytes` (kiểu HF Audio) | binary | array (list số)."""
    import pyarrow as pa
    cands = []
    for f in schema:
        t = f.type
        if pa.types.is_struct(t) and any(c.name == "bytes" for c in t):
            cands.append((0, f.name, "struct_bytes"))
        elif pa.types.is_binary(t) or pa.types.is_large_binary(t):
            cands.append((1, f.name, "binary"))
        elif (pa.types.is_list(t) or pa.types.is_large_list(t)) and pa.types.is_floating(t.value_type):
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
    """Mọi cột trừ dữ liệu audio; với struct kiểu HF Audio lấy thêm trường `path` (tên file gốc)."""
    import pyarrow.parquet as pq
    with fs.open(f["path"], "rb", block_size=2 ** 20) as fh:
        pf = pq.ParquetFile(fh)
        schema = pf.schema_arrow
        cols = [c.name for c in schema if c.name != acol]
        if akind == "struct_bytes" and any(c.name == "path" for c in schema.field(acol).type):
            cols.append(f"{acol}.path")
        n = pf.metadata.num_rows
        t = pf.read(columns=cols) if cols else None
    if t is None:
        df = pd.DataFrame({"_row": np.arange(n)})
    else:
        df = t.flatten().to_pandas()  # struct -> "<cột>.<trường>"
        df.insert(0, "_row", np.arange(len(df)))
    df.insert(0, "_parquet", f["rel"])
    return df


def sample_audio(fs, f: dict, acol: str, akind: str, n_rows: int, sr_col: str | None) -> list[dict]:
    """Giải mã header n_rows dòng đầu (chỉ đọc row group đầu tiên của cột audio)."""
    import pyarrow.parquet as pq
    out = []
    with fs.open(f["path"], "rb") as fh:
        pf = pq.ParquetFile(fh)
        cols = [acol] + ([sr_col] if sr_col else [])
        batch = next(pf.iter_batches(batch_size=n_rows, columns=cols), None)
    if batch is None:
        return out
    rows = batch.to_pylist()
    for i, r in enumerate(rows):
        rec = {"_parquet": f["rel"], "_row": i}
        v = r[acol]
        try:
            if akind == "array":
                sr = r.get(sr_col) if sr_col else None
                rec.update(format="array", samplerate=sr, channels=1, n_samples=len(v),
                           duration=(len(v) / sr) if sr else None, n_bytes=None)
            else:
                b = v["bytes"] if akind == "struct_bytes" else v
                if akind == "struct_bytes":
                    rec["path"] = v.get("path")
                if b is None:
                    rec["error"] = "bytes rỗng (audio chỉ có path?)"
                else:
                    info = sf.info(io.BytesIO(b))
                    rec.update(format=info.format, subtype=info.subtype, samplerate=info.samplerate,
                               channels=info.channels, n_samples=info.frames,
                               duration=info.frames / info.samplerate, n_bytes=len(b))
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        out.append(rec)
    return out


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
    for f in small:
        dst = os.path.join(args.out_dir, "raw", *f["rel"].split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        fs.get(f["path"], dst)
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
    groups = defaultdict(list)
    for f, r in zip(pqs, foot):
        if r["audio_col"]:
            groups[r["dir"]].append((f, r))
    jobs = [fr for g in groups.values() for fr in pick_spread(g, args.audio_files_per_dir)]
    for f, r in jobs:
        sr_col = next((c for c in ("sampling_rate", "sample_rate", "sr") if c in meta.columns), None) \
            if r["audio_kind"] == "array" else None
        sample += sample_audio(fs, f, r["audio_col"], r["audio_kind"], args.audio_rows, sr_col)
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
    for c in ("error", "format", "subtype", "samplerate", "channels", "duration", "n_bytes"):
        if c not in sdf:
            sdf[c] = None
    if len(sdf):
        sdf.to_csv(os.path.join(args.out_dir, "audio_sample.csv"), index=False)
    ok = sdf[sdf["error"].isna()]

    # 5. ước lượng dung lượng
    warnings = []
    est = {}
    if len(ok) and ok["n_bytes"].notna().any():
        bps = float(ok["n_bytes"].sum() / ok["duration"].sum())  # byte audio gốc / giây (mẫu)
        audio_bytes = int(fdf["audio_bytes"].sum()) + sum(f["size"] for f in loose)
        hours = audio_bytes / bps / 3600
        est = {"bytes_per_sec_sample": bps, "audio_bytes_total": audio_bytes, "hours_est": hours,
               "npy_int16_gb_est": hours * 3600 * NPY_BYTES_PER_SEC / 1e9,
               "note": "ước lượng từ mẫu; parquet nén lại byte audio nên có thể lệch vài %"}
        print(f"ước lượng: {hours:.0f} giờ audio -> .npy int16 ~{est['npy_int16_gb_est']:.0f} GB")
    if len(ok):
        srs = Counter(ok["samplerate"].dropna().astype(int))
        chs = Counter(ok["channels"].dropna().astype(int))
        if set(srs) != {16000}:
            warnings.append(f"sample rate không chỉ 16 kHz: {dict(srs)} -> cần quyết định resample (đổi quy ước? báo B)")
        if set(chs) != {1}:
            warnings.append(f"có file nhiều kênh: {dict(chs)}")
    if len(sdf) and "error" in sdf and sdf["error"].notna().any():
        warnings.append(f"{int(sdf['error'].notna().sum())} mẫu audio không giải mã được (xem audio_sample.csv)")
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
        "audio_sample": {
            "n": int(len(sdf)), "n_error": int(sdf["error"].notna().sum()) if "error" in sdf else 0,
            "format": dict(Counter(ok["format"].dropna())) if len(ok) else {},
            "subtype": dict(Counter(ok["subtype"].dropna())) if "subtype" in ok else {},
            "samplerate": {str(k): v for k, v in Counter(ok["samplerate"].dropna().astype(int)).items()}
            if len(ok) else {},
            "channels": {str(k): v for k, v in Counter(ok["channels"].dropna().astype(int)).items()}
            if len(ok) else {},
            "duration_sec": _stats(list(ok["duration"])) if len(ok) else None,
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
    ap.add_argument("--audio_rows", type=int, default=20)
    ap.add_argument("--max_small_mb", type=float, default=50)
    ap.add_argument("--max_parquet", type=int, default=None, help="chỉ đọc N parquet đầu (thử nhanh)")
    ap.add_argument("--workers", type=int, default=8)
    return inspect(ap.parse_args(argv))


if __name__ == "__main__":
    main()
