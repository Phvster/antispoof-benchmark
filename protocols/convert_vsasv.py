"""VSASV bản HF 2024 -> protocol chung + chia người nói + pool train — DÙNG CHUNG.

Quy ước: tài liệu quy ước, mục "[A] Quy ước cho VSASV bản HF 2024" (B duyệt 09/12/2026).
VSASV (Hoang et al., Interspeech 2024), repo HF `hustep-lab/VSASV-Dataset` (gated), ghim revision REVISION.

Input: meta_all.csv.gz do `tools/inspect_vsasv.py` sinh (mỗi dòng parquet: `_parquet`, `_row`, `file`, `label`,
`utt_type`, `audio.sampling_rate`; KHÔNG có audio). Cột `label` của HF là MÃ NGƯỜI NÓI; thật/giả nằm ở `utt_type`.

Chia tập (theo người nói, tất định):
- 3 nhóm người nói rời nhau theo tập loại câu của họ: G1 = {bonafide, voice_conversion, adversarial_attack},
  G2 = {bonafide, replay}, G3 = {bonafide}. Nhóm khác -> lỗi (dữ liệu đã đổi).
- Một rng `default_rng(42)` dùng chung, đi lần lượt G1, G2, G3. Trong mỗi nhóm: xếp người nói theo (số câu, mã);
  test: mỗi khối 5 người liên tiếp rút 1 (khối cuối thiếu người: chỉ rút với xác suất len/5); dev: như vậy với
  khối 10 trên số người còn lại. Còn lại -> train.
- Pool train: mỗi (người nói train, loại câu) chọn ngẫu nhiên tối đa K_BONA = 40 câu thật / K_SPOOF = 200 câu mỗi loại
  giả, rng `default_rng([42, crc32("<người nói>/<utt_type>")])` (không phụ thuộc thứ tự dòng). Dev / test giữ đủ.

Output (--out_dir):
  vsasv_speakers.csv     speaker_id,group,split,n_utts   (danh sách người nói từng tập — commit vào repo)
  vsasv_train.csv        toàn bộ câu của người nói train (cho learning curve / đổi K sau này)
  vsasv_trainpool.csv    pool train (dùng để train)
  vsasv_dev.csv          dev (chọn checkpoint)
  vsasv_test.csv         test (subset ghi "eval"), tên test trong file điểm: vsasvtest
  vsasv_testmatched.csv  test, chỉ người nói G1 + G2; tên test: vsasvtestmatched (lọc từ điểm vsasvtest)
  vsasv_source.csv       file_id -> _parquet, _row, file, utt_type, sampling_rate (cho tools/decode_vsasv.py)
Protocol: file_id,speaker_id,label,attack_id,subset; label bonafide -> 1, giả -> 0 (quy ước chốt 26/11);
attack_id: "-" / vc / ap / replay. file_id = `file` bỏ ".wav", "/" -> "-" (vd id00000-bonafide-00012).

Ví dụ:
  python -m protocols.convert_vsasv --meta runs/meta_all.csv.gz --out_dir protocols
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import zlib

import numpy as np
import pandas as pd

import common  # noqa: F401  (stdout UTF-8 trên console Windows)
from common.data import COLUMNS, md5sum, read_protocol

REPO = "hustep-lab/VSASV-Dataset"
REVISION = "92de668616780ed4f3d7f58a82262f82b56b4557"
SEED = 42
TEST_BLOCK, DEV_BLOCK = 5, 10      # 20% người nói -> test; 10% số còn lại -> dev
K_BONA, K_SPOOF = 40, 200          # pool train: tối đa câu / (người nói, loại)

ATTACK = {"bonafide": "-", "voice_conversion": "vc", "adversarial_attack": "ap", "replay": "replay"}
GROUPS = {  # tập loại câu của người nói -> nhóm (thứ tự G1, G2, G3 = thứ tự dùng rng)
    "G1": frozenset({"bonafide", "voice_conversion", "adversarial_attack"}),
    "G2": frozenset({"bonafide", "replay"}),
    "G3": frozenset({"bonafide"}),
}
SAMPLE_RATE = {"bonafide": 16000, "voice_conversion": 40000, "adversarial_attack": 16000, "replay": 16000}
MATCHED_GROUPS = ("G1", "G2")

# Số liệu của revision REVISION (khảo sát 08/12/2026, bảng trong tài liệu quy ước). Sai -> dừng.
EXPECTED_TOTAL = {"rows": 220963, "speakers": 1141}
EXPECTED_SPEAKERS = {  # (split, group) -> số người nói
    ("train", "G1"): 103, ("train", "G2"): 13, ("train", "G3"): 704,
    ("dev", "G1"): 12, ("dev", "G2"): 2, ("dev", "G3"): 78,
    ("test", "G1"): 29, ("test", "G2"): 4, ("test", "G3"): 196,
}
EXPECTED_UTTS = {  # protocol -> {attack_id: số câu}
    "train": {"-": 71547, "vc": 40414, "ap": 40414, "replay": 520},
    "trainpool": {"-": 23320, "vc": 11040, "ap": 11040, "replay": 520},
    "dev": {"-": 7403, "vc": 6984, "ap": 6984, "replay": 80},
    "test": {"-": 19355, "vc": 13551, "ap": 13551, "replay": 160},
}
OUT_FILES = {"train": "vsasv_train.csv", "trainpool": "vsasv_trainpool.csv", "dev": "vsasv_dev.csv",
             "test": "vsasv_test.csv", "testmatched": "vsasv_testmatched.csv"}
SUBSET = {"train": "train", "trainpool": "train", "dev": "dev", "test": "eval", "testmatched": "eval"}
FILE_RE = re.compile(r"^[A-Za-z0-9_]+(/[A-Za-z0-9_]+)*\.wav$")


def file_id_of(path: str) -> str:
    if not FILE_RE.match(path):
        raise ValueError(f"tên file lạ {path!r}")
    return path[:-len(".wav")].replace("/", "-")


def load_meta(path: str) -> pd.DataFrame:
    m = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = ["_parquet", "_row", "file", "label", "utt_type", "audio.sampling_rate"]
    miss = [c for c in need if c not in m.columns]
    if miss:
        raise ValueError(f"{path}: thiếu cột {miss} (cần meta_all.csv.gz của tools/inspect_vsasv.py)")
    m = m[need].rename(columns={"label": "speaker_id", "audio.sampling_rate": "sampling_rate"})
    m["_row"] = m["_row"].astype(int)
    m["sampling_rate"] = m["sampling_rate"].astype(int)
    bad = sorted(set(m["utt_type"]) - set(ATTACK))
    if bad:
        raise ValueError(f"utt_type lạ {bad}")
    m["file_id"] = m["file"].map(file_id_of)
    if m["file_id"].duplicated().any():
        raise ValueError(f"file_id trùng, vd {m.loc[m['file_id'].duplicated(), 'file'].iloc[0]}")
    first = m["file"].str.split("/").str[0]
    if (first != m["speaker_id"]).any():
        i = (first != m["speaker_id"]).idxmax()
        raise ValueError(f"thư mục đầu của file khác mã người nói: {m.at[i, 'file']} vs {m.at[i, 'speaker_id']}")
    sr_exp = m["utt_type"].map(SAMPLE_RATE)
    if (m["sampling_rate"] != sr_exp).any():
        i = (m["sampling_rate"] != sr_exp).idxmax()
        raise ValueError(f"sample rate lạ: {m.at[i, 'file']} {m.at[i, 'sampling_rate']} Hz ({m.at[i, 'utt_type']})")
    return m


def speaker_groups(m: pd.DataFrame) -> pd.Series:
    types = m.groupby("speaker_id")["utt_type"].agg(frozenset)
    inv = {v: k for k, v in GROUPS.items()}
    bad = types[~types.isin(list(inv))]
    if len(bad):
        raise ValueError(f"người nói có tập loại câu lạ, vd {bad.index[0]}: {sorted(bad.iloc[0])}")
    return types.map(inv)


def _block_pick(spks: list[str], size: pd.Series, block: int, rng: np.random.Generator) -> list[str]:
    spks = sorted(spks, key=lambda s: (size[s], s))
    pick = []
    for i in range(0, len(spks), block):
        blk = spks[i:i + block]
        if len(blk) == block or rng.random() < len(blk) / block:
            pick.append(blk[rng.integers(len(blk))])
    return pick


def split_speakers(m: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    grp = speaker_groups(m)
    size = m.groupby("speaker_id").size()
    rng = np.random.default_rng(seed)
    rows = []
    for g in GROUPS:  # G1, G2, G3: thứ tự cố định (rng dùng chung)
        spks = sorted(grp[grp == g].index)
        test = set(_block_pick(spks, size, TEST_BLOCK, rng))
        rest = [s for s in spks if s not in test]
        dev = set(_block_pick(rest, size, DEV_BLOCK, rng))
        rows += [{"speaker_id": s, "group": g, "split": "test" if s in test else "dev" if s in dev else "train",
                  "n_utts": int(size[s])} for s in spks]
    return pd.DataFrame(rows).sort_values("speaker_id", kind="stable").reset_index(drop=True)


def make_pool(train: pd.DataFrame, seed: int = SEED, k_bona: int = K_BONA, k_spoof: int = K_SPOOF) -> pd.DataFrame:
    keep = []
    for (spk, typ), g in train.groupby(["speaker_id", "utt_type"], sort=True):
        k = k_bona if typ == "bonafide" else k_spoof
        idx = g.sort_values("file_id", kind="stable").index.to_numpy()  # không phụ thuộc thứ tự dòng
        if len(idx) > k:
            rng = np.random.default_rng([seed, zlib.crc32(f"{spk}/{typ}".encode())])
            idx = np.sort(rng.choice(idx, size=k, replace=False))
        keep.append(idx)
    return train.loc[np.sort(np.concatenate(keep))]


def to_protocol(df: pd.DataFrame, subset: str) -> pd.DataFrame:
    return pd.DataFrame({"file_id": df["file_id"], "speaker_id": df["speaker_id"],
                         "label": (df["utt_type"] == "bonafide").astype(int), "attack_id": df["utt_type"].map(ATTACK),
                         "subset": subset})[COLUMNS]


def write_csv(df: pd.DataFrame, path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)


def build(m: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    spk = split_speakers(m)
    split = m["speaker_id"].map(spk.set_index("speaker_id")["split"])
    group = m["speaker_id"].map(spk.set_index("speaker_id")["group"])
    parts = {"train": m[split == "train"], "dev": m[split == "dev"], "test": m[split == "test"]}
    parts["trainpool"] = make_pool(parts["train"])
    parts["testmatched"] = m[(split == "test") & group.isin(MATCHED_GROUPS)]
    return spk, parts


def check(m: pd.DataFrame, spk: pd.DataFrame, protos: dict[str, pd.DataFrame]) -> list[str]:
    errs = []
    got = {"rows": len(m), "speakers": int(m["speaker_id"].nunique())}
    errs += [f"{k} = {got[k]}, kỳ vọng {v}" for k, v in EXPECTED_TOTAL.items() if got[k] != v]
    cnt = spk.groupby(["split", "group"]).size().to_dict()
    errs += [f"người nói {k} = {cnt.get(k, 0)}, kỳ vọng {v}" for k, v in EXPECTED_SPEAKERS.items() if cnt.get(k, 0) != v]
    for name, exp in EXPECTED_UTTS.items():
        c = protos[name]["attack_id"].value_counts().to_dict()
        if c != exp:
            errs.append(f"{name}: số câu theo attack {c}, kỳ vọng {exp}")
    return errs


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="VSASV bản HF 2024 -> protocol chung (chia người nói, pool train)")
    ap.add_argument("--meta", required=True, help="meta_all.csv.gz của tools/inspect_vsasv.py")
    ap.add_argument("--out_dir", default="protocols")
    ap.add_argument("--speakers_ref", default=None,
                    help="vsasv_speakers.csv đã commit: file sinh ra phải giống hệt (md5), khác -> dừng")
    ap.add_argument("--no_count_check", action="store_true", help="bỏ kiểm số liệu revision (chỉ cho dữ liệu giả)")
    args = ap.parse_args(argv)

    m = load_meta(args.meta)
    spk, parts = build(m)
    protos = {k: to_protocol(v, SUBSET[k]) for k, v in parts.items()}
    errs = check(m, spk, protos)
    if errs and not args.no_count_check:
        raise ValueError("Không khớp số liệu đã chốt (sai revision / meta thiếu?):\n  " + "\n  ".join(errs))

    os.makedirs(args.out_dir, exist_ok=True)
    out = {"speakers": os.path.join(args.out_dir, "vsasv_speakers.csv"),
           "source": os.path.join(args.out_dir, "vsasv_source.csv")}
    write_csv(spk, out["speakers"])
    src = m[["file_id", "_parquet", "_row", "file", "utt_type", "sampling_rate"]].sort_values(["_parquet", "_row"])
    write_csv(src, out["source"])
    for k, name in OUT_FILES.items():
        out[k] = os.path.join(args.out_dir, name)
        write_csv(protos[k], out[k])
        read_protocol(out[k])  # kiểm lại file vừa ghi

    # không rò người nói / file giữa train, dev, test
    sets = {k: set(protos[k]["speaker_id"]) for k in ("train", "dev", "test")}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        if sets[a] & sets[b]:
            raise ValueError(f"rò người nói giữa {a} và {b}: {sorted(sets[a] & sets[b])[:5]}")
    if not set(protos["trainpool"]["file_id"]) <= set(protos["train"]["file_id"]):
        raise ValueError("pool có file ngoài train")

    md5 = {k: md5sum(v) for k, v in out.items()}
    if args.speakers_ref:
        ref = md5sum(args.speakers_ref)
        if ref != md5["speakers"]:
            raise ValueError(f"vsasv_speakers.csv sinh ra (md5 {md5['speakers']}) khác bản đã commit "
                             f"{args.speakers_ref} (md5 {ref}) -> chia tập đã đổi, DỪNG")
        print(f"vsasv_speakers.csv khớp bản đã commit (md5 {ref})")
    print(f"meta {len(m)} dòng, {m['speaker_id'].nunique()} người nói; md5 meta {md5sum(args.meta)}")
    print(pd.crosstab(spk["split"], spk["group"], margins=True).to_string())
    for k in OUT_FILES:
        p = protos[k]
        c = p["attack_id"].value_counts().to_dict()
        print(f"{k:12s} rows={len(p):6d} speakers={p['speaker_id'].nunique():4d} "
              f"thật={c.get('-', 0):6d} vc={c.get('vc', 0):6d} ap={c.get('ap', 0):6d} replay={c.get('replay', 0):4d}"
              f"  md5 {md5[k]}")
    print(f"speakers     md5 {md5['speakers']}\nsource       md5 {md5['source']}")
    if errs:
        print("CẢNH BÁO (--no_count_check):\n  " + "\n  ".join(errs))
    return {"md5": md5, "errors": errs, "counts": {k: len(v) for k, v in protos.items()}}


if __name__ == "__main__":
    main()
