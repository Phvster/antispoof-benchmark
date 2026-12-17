"""Lọc file điểm theo một protocol con, đổi tên test — không chạy lại model.

Dùng cho VSASV: `vsasvtestmatched` = người nói G1 + G2 của test, lọc từ điểm `vsasvtest` (tài liệu quy ước, mục VSASV).
Mọi file_id của protocol con phải có trong file điểm gốc (thiếu -> lỗi). Giữ nguyên thứ tự dòng và chuỗi điểm gốc.

Ví dụ:
  python -m tools.subset_scores --scores scores/window/aasist_l_la19_vsasvtest_A0_seed0.txt \
      --protocol protocols/vsasv_testmatched.csv --test_name vsasvtestmatched
  -> scores/window/aasist_l_la19_vsasvtestmatched_A0_seed0.txt
"""
from __future__ import annotations

import argparse
import os

from common.data import read_protocol
from eval.score import parse_score_name


def subset(scores: str, protocol: str, test_name: str, out: str | None = None) -> str:
    if "_" in test_name:
        raise ValueError(f"tên test không được chứa '_': {test_name!r}")
    meta = parse_score_name(scores)
    keep = set(read_protocol(protocol)["file_id"])
    if out is None:
        name = f"{meta['model']}_{meta['train']}_{test_name}_{meta['aug']}_seed{meta['seed']}.txt"
        out = os.path.join(os.path.dirname(scores), name)
    if os.path.abspath(out) == os.path.abspath(scores):
        raise ValueError("file ra trùng file điểm gốc")
    lines, seen = [], set()
    with open(scores, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if parts and parts[0] in keep:
                lines.append(line if line.endswith("\n") else line + "\n")
                seen.add(parts[0])
    miss = keep - seen
    if miss:
        raise ValueError(f"file điểm thiếu {len(miss)} file_id của {protocol}, vd {sorted(miss)[0]!r}")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)
    print(f"{len(lines)} dòng -> {out}")
    return out


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(description="Lọc file điểm theo protocol con, đổi tên test")
    ap.add_argument("--scores", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--test_name", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    return subset(a.scores, a.protocol, a.test_name, a.out)


if __name__ == "__main__":
    main()
