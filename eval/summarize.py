"""Gộp kết quả nhiều seed thành MỘT dòng bảng kết quả (mean ± std, seed tốt nhất, md5).

Không tính lại metric: mỗi seed gọi nguyên `eval.score.score()` (script chấm chung), file này chỉ
gộp số. Quy ước dùng ở đây (chốt khi viết, xem PR):
- std là độ lệch chuẩn MẪU (ddof=1, chia n-1) — chuẩn khi báo kết quả nhiều seed.
- "Seed tốt nhất" chọn theo DEV EER (không nhìn tập test, đúng tinh thần "không dùng test để chọn").
  Bằng nhau -> seed nhỏ hơn.
- Mặc định BẮT BUỘC đủ seed 0, 1, 2; thiếu file nào là lỗi (không lặng lẽ tính trên ít seed hơn).
  Muốn xem kết quả tạm khi chưa đủ seed thì ghi rõ `--seeds 0 1`; dòng bảng sẽ ghi n = 2.

File điểm phải đúng quy ước: <scores_dir>/<mode>/<model>_<train>_<test>_<aug>_seed<k>.txt,
<mode> = window | full. Mỗi seed cần cả file điểm tập test lẫn tập dev (để có ngưỡng dev).

Dùng (ví dụ RawNet2, 2019 LA, chế độ cửa sổ):
  python -m eval.summarize --scores_dir scores --mode window \
      --model rawnet2 --train la19 --test la19eval --dev_test la19dev --aug A0 \
      --protocol <dir>/asvspoof2019_la_eval.csv --dev_protocol <dir>/asvspoof2019_la_dev.csv \
      --asv_scores <dir>/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt \
      --out_json results/rawnet2_la19_la19eval_A0_window.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from eval.score import align, eer_total, parse_score_name, read_scores, score

MODES = ("window", "full")
STD_DDOF = 1
# Các chỉ số gộp mean ± std (khóa trong kết quả của eval.score.score()).
METRICS = ("eer_percent", "min_tdcf", "dev_eer_percent",
           "false_alarm_at_dev_thr_percent", "miss_at_dev_thr_percent")


def _md5(path: str) -> str:
    from common.data import md5sum  # import ở đây: common.data cần torch
    return md5sum(path)


def score_path(scores_dir: str, mode: str, model: str, train: str, test: str, aug: str, seed) -> str:
    return os.path.join(scores_dir, mode, f"{model}_{train}_{test}_{aug}_seed{seed}.txt")


def mean_std(values: list) -> tuple:
    """(mean, std mẫu ddof=1). Một giá trị -> std = None (không ước lượng được độ dao động)."""
    a = np.asarray(values, dtype=np.float64)
    std = float(np.std(a, ddof=STD_DDOF)) if a.size > STD_DDOF else None
    return float(np.mean(a)), std


def summarize(scores_dir, mode, model, train, test, dev_test, aug, protocol, dev_protocol,
              asv_scores=None, seeds=(0, 1, 2)) -> dict:
    if mode not in MODES:
        raise ValueError(f"--mode phải là một trong {MODES}, có {mode!r}")
    if test.startswith("la19") and not asv_scores:
        raise ValueError("2019 LA bắt buộc báo min t-DCF: cần --asv_scores "
                         "(ASVspoof2019.LA.asv.eval.gi.trl.scores.txt)")
    seeds = [str(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"danh sách seed rỗng hoặc trùng: {seeds}")

    # Kiểm tra đủ file TRƯỚC khi chấm: báo một lần mọi file thiếu.
    files = {k: (score_path(scores_dir, mode, model, train, test, aug, k),
                 score_path(scores_dir, mode, model, train, dev_test, aug, k)) for k in seeds}
    # Quy ước chọn theo dev EER CHẾ ĐỘ CỬA SỔ -> chấm chế độ full vẫn chọn seed theo dev của window/.
    sel_dev = {k: score_path(scores_dir, "window", model, train, dev_test, aug, k) for k in seeds}
    missing = [p for pair in files.values() for p in pair if not os.path.isfile(p)]
    missing += [p for p in sel_dev.values() if p not in missing and not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError("thiếu file điểm (cần đủ test + dev cho mọi seed):\n  " + "\n  ".join(missing))
    for k, (p, _) in files.items():
        name = parse_score_name(p)  # tên ghép lại phải tách ngược ra đúng (vd model chứa '_')
        if (name["model"], name["train"], name["test"], name["aug"], name["seed"]) != (model, train, test, aug, k):
            raise ValueError(f"tên file điểm không tách ngược được đúng các trường: {p}")

    per_seed = {}
    for k, (p, dp) in files.items():
        r = score(p, protocol, asv_scores, dp, dev_protocol)
        per_seed[k] = {m: r[m] for m in METRICS if m in r}
        per_seed[k]["eer_per_attack_percent"] = r["eer_per_attack_percent"]

    metrics = [m for m in METRICS if all(m in per_seed[k] for k in seeds)]
    mean, std = {}, {}
    for m in metrics:
        mean[m], std[m] = mean_std([per_seed[k][m] for k in seeds])

    attacks = sorted(per_seed[seeds[0]]["eer_per_attack_percent"])
    att_mean, att_std = {}, {}
    for a in attacks:
        att_mean[a], att_std[a] = mean_std([per_seed[k]["eer_per_attack_percent"][a] for k in seeds])

    # Seed tốt nhất theo DEV EER chế độ cửa sổ; bằng nhau -> seed đứng trước (seed nhỏ hơn).
    if mode == "window":
        sel = {k: per_seed[k]["dev_eer_percent"] for k in seeds}
    else:
        from common.data import read_protocol
        dproto = read_protocol(dev_protocol)
        sel = {k: eer_total(*align(read_scores(sel_dev[k]), dproto)[:2])[0] for k in seeds}
    best = min(seeds, key=lambda k: (sel[k], seeds.index(k)))

    md5 = {"protocol": _md5(protocol), "dev_protocol": _md5(dev_protocol),
           "scores": {os.path.basename(p): _md5(p) for pair in files.values() for p in pair}}
    if asv_scores:
        md5["asv_scores"] = _md5(asv_scores)

    res = {
        "group": {"model": model, "train": train, "test": test, "dev_test": dev_test,
                  "aug": aug, "mode": mode},
        "seeds": seeds, "n_seeds": len(seeds), "std_ddof": STD_DDOF,
        "per_seed": per_seed, "mean": mean, "std": std,
        "eer_per_attack_mean_percent": att_mean, "eer_per_attack_std_percent": att_std,
        "best_seed_by_dev": best, "best_seed": per_seed[best],
        "best_seed_criterion": "dev EER, chế độ window",
        "selection_dev_eer_percent": sel,
        "md5": md5,
    }
    res["markdown_header"], res["markdown_row"] = markdown_row(res)
    res["markdown_attack_header"], res["markdown_attack_row"] = markdown_attack_row(res)
    return res


def markdown_attack_row(res: dict) -> tuple[str, str]:
    """(header, dòng) bảng phụ: EER % (mean ± std) của TỪNG attack — quy ước bắt buộc báo."""
    g, m, s = res["group"], res["eer_per_attack_mean_percent"], res["eer_per_attack_std_percent"]
    attacks = sorted(m)
    header = ("| Model | Test | Aug | Chế độ | " + " | ".join(attacks) + " |\n|"
              + "---|" * (4 + len(attacks)))
    row = (f"| {g['model']} | {g['test']} | {g['aug']} | {g['mode']} | "
           + " | ".join(_pm(m[a], s[a], 2) for a in attacks) + " |")
    return header, row


def _pm(mean, std, nd):
    return f"{mean:.{nd}f}" if std is None else f"{mean:.{nd}f} ± {std:.{nd}f}"


def markdown_row(res: dict) -> tuple[str, str]:
    """(header, dòng) markdown cho bảng kết quả. md5 rút gọn 8 ký tự; đủ md5 nằm trong JSON."""
    g, mean, std, b = res["group"], res["mean"], res["std"], res["best_seed"]
    has_tdcf = "min_tdcf" in mean
    att = res["eer_per_attack_mean_percent"]
    worst = max(att, key=att.get) if att else "-"
    cols = [
        ("Model", g["model"]), ("Train", g["train"]), ("Test", g["test"]), ("Aug", g["aug"]),
        ("Chế độ", g["mode"]), ("Seeds", f"{','.join(res['seeds'])} (n={res['n_seeds']})"),
        ("EER % (mean ± std)", _pm(mean["eer_percent"], std["eer_percent"], 2)),
        ("min t-DCF (mean ± std)", _pm(mean["min_tdcf"], std["min_tdcf"], 4) if has_tdcf else "-"),
        ("Báo nhầm giọng thật @ngưỡng dev %", _pm(mean["false_alarm_at_dev_thr_percent"],
                                                std["false_alarm_at_dev_thr_percent"], 2)),
        ("Lọt giọng giả @ngưỡng dev %", _pm(mean["miss_at_dev_thr_percent"],
                                          std["miss_at_dev_thr_percent"], 2)),
        ("Seed tốt nhất (theo dev): EER % / t-DCF",
         f"seed {res['best_seed_by_dev']}: {b['eer_percent']:.2f}"
         + (f" / {b['min_tdcf']:.4f}" if has_tdcf else "")),
        ("Attack khó nhất (mean EER %)", f"{worst} {att[worst]:.2f}" if att else "-"),
        ("md5 protocol test", res["md5"]["protocol"][:8]),
    ]
    header = "| " + " | ".join(c for c, _ in cols) + " |\n|" + "---|" * len(cols)
    row = "| " + " | ".join(v for _, v in cols) + " |"
    return header, row


def print_table(res: dict) -> None:
    g = res["group"]
    print(f"== {g['model']} | train {g['train']} | test {g['test']} (dev {g['dev_test']}) | "
          f"{g['aug']} | chế độ {g['mode']}")
    print(f"{'seed':>6} {'EER%':>8} {'t-DCF':>8} {'devEER%':>8} {'FA@dev%':>8} {'miss@dev%':>9}")
    for k in res["seeds"]:
        r = res["per_seed"][k]
        tdcf = f"{r['min_tdcf']:8.4f}" if "min_tdcf" in r else f"{'-':>8}"
        print(f"{k:>6} {r['eer_percent']:8.3f} {tdcf} {r['dev_eer_percent']:8.3f} "
              f"{r['false_alarm_at_dev_thr_percent']:8.3f} {r['miss_at_dev_thr_percent']:9.3f}")
    print(f"seed tốt nhất theo dev EER (chế độ window): {res['best_seed_by_dev']}  "
          f"(std mẫu, ddof={res['std_ddof']})")
    print("\n-- dòng bảng kết quả")
    print(res["markdown_header"])
    print(res["markdown_row"])
    print("\n-- EER % theo từng attack (mean ± std)")
    print(res["markdown_attack_header"])
    print(res["markdown_attack_row"])


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores_dir", required=True, help="thư mục chứa window/ và full/")
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True, help="vd la19")
    ap.add_argument("--test", required=True, help="vd la19eval")
    ap.add_argument("--dev_test", required=True, help="tên tập dev trong file điểm, vd la19dev")
    ap.add_argument("--aug", required=True, help="A0 | A1")
    ap.add_argument("--protocol", required=True, help="protocol CSV của tập test")
    ap.add_argument("--dev_protocol", required=True, help="protocol CSV của tập dev")
    ap.add_argument("--asv_scores", help="file điểm ASV của BTC (chỉ 2019 LA) -> min t-DCF")
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"],
                    help="mặc định 0 1 2 (bắt buộc đủ). Chỉ đổi khi muốn xem kết quả tạm")
    ap.add_argument("--out_json")
    a = ap.parse_args(argv)
    res = summarize(a.scores_dir, a.mode, a.model, a.train, a.test, a.dev_test, a.aug,
                    a.protocol, a.dev_protocol, a.asv_scores, a.seeds)
    print_table(res)
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w", encoding="utf-8") as f:
            f.write(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        print("ghi", a.out_json)
    return res


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
