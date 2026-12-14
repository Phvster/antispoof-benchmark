"""Chấm file điểm theo quy ước chung — SCRIPT CHẤM DUY NHẤT của nhóm (B phụ trách).

Quy ước (chốt 26/11/2026): nhãn 1 = thật, 0 = giả; ĐIỂM CAO = THẬT; file điểm mỗi dòng
`file_id score`; tên file `<model>_<train>_<test>_<aug>_seed<k>.txt` (model có thể chứa `_`).

Tính:
- EER tổng và EER theo từng attack: dùng `common.metrics.compute_eer` (KHÔNG viết lại).
- min t-DCF (chỉ ASVspoof 2019 LA, cần file điểm ASV của BTC): port NGUYÊN VĂN
  `obtain_asv_error_rates` + `compute_tDCF` + phần thân `calculate_tDCF_EER` từ clovaai/aasist
  evaluation.py (commit a04c9863f63d44471dde8a6abcb3b082b07cd1d1, MIT, Copyright (c) 2021-present
  NAVER Corp.). Chỗ sửa đánh dấu [port]; tests/test_score.py so khớp với bản gốc ở
  tests/reference/evaluation_clovaai.py.
- Ngưỡng chọn trên DEV (điểm EER của dev) rồi áp nguyên sang tập đang chấm: tỉ lệ báo nhầm giọng
  thật (false alarm) và để lọt giọng giả (miss). Đây là con số quyết định có ngắt nhầm cuộc gọi.

Dùng:
  python -m eval.score --scores scores/window/aasist_l_la19_la19eval_A0_seed0.txt \
      --protocol <dir>/asvspoof2019_la_eval.csv \
      [--asv_scores <dir>/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt] \
      [--dev_scores scores/window/aasist_l_la19_la19dev_A0_seed0.txt --dev_protocol <dir>/asvspoof2019_la_dev.csv] \
      [--out_json results/<tên>.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from common.metrics import compute_det_curve, compute_eer

# t-DCF: tham số cố định của ASVspoof 2019 (nguyên văn calculate_tDCF_EER).
PSPOOF = 0.05
COST_MODEL = {
    'Pspoof': PSPOOF,  # Prior probability of a spoofing attack
    'Ptar': (1 - PSPOOF) * 0.99,  # Prior probability of target speaker
    'Pnon': (1 - PSPOOF) * 0.01,  # Prior probability of nontarget speaker
    'Cmiss': 1,  # Cost of ASV system falsely rejecting target speaker
    'Cfa': 10,  # Cost of ASV system falsely accepting nontarget speaker
    'Cmiss_asv': 1,  # Cost of ASV system falsely rejecting target speaker
    'Cfa_asv': 10,  # Cost of ASV system falsely accepting nontarget speaker
    'Cmiss_cm': 1,  # Cost of CM system falsely rejecting target speaker
    'Cfa_cm': 10,  # Cost of CM system falsely accepting spoof
}


# ---------------------------------------------------------------------------
# Đọc file
# ---------------------------------------------------------------------------
def parse_score_name(path: str) -> dict:
    """Tách tên file điểm. Model có thể chứa `_` (vd aasist_l) nên tách 4 trường cuối TỪ BÊN PHẢI."""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.rsplit("_", 4)
    if len(parts) != 5 or not parts[4].startswith("seed"):
        raise ValueError(f"tên file điểm sai quy ước <model>_<train>_<test>_<aug>_seed<k>: {stem!r}")
    model, train, test, aug, seed = parts
    return {"model": model, "train": train, "test": test, "aug": aug, "seed": seed[len("seed"):]}


def read_scores(path: str) -> dict:
    """`file_id score` mỗi dòng -> {file_id: float}. Lỗi rõ ràng khi dòng sai, trùng id, NaN/inf."""
    scores = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"{path}:{n}: cần 2 cột 'file_id score', có {len(parts)}")
            fid, s = parts
            if fid in scores:
                raise ValueError(f"{path}:{n}: file_id trùng {fid!r}")
            v = float(s)
            if not np.isfinite(v):
                raise ValueError(f"{path}:{n}: điểm không hữu hạn ({s})")
            scores[fid] = v
    return scores


def align(scores: dict, protocol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ghép điểm với protocol (DataFrame của common.data.read_protocol).
    TẠI SAO bắt buộc khớp 2 chiều: thiếu file -> EER tính trên tập con (sai mà không ai biết);
    thừa file -> file điểm lẫn tập khác."""
    ids = list(protocol["file_id"])
    missing = [i for i in ids if i not in scores]
    extra = set(scores) - set(ids)
    if missing:
        raise ValueError(f"file điểm thiếu {len(missing)} file_id có trong protocol, vd {missing[0]!r}")
    if extra:
        raise ValueError(f"file điểm thừa {len(extra)} file_id không có trong protocol, vd {sorted(extra)[0]!r}")
    s = np.array([scores[i] for i in ids], dtype=np.float64)
    return s, protocol["label"].to_numpy(), protocol["attack_id"].to_numpy()


# ---------------------------------------------------------------------------
# EER
# ---------------------------------------------------------------------------
def eer_total(s, labels) -> tuple[float, float]:
    """(EER %, ngưỡng) — compute_eer(bona, spoof) của common.metrics, không đổi dấu."""
    eer, thr = compute_eer(s[labels == 1], s[labels == 0])
    return float(eer * 100.0), float(thr)


def eer_per_attack(s, labels, attacks) -> dict:
    """EER % của TỪNG attack: toàn bộ giọng thật so với giọng giả của attack đó
    (giống phần BREAKDOWN của clovaai)."""
    bona = s[labels == 1]
    out = {}
    for a in sorted(set(attacks[labels == 0])):
        out[a] = float(compute_eer(bona, s[(labels == 0) & (attacks == a)])[0] * 100.0)
    return out


def rates_at_threshold(s, labels, thr: float) -> tuple[float, float]:
    """(false alarm %, miss %) tại ngưỡng cố định, cùng ngữ nghĩa với compute_det_curve gốc:
    điểm <= thr -> kết luận GIẢ, điểm > thr -> kết luận THẬT.
      false alarm = giọng thật bị coi là giả = P(bona <= thr)
      miss        = giọng giả lọt qua       = P(spoof > thr)"""
    bona, spoof = s[labels == 1], s[labels == 0]
    return float(np.mean(bona <= thr) * 100.0), float(np.mean(spoof > thr) * 100.0)


# ---------------------------------------------------------------------------
# min t-DCF — port nguyên văn clovaai/aasist evaluation.py (a04c986)
# ---------------------------------------------------------------------------
def obtain_asv_error_rates(tar_asv, non_asv, spoof_asv, asv_threshold):

    # False alarm and miss rates for ASV
    Pfa_asv = sum(non_asv >= asv_threshold) / non_asv.size
    Pmiss_asv = sum(tar_asv < asv_threshold) / tar_asv.size

    # Rate of rejecting spoofs in ASV
    if spoof_asv.size == 0:
        Pmiss_spoof_asv = None
    else:
        Pmiss_spoof_asv = np.sum(spoof_asv < asv_threshold) / spoof_asv.size

    return Pfa_asv, Pmiss_asv, Pmiss_spoof_asv


def compute_tDCF(bonafide_score_cm, spoof_score_cm, Pfa_asv, Pmiss_asv,
                 Pmiss_spoof_asv, cost_model):
    """t-DCF chuẩn hóa theo mọi ngưỡng CM (nguyên văn; bỏ tham số print_cost và phần in
    bảng chi phí [port]; sys.exit đổi thành ValueError để không giết tiến trình gọi [port])."""

    # Sanity check of cost parameters
    if cost_model['Cfa_asv'] < 0 or cost_model['Cmiss_asv'] < 0 or \
            cost_model['Cfa_cm'] < 0 or cost_model['Cmiss_cm'] < 0:
        print('WARNING: Usually the cost values should be positive!')

    if cost_model['Ptar'] < 0 or cost_model['Pnon'] < 0 or cost_model['Pspoof'] < 0 or \
            np.abs(cost_model['Ptar'] + cost_model['Pnon'] + cost_model['Pspoof'] - 1) > 1e-10:
        raise ValueError(  # [port]
            'ERROR: Your prior probabilities should be positive and sum up to one.'
        )

    # Unless we evaluate worst-case model, we need to have some spoof tests against asv
    if Pmiss_spoof_asv is None:
        raise ValueError(  # [port]
            'ERROR: you should provide miss rate of spoof tests against your ASV system.'
        )

    # Sanity check of scores
    combined_scores = np.concatenate((bonafide_score_cm, spoof_score_cm))
    if np.isnan(combined_scores).any() or np.isinf(combined_scores).any():
        raise ValueError('ERROR: Your scores contain nan or inf.')  # [port]

    # Sanity check that inputs are scores and not decisions
    n_uniq = np.unique(combined_scores).size
    if n_uniq < 3:
        raise ValueError(  # [port]
            'ERROR: You should provide soft CM scores - not binary decisions')

    # Obtain miss and false alarm rates of CM
    Pmiss_cm, Pfa_cm, CM_thresholds = compute_det_curve(
        bonafide_score_cm, spoof_score_cm)

    # Constants - see ASVspoof 2019 evaluation plan
    C1 = cost_model['Ptar'] * (cost_model['Cmiss_cm'] - cost_model['Cmiss_asv'] * Pmiss_asv) - \
        cost_model['Pnon'] * cost_model['Cfa_asv'] * Pfa_asv
    C2 = cost_model['Cfa_cm'] * cost_model['Pspoof'] * (1 - Pmiss_spoof_asv)

    # Sanity check of the weights
    if C1 < 0 or C2 < 0:
        raise ValueError(  # [port]
            'You should never see this error but I cannot evalute tDCF with negative weights - please check whether your ASV error rates are correctly computed?'
        )

    # Obtain t-DCF curve for all thresholds
    tDCF = C1 * Pmiss_cm + C2 * Pfa_cm

    # Normalized t-DCF
    tDCF_norm = tDCF / np.minimum(C1, C2)

    return tDCF_norm, CM_thresholds


def read_asv_scores(path: str) -> tuple[np.ndarray, np.ndarray]:
    """File điểm ASV của BTC: 3 cột `<nguồn> <key> <score>`, key ∈ {target, nontarget, spoof}."""
    asv_data = np.genfromtxt(path, dtype=str)
    # asv_sources = asv_data[:, 0]
    asv_keys = asv_data[:, 1]
    asv_scores = asv_data[:, 2].astype(float)  # [port] np.float đã bị xoá khỏi NumPy mới
    return asv_keys, asv_scores


def min_tdcf(bona_cm, spoof_cm, asv_keys, asv_scores) -> float:
    """min t-DCF, đúng thân calculate_tDCF_EER gốc (bỏ phần đọc/ghi file)."""
    # Extract target, nontarget, and spoof scores from the ASV scores
    tar_asv = asv_scores[asv_keys == 'target']
    non_asv = asv_scores[asv_keys == 'nontarget']
    spoof_asv = asv_scores[asv_keys == 'spoof']

    # EERs of the standalone systems and fix ASV operating point to
    # EER threshold
    eer_asv, asv_threshold = compute_eer(tar_asv, non_asv)

    [Pfa_asv, Pmiss_asv,
     Pmiss_spoof_asv] = obtain_asv_error_rates(tar_asv, non_asv, spoof_asv,
                                               asv_threshold)

    # Compute t-DCF
    tDCF_curve, CM_thresholds = compute_tDCF(bona_cm,
                                             spoof_cm,
                                             Pfa_asv,
                                             Pmiss_asv,
                                             Pmiss_spoof_asv,
                                             COST_MODEL)

    # Minimum t-DCF
    min_tDCF_index = np.argmin(tDCF_curve)
    min_tDCF = tDCF_curve[min_tDCF_index]
    return float(min_tDCF)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def score(scores_path, protocol_path, asv_scores_path=None,
          dev_scores_path=None, dev_protocol_path=None) -> dict:
    from common.data import read_protocol  # import ở đây: common.data cần torch

    res = {"scores": os.path.basename(scores_path)}
    try:
        res["name"] = parse_score_name(scores_path)
    except ValueError as e:
        res["name"] = None
        res["name_warning"] = str(e)

    s, labels, attacks = align(read_scores(scores_path), read_protocol(protocol_path))
    res["n_bonafide"], res["n_spoof"] = int((labels == 1).sum()), int((labels == 0).sum())
    eer, thr = eer_total(s, labels)
    res["eer_percent"], res["eer_threshold"] = eer, thr
    res["eer_per_attack_percent"] = eer_per_attack(s, labels, attacks)

    if asv_scores_path:
        keys, asv = read_asv_scores(asv_scores_path)
        res["min_tdcf"] = min_tdcf(s[labels == 1], s[labels == 0], keys, asv)

    if dev_scores_path or dev_protocol_path:
        if not (dev_scores_path and dev_protocol_path):
            raise ValueError("cần cả --dev_scores lẫn --dev_protocol")
        ds, dl, _ = align(read_scores(dev_scores_path), read_protocol(dev_protocol_path))
        dev_eer, dev_thr = eer_total(ds, dl)
        fa, miss = rates_at_threshold(s, labels, dev_thr)
        res.update({"dev_eer_percent": dev_eer, "dev_threshold": dev_thr,
                    "false_alarm_at_dev_thr_percent": fa, "miss_at_dev_thr_percent": miss})
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", required=True)
    ap.add_argument("--protocol", required=True, help="CSV chung file_id,speaker_id,label,attack_id,subset")
    ap.add_argument("--asv_scores", help="file điểm ASV của BTC (chỉ 2019 LA) -> min t-DCF")
    ap.add_argument("--dev_scores")
    ap.add_argument("--dev_protocol")
    ap.add_argument("--out_json")
    a = ap.parse_args(argv)
    res = score(a.scores, a.protocol, a.asv_scores, a.dev_scores, a.dev_protocol)
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    print(txt)
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    return res


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
