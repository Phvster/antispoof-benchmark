"""Test eval/score.py (B): so khớp EER, EER theo attack, min t-DCF với bản gốc clovaai
(tests/reference/evaluation_clovaai.py), kiểm tra thiếu/thừa file_id, đọc tên file điểm,
ngưỡng dev. Chạy trên CPU, không cần torch ngoài phần đọc protocol."""
import os

import numpy as np
import pandas as pd
import pytest

from eval import score as S
from tests.reference import evaluation_clovaai as ref

ATTACKS = [f"A{i:02d}" for i in range(7, 20)]


@pytest.fixture(autouse=True)
def _patch_np_float(monkeypatch):
    """Bản gốc dùng np.float (đã bị xoá khỏi NumPy >= 1.24); chỉ vá TRONG TEST để chạy bản gốc."""
    monkeypatch.setattr(np, "float", float, raising=False)


@pytest.fixture
def fake_eval(tmp_path):
    """Tập eval giả: 300 thật + 13 attack x 60 giả; điểm cao = thật; mỗi attack khó dễ khác nhau.
    Ghi: protocol CSV chung, file điểm chung, file CM định dạng BTC, file ASV định dạng BTC."""
    rng = np.random.default_rng(7)
    rows, scores = [], {}
    for i in range(300):
        fid = f"LA_E_{i:07d}"
        rows.append((fid, f"S{i % 20}", 1, "-", "eval"))
        scores[fid] = rng.normal(3.0, 1.0)
    for k, a in enumerate(ATTACKS):
        for j in range(60):
            fid = f"LA_E_{1000000 + k * 100 + j:07d}"
            rows.append((fid, f"S{j % 20}", 0, a, "eval"))
            scores[fid] = rng.normal(-3.0 + 0.4 * k, 1.0)  # A19 khó nhất
    proto = tmp_path / "eval.csv"
    pd.DataFrame(rows, columns=["file_id", "speaker_id", "label", "attack_id", "subset"]).to_csv(proto, index=False)
    sc = tmp_path / "aasist_l_la19_la19eval_A0_seed0.txt"
    sc.write_text("".join(f"{f} {s!r}\n" for f, s in scores.items()))
    cm = tmp_path / "cm_official.txt"
    cm.write_text("".join(f"{f} {a} {'bonafide' if l == 1 else 'spoof'} {scores[f]!r}\n"
                          for f, _, l, a, _ in rows))
    asv_lines = []
    for i in range(400):
        asv_lines.append(f"LA_00{i % 9} target {rng.normal(2.0, 1.0)!r}")
    for i in range(400):
        asv_lines.append(f"LA_00{i % 9} nontarget {rng.normal(-2.0, 1.0)!r}")
    for i in range(400):
        asv_lines.append(f"LA_00{i % 9} spoof {rng.normal(0.5, 1.5)!r}")
    asv = tmp_path / "asv.txt"
    asv.write_text("\n".join(asv_lines) + "\n")
    return {"proto": str(proto), "scores": str(sc), "cm": str(cm), "asv": str(asv),
            "rows": rows, "dict": scores, "dir": tmp_path}


def test_eer_and_min_tdcf_match_clovaai(fake_eval, tmp_path):
    eer_ref, tdcf_ref = ref.calculate_tDCF_EER(fake_eval["cm"], fake_eval["asv"],
                                               str(tmp_path / "out.txt"), printout=False)
    res = S.score(fake_eval["scores"], fake_eval["proto"], fake_eval["asv"])
    assert res["eer_percent"] == pytest.approx(eer_ref, abs=1e-9)
    assert res["min_tdcf"] == pytest.approx(tdcf_ref, abs=1e-12)
    assert (res["n_bonafide"], res["n_spoof"]) == (300, 13 * 60)


def test_eer_per_attack_matches_clovaai_breakdown(fake_eval):
    """Breakdown gốc: compute_eer(bona_cm, spoof của từng attack)."""
    res = S.score(fake_eval["scores"], fake_eval["proto"])
    s = fake_eval["dict"]
    bona = np.array([s[f] for f, _, l, _, _ in fake_eval["rows"] if l == 1])
    assert sorted(res["eer_per_attack_percent"]) == ATTACKS
    for a in ATTACKS:
        sp = np.array([s[f] for f, _, l, aa, _ in fake_eval["rows"] if aa == a])
        assert res["eer_per_attack_percent"][a] == pytest.approx(ref.compute_eer(bona, sp)[0] * 100, abs=1e-9)
    # dữ liệu giả cố ý cho A19 khó nhất
    assert max(res["eer_per_attack_percent"], key=res["eer_per_attack_percent"].get) == "A19"


def test_tdcf_curve_matches_reference_function(fake_eval):
    """compute_tDCF bản port == bản gốc (cùng đầu vào) trên toàn đường cong, không chỉ điểm min."""
    rng = np.random.default_rng(1)
    bona, spoof = rng.normal(2, 1, 500), rng.normal(-1, 1.5, 900)
    args = (0.02, 0.03, 0.4)
    ours, thr = S.compute_tDCF(bona, spoof, *args, S.COST_MODEL)
    cm = dict(S.COST_MODEL)
    theirs, thr_ref = ref.compute_tDCF(bona, spoof, *args, cm, print_cost=False)
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(thr, thr_ref)


def test_missing_or_extra_file_id_raises(fake_eval, tmp_path):
    lines = open(fake_eval["scores"]).read().splitlines()
    short = tmp_path / "x_la19_la19eval_A0_seed0.txt"
    short.write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(ValueError, match="thiếu"):
        S.score(str(short), fake_eval["proto"])
    more = tmp_path / "y_la19_la19eval_A0_seed0.txt"
    more.write_text("\n".join(lines + ["LA_E_9999999 0.5"]) + "\n")
    with pytest.raises(ValueError, match="thừa"):
        S.score(str(more), fake_eval["proto"])


def test_bad_lines_raise(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("a 1.0\na 2.0\n")
    with pytest.raises(ValueError, match="trùng"):
        S.read_scores(str(p))
    p.write_text("a 1.0 extra\n")
    with pytest.raises(ValueError, match="2 cột"):
        S.read_scores(str(p))
    p.write_text("a nan\n")
    with pytest.raises(ValueError, match="hữu hạn"):
        S.read_scores(str(p))


@pytest.mark.parametrize("name, expected", [
    ("aasist_l_la19_la19eval_A0_seed0.txt", ("aasist_l", "la19", "la19eval", "A0", "0")),
    ("rawnet2_la19-vsasv_vsasvtest_A1_seed2.txt", ("rawnet2", "la19-vsasv", "vsasvtest", "A1", "2")),
    ("x/y/aasist_la19_la19eval_A0_seedpretrained.txt", ("aasist", "la19", "la19eval", "A0", "pretrained")),
])
def test_parse_score_name_from_right(name, expected):
    d = S.parse_score_name(name)
    assert (d["model"], d["train"], d["test"], d["aug"], d["seed"]) == expected


def test_parse_score_name_rejects_bad():
    with pytest.raises(ValueError):
        S.parse_score_name("aasist_l_la19_la19eval_A0.txt")


def test_dev_threshold_rates(fake_eval, tmp_path):
    """Ngưỡng = điểm EER của dev; áp lên chính dev thì false alarm ~ miss ~ EER dev."""
    res = S.score(fake_eval["scores"], fake_eval["proto"],
                  dev_scores_path=fake_eval["scores"], dev_protocol_path=fake_eval["proto"])
    assert res["dev_eer_percent"] == pytest.approx(res["eer_percent"])
    fa, miss = res["false_alarm_at_dev_thr_percent"], res["miss_at_dev_thr_percent"]
    assert abs(fa - res["dev_eer_percent"]) < 1.0 and abs(miss - res["dev_eer_percent"]) < 1.0
    with pytest.raises(ValueError, match="cả --dev_scores"):
        S.score(fake_eval["scores"], fake_eval["proto"], dev_scores_path=fake_eval["scores"])


def test_rates_at_threshold_semantics():
    """điểm <= thr -> giả; > thr -> thật (cùng ngữ nghĩa compute_det_curve)."""
    s = np.array([0.1, 0.5, 0.9, 0.3, 0.7])
    lab = np.array([1, 1, 1, 0, 0])
    fa, miss = S.rates_at_threshold(s, lab, 0.5)
    assert fa == pytest.approx(200 / 3)  # 0.1, 0.5 bị coi là giả
    assert miss == pytest.approx(50.0)   # 0.7 lọt qua


def test_cli_writes_json(fake_eval, tmp_path):
    out = tmp_path / "r" / "res.json"
    res = S.main(["--scores", fake_eval["scores"], "--protocol", fake_eval["proto"],
                  "--asv_scores", fake_eval["asv"], "--out_json", str(out)])
    assert out.exists() and '"min_tdcf"' in out.read_text(encoding="utf-8")
    assert res["name"]["model"] == "aasist_l"
