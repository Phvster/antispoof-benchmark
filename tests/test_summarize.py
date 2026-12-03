"""Test eval/summarize.py: gộp đúng kết quả của eval.score.score() từng seed (không tính lại),
std mẫu ddof=1, seed tốt nhất theo DEV, báo lỗi khi thiếu seed / sai chế độ, dòng markdown, CLI."""
import json

import numpy as np
import pandas as pd
import pytest

from eval import score as S
from eval import summarize as M

ATTACKS = ["A07", "A08", "A09"]
DEV_ATTACKS = ["A01", "A02"]


def _write_proto(path, rows):
    pd.DataFrame(rows, columns=["file_id", "speaker_id", "label", "attack_id", "subset"]).to_csv(path, index=False)


@pytest.fixture
def fake(tmp_path):
    """Protocol eval + dev giả, file ASV, và file điểm 3 seed (eval + dev) ở scores/window/.
    Độ tách lớp mỗi seed khác nhau; seed 1 cố ý DEV tốt nhất nhưng EVAL không tốt nhất."""
    rng = np.random.default_rng(0)
    ev = [(f"E{i:05d}", "S0", 1, "-", "eval") for i in range(200)]
    ev += [(f"E{1000 + k * 100 + j:05d}", "S1", 0, a, "eval") for k, a in enumerate(ATTACKS) for j in range(80)]
    dv = [(f"D{i:05d}", "S0", 1, "-", "dev") for i in range(150)]
    dv += [(f"D{1000 + k * 100 + j:05d}", "S1", 0, a, "dev") for k, a in enumerate(DEV_ATTACKS) for j in range(90)]
    _write_proto(tmp_path / "eval.csv", ev)
    _write_proto(tmp_path / "dev.csv", dv)
    asv = [f"LA_0 target {rng.normal(2, 1)!r}" for _ in range(300)]
    asv += [f"LA_0 nontarget {rng.normal(-2, 1)!r}" for _ in range(300)]
    asv += [f"LA_0 spoof {rng.normal(0.5, 1.5)!r}" for _ in range(300)]
    (tmp_path / "asv.txt").write_text("\n".join(asv) + "\n")

    sep_eval = {"0": 2.0, "1": 1.6, "2": 2.4}   # seed 2 eval tốt nhất
    sep_dev = {"0": 2.0, "1": 3.5, "2": 1.5}    # seed 1 dev tốt nhất
    d = tmp_path / "scores" / "window"
    d.mkdir(parents=True)
    for k in ("0", "1", "2"):
        for name, rows, sep in (("la19eval", ev, sep_eval[k]), ("la19dev", dv, sep_dev[k])):
            lines = [f"{f} {rng.normal(sep if l == 1 else -sep, 1.5)!r}" for f, _, l, _, _ in rows]
            (d / f"rawnet2_la19_{name}_A0_seed{k}.txt").write_text("\n".join(lines) + "\n")
    return {"dir": tmp_path, "scores_dir": str(tmp_path / "scores"),
            "eval": str(tmp_path / "eval.csv"), "dev": str(tmp_path / "dev.csv"),
            "asv": str(tmp_path / "asv.txt")}


def _run(fake, **kw):
    args = dict(scores_dir=fake["scores_dir"], mode="window", model="rawnet2", train="la19",
                test="la19eval", dev_test="la19dev", aug="A0", protocol=fake["eval"],
                dev_protocol=fake["dev"], asv_scores=fake["asv"])
    args.update(kw)
    return M.summarize(**args)


def test_values_come_from_score_and_std_is_sample(fake):
    res = _run(fake)
    d = fake["dir"] / "scores" / "window"
    per = {k: S.score(str(d / f"rawnet2_la19_la19eval_A0_seed{k}.txt"), fake["eval"], fake["asv"],
                      str(d / f"rawnet2_la19_la19dev_A0_seed{k}.txt"), fake["dev"]) for k in "012"}
    for m in M.METRICS:
        vals = np.array([per[k][m] for k in "012"])
        assert res["mean"][m] == pytest.approx(vals.mean(), abs=1e-12)
        assert res["std"][m] == pytest.approx(vals.std(ddof=1), abs=1e-12)
        for k in "012":
            assert res["per_seed"][k][m] == per[k][m]  # đúng nguyên giá trị của script chấm chung
    for a in ATTACKS:
        vals = np.array([per[k]["eer_per_attack_percent"][a] for k in "012"])
        assert res["eer_per_attack_mean_percent"][a] == pytest.approx(vals.mean(), abs=1e-12)
    assert res["std_ddof"] == 1 and res["n_seeds"] == 3


def test_best_seed_is_chosen_by_dev_not_eval(fake):
    res = _run(fake)
    dev = {k: res["per_seed"][k]["dev_eer_percent"] for k in "012"}
    ev = {k: res["per_seed"][k]["eer_percent"] for k in "012"}
    assert min(dev, key=dev.get) == "1" and min(ev, key=ev.get) != "1"  # dữ liệu giả đúng như ý đồ
    assert res["best_seed_by_dev"] == "1"
    assert res["best_seed"] == res["per_seed"]["1"]


def test_missing_seed_raises_and_lists_all(fake):
    d = fake["dir"] / "scores" / "window"
    (d / "rawnet2_la19_la19eval_A0_seed2.txt").unlink()
    (d / "rawnet2_la19_la19dev_A0_seed2.txt").unlink()
    with pytest.raises(FileNotFoundError) as e:
        _run(fake)
    assert "la19eval_A0_seed2" in str(e.value) and "la19dev_A0_seed2" in str(e.value)
    # Kết quả tạm khi cố ý chỉ định ít seed hơn: được, và ghi rõ n
    res = _run(fake, seeds=[0, 1])
    assert res["n_seeds"] == 2 and "(n=2)" in res["markdown_row"]


def test_mode_must_match_directory(fake):
    with pytest.raises(FileNotFoundError):  # chỉ có window/, không có full/
        _run(fake, mode="full")
    with pytest.raises(ValueError, match="mode"):
        _run(fake, mode="cafile")


def test_single_seed_has_no_std(fake):
    res = _run(fake, seeds=[0])
    assert res["std"]["eer_percent"] is None
    assert "±" not in res["markdown_row"].split("|")[7]


def test_duplicate_seed_rejected(fake):
    with pytest.raises(ValueError, match="trùng"):
        _run(fake, seeds=[0, 0, 1])


def test_la19_requires_asv_other_sets_do_not(fake):
    with pytest.raises(ValueError, match="t-DCF"):
        _run(fake, asv_scores=None)
    # Tập không phải 2019 LA (vd In-the-Wild): không có t-DCF, vẫn chấm được
    d = fake["dir"] / "scores" / "window"
    for k in "012":
        src = d / f"rawnet2_la19_la19eval_A0_seed{k}.txt"
        (d / f"rawnet2_la19_itw_A0_seed{k}.txt").write_text(src.read_text())
    res = _run(fake, test="itw", asv_scores=None)
    assert "min_tdcf" not in res["mean"] and "asv_scores" not in res["md5"]
    assert "| - |" in res["markdown_row"]


def test_full_mode_picks_best_seed_by_window_dev(fake):
    """Chế độ full: mean/std lấy từ file full/, nhưng seed tốt nhất vẫn theo dev EER của window/."""
    w = fake["dir"] / "scores" / "window"
    f = fake["dir"] / "scores" / "full"
    f.mkdir()
    for k in "012":
        (f / f"rawnet2_la19_la19eval_A0_seed{k}.txt").write_text(
            (w / f"rawnet2_la19_la19eval_A0_seed{k}.txt").read_text())
    # dev của full: đảo thứ hạng -> seed 2 tốt nhất ở full, nhưng seed 1 tốt nhất ở window
    for k, src in (("0", "0"), ("1", "2"), ("2", "1")):
        (f / f"rawnet2_la19_la19dev_A0_seed{k}.txt").write_text(
            (w / f"rawnet2_la19_la19dev_A0_seed{src}.txt").read_text())
    res = _run(fake, mode="full")
    full_dev = {k: res["per_seed"][k]["dev_eer_percent"] for k in "012"}
    assert min(full_dev, key=full_dev.get) == "2"
    assert res["best_seed_by_dev"] == "1" and "window" in res["best_seed_criterion"]
    # thiếu dev của window/ thì báo lỗi, không lặng lẽ chọn theo full
    (w / "rawnet2_la19_la19dev_A0_seed0.txt").unlink()
    with pytest.raises(FileNotFoundError, match="window"):
        _run(fake, mode="full")


def test_attack_table(fake):
    res = _run(fake)
    header, row = res["markdown_attack_header"], res["markdown_attack_row"]
    title, sep = header.splitlines()
    assert title.count("|") == sep.count("|") == row.count("|")
    assert all(a in title for a in ATTACKS)
    assert row.startswith("| rawnet2 | la19eval | A0 | window |") and row.count("±") == len(ATTACKS)


def test_markdown_row_and_md5(fake):
    res = _run(fake)
    header, row = res["markdown_header"], res["markdown_row"]
    title, sep = header.splitlines()
    assert title.count("|") == sep.count("|") == row.count("|")  # số cột khớp
    assert row.startswith("| rawnet2 | la19 | la19eval | A0 | window | 0,1,2 (n=3) |")
    assert "±" in row and "seed 1:" in row
    assert len(res["md5"]["scores"]) == 6
    from common.data import md5sum
    assert res["md5"]["protocol"] == md5sum(fake["eval"])


def test_cli_writes_json(fake, tmp_path, capsys):
    out = tmp_path / "results" / "r.json"
    M.main(["--scores_dir", fake["scores_dir"], "--mode", "window", "--model", "rawnet2",
            "--train", "la19", "--test", "la19eval", "--dev_test", "la19dev", "--aug", "A0",
            "--protocol", fake["eval"], "--dev_protocol", fake["dev"], "--asv_scores", fake["asv"],
            "--out_json", str(out)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["best_seed_by_dev"] == "1" and data["seeds"] == ["0", "1", "2"]
    assert "| rawnet2 |" in capsys.readouterr().out
