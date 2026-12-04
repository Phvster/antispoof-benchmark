"""Test tools/make_opus_eval.py: tập chấm Opus / MUSAN heldout -> Opus."""
import numpy as np
import pandas as pd
import pytest

from common.audio import load_audio
from common.data import AntiSpoofDataset
from tests.test_augment import musan, protos  # noqa: F401  (fixture dùng chung)
from tools.make_opus_eval import main as make_eval
from tools.make_opus_eval import test_name as eval_test_name


def eval_args(fake_la, protos, out, condition, extra=()):  # noqa: F811
    return ["--protocol", str(protos / "asvspoof2019_la_eval.csv"), "--audio_dir", fake_la["audio_dir"]["eval"],
            "--ext", ".flac", "--condition", condition, "--out_dir", str(out), "--workers", "1", *extra]


def test_test_names():
    assert eval_test_name("la19eval", "opus", 16) == "la19evalopus16"
    assert eval_test_name("la19eval", "noise_opus", 12.5) == "la19evalnoiseopus12p5"
    # Tên tập không có "_" -> eval/score.py tách đúng 4 trường từ bên phải
    from eval.score import parse_score_name
    assert parse_score_name("aasist_l_la19_la19evalnoiseopus16_A1b_seed0.txt") == {
        "model": "aasist_l", "train": "la19", "test": "la19evalnoiseopus16", "aug": "A1b", "seed": "0"}


def test_opus_only_set(fake_la, protos, tmp_path):  # noqa: F811
    out = tmp_path / "o16"
    res = make_eval(eval_args(fake_la, protos, out, "opus"))
    n = fake_la["n"]["eval"]
    assert res["test_name"] == "la19evalopus16" and res["n_files"] == n and res["frac_noise"] == 0
    man = pd.read_csv(out / "manifest.csv")
    for r in man.itertuples():
        x = load_audio(f"{fake_la['audio_dir']['eval']}/{r.file_id}.flac")
        y = load_audio(str(out / "flac" / f"{r.file_id}.flac"))
        assert y.shape == x.shape and r.n_samples == x.shape[0] and r.kbps == 16
        assert not np.array_equal(x, y)
    # Chấm bằng Dataset như tập gốc (cùng protocol)
    ds = AntiSpoofDataset(str(protos / "asvspoof2019_la_eval.csv"), str(out / "flac"), ".flac", mode="window")
    assert len(ds) == n and ds[0][0].shape[0] > 0
    # Chạy lại: giữ file có sẵn, manifest y hệt
    assert make_eval(eval_args(fake_la, protos, out, "opus"))["manifest_md5"] == res["manifest_md5"]
    with pytest.raises(ValueError, match="kbps"):
        make_eval(eval_args(fake_la, protos, out, "opus", ["--kbps", "24"]))


def test_noise_opus_set_heldout_and_deterministic(fake_la, protos, musan, tmp_path):  # noqa: F811
    held = set(pd.read_csv(musan["out"] / "musan_heldout_index.csv")["rel_path"])
    a = make_eval(eval_args(fake_la, protos, tmp_path / "a", "noise_opus", ["--musan_dir", str(musan["out"])]))
    assert a["test_name"] == "la19evalnoiseopus16" and a["frac_noise"] > 0.5
    man = pd.read_csv(tmp_path / "a" / "manifest.csv", keep_default_na=True)
    used = man["musan_rel_path"].dropna()
    assert len(used) and set(used) <= held, "chỉ được dùng MUSAN heldout"
    assert man["snr_db"].dropna().between(5, 20).all()
    # Hai thư mục khác nhau, cùng tham số -> cùng âm thanh (tất định theo file_id)
    b = make_eval(eval_args(fake_la, protos, tmp_path / "b", "noise_opus", ["--musan_dir", str(musan["out"])]))
    assert b["manifest_md5"] == a["manifest_md5"]
    with pytest.raises(ValueError, match="musan_dir"):
        make_eval(eval_args(fake_la, protos, tmp_path / "c", "noise_opus"))
    args = eval_args(fake_la, protos, tmp_path / "d", "opus")
    args[1] = str(protos / "asvspoof2019_la_train.csv")
    with pytest.raises(ValueError, match="train"):
        make_eval(args)
