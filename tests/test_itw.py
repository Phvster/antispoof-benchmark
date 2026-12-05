"""Test protocols/convert_in_the_wild.py + giải mã .wav -> .npy cho In-the-Wild (dữ liệu giả rất nhỏ)."""
import json

import numpy as np
import pytest
import soundfile as sf

from common.audio import SAMPLE_RATE, load_audio
from common.data import AntiSpoofDataset, read_protocol
from protocols.convert_in_the_wild import main as convert_itw
from tools.decode_to_npy import main as decode_main


def make_release(root, n=6, sr=SAMPLE_RATE, labels=None):
    """Giống bản phát hành: <root>/meta.csv (file,speaker,label) + <root>/<i>.wav."""
    rng = np.random.default_rng(7)
    labels = labels or ["spoof" if i % 3 == 0 else "bona-fide" for i in range(n)]
    lines = ["file,speaker,label"]
    for i, lab in enumerate(labels):
        x = np.clip(rng.normal(0, 0.05, int(rng.integers(sr // 2, 3 * sr))) * 32767, -32768, 32767)
        sf.write(str(root / f"{i}.wav"), x.astype(np.int16), sr, subtype="PCM_16")
        lines.append(f"{i}.wav,{'Alec Guinness' if i % 2 else 'Barack Obama'},{lab}")
    (root / "meta.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return labels


def test_convert_scan_decode(tmp_path):
    rel = tmp_path / "release_in_the_wild"
    rel.mkdir()
    labels = make_release(rel)
    out = tmp_path / "protocols"
    res = convert_itw(["--src", str(rel), "--out_dir", str(out), "--scan", "--no_count_check"])
    df = read_protocol(str(out / "itw_eval.csv"))
    assert list(df["file_id"]) == [str(i) for i in range(len(labels))]
    # quy ước: bona-fide -> 1 (thật), spoof -> 0 (giả); attack "-" chỉ cho file thật
    assert list(df["label"]) == [1 if lab == "bona-fide" else 0 for lab in labels]
    assert set(df.loc[df["label"] == 1, "attack_id"]) == {"-"}
    assert set(df.loc[df["label"] == 0, "attack_id"]) == {"itw"}
    assert set(df["subset"]) == {"eval"} and df["speaker_id"].iloc[1] == "Alec Guinness"
    assert res["bona"] == 4 and res["spoof"] == 2 and res["speakers"] == 2
    scan = json.loads((out / "itw_audio_scan.json").read_text(encoding="utf-8"))
    assert scan["all_16k_mono"] and scan["n_files"] == len(labels) and scan["subtype"] == {"PCM_16": len(labels)}

    # .wav -> .npy bằng tool dùng chung; load_audio(.npy) giống hệt load_audio(.wav)
    npy = tmp_path / "npy" / "eval"
    decode_main(["--protocol", str(out / "itw_eval.csv"), "--audio_dir", str(rel), "--ext", ".wav",
                 "--out_dir", str(npy), "--workers", "1"])
    for fid in df["file_id"]:
        assert np.array_equal(load_audio(str(rel / f"{fid}.wav")), load_audio(str(npy / f"{fid}.npy")))
    ds = AntiSpoofDataset(str(out / "itw_eval.csv"), str(npy), ".npy", mode="window")
    assert len(ds) == len(labels) and ds[0][2] == "0"


def test_count_check_and_bad_input(tmp_path):
    rel = tmp_path / "r1"
    rel.mkdir()
    make_release(rel)
    with pytest.raises(ValueError, match="công bố"):  # không phải bản đầy đủ -> báo lỗi nếu không tắt kiểm tra
        convert_itw(["--src", str(rel), "--out_dir", str(tmp_path / "p1")])
    rel2 = tmp_path / "r2"
    rel2.mkdir()
    make_release(rel2, labels=["bona-fide", "fake"])
    with pytest.raises(ValueError, match="nhãn lạ"):
        convert_itw(["--src", str(rel2), "--out_dir", str(tmp_path / "p2"), "--no_count_check"])


def test_full_count_check_speakers_only_warn(tmp_path, capsys):
    """Đủ 31.779 dòng / 19.963 thật -> qua; số người nói khác 58 (bản Kaggle có 54) chỉ cảnh báo."""
    rel = tmp_path / "full"
    rel.mkdir()
    lines = ["file,speaker,label"] + [f"{i}.wav,Spk {i % 54},{'bona-fide' if i < 19963 else 'spoof'}"
                                      for i in range(31779)]
    (rel / "meta.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = convert_itw(["--src", str(rel), "--out_dir", str(tmp_path / "p")])
    assert res["rows"] == 31779 and res["bona"] == 19963 and res["speakers"] == 54
    assert "CHÚ Ý" in capsys.readouterr().out
    (rel / "meta.csv").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")  # thiếu 1 dòng -> dừng
    with pytest.raises(ValueError, match="rows"):
        convert_itw(["--src", str(rel), "--out_dir", str(tmp_path / "p")])


def test_scan_flags_other_sample_rate(tmp_path):
    rel = tmp_path / "r"
    rel.mkdir()
    make_release(rel, n=3, sr=22050)
    res = convert_itw(["--src", str(rel), "--out_dir", str(tmp_path / "p"), "--scan", "--no_count_check"])
    assert res["scan"]["all_16k_mono"] is False and res["scan"]["sample_rate"] == {"22050": 3}
    (rel / "1.wav").unlink()
    with pytest.raises(FileNotFoundError):
        convert_itw(["--src", str(rel), "--out_dir", str(tmp_path / "p"), "--scan", "--no_count_check"])


def test_score_name_itw():
    from eval.score import parse_score_name
    assert parse_score_name("aasist_l_la19_itw_A0_seed0.txt")["test"] == "itw"
