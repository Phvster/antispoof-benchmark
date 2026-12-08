"""Test tools/inspect_vsasv.py trên một "repo HF" giả rất nhỏ (parquet có cột audio kiểu HF Audio)."""
import io
import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("fsspec")

from tools.inspect_vsasv import main as inspect_main  # noqa: E402

RNG = np.random.default_rng(3)


def wav_bytes(sec, sr=16000, channels=1):
    x = np.clip(RNG.normal(0, 0.05, (int(sec * sr), channels)) * 32767, -32768, 32767).astype(np.int16)
    b = io.BytesIO()
    sf.write(b, x, sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


def write_parquet(path, rows, sr=16000, row_group_size=3):
    """rows: list (speaker, label, attack, sec)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = [{"bytes": wav_bytes(sec, sr), "path": f"{spk}_{i}.wav"} for i, (spk, _, _, sec) in enumerate(rows)]
    t = pa.table({
        "audio": pa.array(audio, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "speaker_id": [r[0] for r in rows],
        "label": [r[1] for r in rows],
        "attack": [r[2] for r in rows],
    })
    pq.write_table(t, str(path), row_group_size=row_group_size)


def make_repo(root, test_sr=16000):
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text("# VSASV giả\n", encoding="utf-8")
    train = [("spk1", "bonafide", "-", 1.0), ("spk1", "spoof", "vc", 1.5), ("spk2", "bonafide", "-", 0.5),
             ("spk2", "spoof", "replay", 2.0), ("spk3", "spoof", "ap", 1.0)]
    write_parquet(root / "data" / "train" / "train-00000-of-00002.parquet", train[:3])
    write_parquet(root / "data" / "train" / "train-00001-of-00002.parquet", train[3:])
    test = [("spk3", "bonafide", "-", 1.0), ("spk9", "spoof", "vc", 1.0), ("spk9", "bonafide", "-", 2.0)]
    write_parquet(root / "data" / "test" / "test-00000-of-00001.parquet", test, sr=test_sr)
    return train, test


def test_inspect_local(tmp_path):
    repo = tmp_path / "repo"
    train, test = make_repo(repo)
    out = tmp_path / "out"
    res = inspect_main(["--local_dir", str(repo), "--out_dir", str(out), "--workers", "2"])

    assert res["parquet"]["n_files"] == 3 and res["parquet"]["rows_total"] == 8
    assert res["parquet"]["rows_per_dir"] == {"data/train": 5, "data/test": 3} or \
        res["parquet"]["rows_per_dir"] == {"data/test": 3, "data/train": 5}
    assert len(res["parquet"]["schemas"]) == 1 and res["warnings"] == []
    assert (out / "raw" / "README.md").exists()

    # metadata mọi dòng, không chứa byte audio, có tên file gốc
    meta = pd.read_csv(out / "meta_all.csv.gz", dtype=str, keep_default_na=False)
    assert len(meta) == 8
    assert {"_parquet", "_dir", "_row", "speaker_id", "label", "attack", "audio.path"} <= set(meta.columns)
    assert "audio.bytes" not in meta.columns
    assert res["columns"]["label"]["value_counts"] == {"bonafide": 4, "spoof": 4}
    ct = res["crosstabs"]["label x attack"]
    assert ct["spoof"] == {"ap": 1, "replay": 1, "vc": 2} and ct["bonafide"] == {"-": 4}

    # mẫu audio: đọc đủ 8 dòng (3 file/thư mục, 20 dòng/file), header đúng
    a = res["audio_sample"]
    assert a["n"] == 8 and a["n_error"] == 0 and a["samplerate"] == {"16000": 8} and a["channels"] == {"1": 8}
    total_sec = sum(r[3] for r in train + test)
    assert a["duration_sec"]["n"] == 8 and abs(a["duration_sec"]["mean"] - total_sec / 8) < 1e-6
    # ước lượng giờ audio từ byte cột audio trong footer: ~ tổng thời lượng thật (sai số nén/header)
    assert abs(res["estimate"]["hours_est"] * 3600 - total_sec) / total_sec < 0.15

    with open(out / "vsasv_inspect.json", encoding="utf-8") as fh:
        assert json.load(fh)["parquet"]["rows_total"] == 8


def test_speaker_overlap_and_sr_warning(tmp_path, monkeypatch):
    import tools.inspect_vsasv as iv
    monkeypatch.setattr(iv, "LOWCARD", 2)  # dữ liệu giả ít người nói -> hạ ngưỡng để speaker_id thành "ứng viên"
    repo = tmp_path / "repo"
    make_repo(repo, test_sr=8000)
    res = inspect_main(["--local_dir", str(repo), "--out_dir", str(tmp_path / "out"), "--workers", "1"])
    ov = res["speaker_like_overlap"]["speaker_id"]
    assert ov["per_dir"] == {"data/test": 2, "data/train": 3}
    assert list(ov["overlap"].values()) == [1]  # spk3 ở cả train và test -> phải thấy
    assert any("16 kHz" in w for w in res["warnings"])
