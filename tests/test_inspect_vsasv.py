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


# ---- schema thật của VSASV bản HF (rev 92de668): file, audio{array: list<double>, sampling_rate}, label = người nói,
#      utt_type = bonafide / loại giả; chỉ có data/train-xxxxx-of-00432.parquet
def write_vsasv_like(path, rows, exact=True, row_group_size=4):
    """rows: list (speaker, utt_type, n_samples)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = []
    for _, _, n in rows:
        x = RNG.integers(-20000, 20000, n).astype(np.float64) / 32768.0
        if not exact:
            x = x + 1e-7
        arrays.append(x)
    audio_t = pa.struct([("array", pa.list_(pa.float64())), ("sampling_rate", pa.int64())])
    t = pa.table({
        "file": [f"{spk}/{i:05d}.wav" for i, (spk, _, _) in enumerate(rows)],
        "audio": pa.array([{"array": a, "sampling_rate": 16000} for a in arrays], type=audio_t),
        "label": [r[0] for r in rows],
        "utt_type": [r[1] for r in rows],
    })
    pq.write_table(t, str(path), row_group_size=row_group_size)


def make_vsasv_repo(root, exact=True):
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text("---\nlicense: cc-by-nc-4.0\n---\n", encoding="utf-8")
    rows = [(f"id{s:05d}", t, int(RNG.integers(8000, 40000)))
            for s in range(6) for t in (["bonafide"] * 3 + (["replay", "vc"] if s % 2 else ["ap"]))]
    half = len(rows) // 2
    write_vsasv_like(root / "data" / "train-00000-of-00002.parquet", rows[:half], exact)
    write_vsasv_like(root / "data" / "train-00001-of-00002.parquet", rows[half:], exact)
    return rows


def test_inspect_vsasv_schema(tmp_path, monkeypatch):
    import tools.inspect_vsasv as iv
    monkeypatch.setattr(iv, "LOWCARD", 4)  # 6 người nói giả -> "nhiều giá trị"
    rows = make_vsasv_repo(tmp_path / "repo")
    out = tmp_path / "out"
    res = inspect_main(["--local_dir", str(tmp_path / "repo"), "--out_dir", str(out), "--workers", "2"])
    assert res["warnings"] == []

    # metadata KHÔNG chứa mẫu audio (bản lỗi trước đọc cả audio.array -> tải 69 GB), có sampling_rate
    meta = pd.read_csv(out / "meta_all.csv.gz", dtype=str, keep_default_na=False)
    assert "audio.array" not in meta.columns and "audio.sampling_rate" in meta.columns
    assert len(meta) == len(rows) and set(meta["audio.sampling_rate"]) == {"16000"}

    # cả row group 0 của 2 file (row_group_size 4) được giải mã; float64 đúng int16/32768
    a = res["audio_sample"]
    assert a["n"] == 8 and a["samplerate"] == {"16000": 8} and a["subtype"] == {"double": 8}
    assert a["int16_exact"] == {"n": 8, "n_exact": 8}
    total_sec = sum(r[2] for r in rows) / 16000
    assert abs(res["estimate"]["hours_est"] * 3600 - total_sec) / total_sec < 0.15

    # người nói = label, thư mục đầu của `file` khớp label 100 %
    assert res["path_prefix_match"]["file"]["match"]["label"] == 1.0
    g = res["group_stats"]["label"]
    assert g["by_utt_type"]["bonafide"] == {"rows": 18, "speakers": 6,
                                            "rows_per_speaker": {"n": 6, "min": 3.0, "median": 3.0,
                                                                 "mean": 3.0, "max": 3.0}}
    assert g["by_utt_type"]["ap"]["speakers"] == 3 and g["by_utt_type"]["vc"]["speakers"] == 3
    assert g["speakers_by_n_utt_type"] == {"2": 3, "3": 3}


def test_inspect_vsasv_not_int16(tmp_path):
    make_vsasv_repo(tmp_path / "repo", exact=False)
    res = inspect_main(["--local_dir", str(tmp_path / "repo"), "--out_dir", str(tmp_path / "out")])
    assert res["audio_sample"]["int16_exact"]["n_exact"] == 0
    assert any("int16" in w for w in res["warnings"])


# ---- mạng chậm (Kaggle 08/12: HF "read operation timed out"): parquet mẫu tải trọn file về /tmp, có thử lại;
#      lỗi hẳn thì chỉ cảnh báo, vẫn ghi JSON
def _fake_remote_fs(fail_times):
    """Hệ file 'từ xa' giả: get_file lỗi `fail_times` lần đầu (None = lỗi mãi), sau đó chép như local."""
    from fsspec.implementations.local import LocalFileSystem

    class FakeRemote(LocalFileSystem):
        protocol = "fakehf"
        cachable = False
        calls = 0
        tmp_paths = []

        def get_file(self, rpath, lpath, **kw):
            type(self).calls += 1
            type(self).tmp_paths.append(lpath)
            if fail_times is None or type(self).calls <= fail_times:
                raise TimeoutError("The read operation timed out")
            return super().get_file(rpath, lpath, **kw)
    return FakeRemote()


def _patch_remote(monkeypatch, repo, fs):
    import tools.inspect_vsasv as iv
    root = fs._strip_protocol(str(repo)).rstrip("/")
    monkeypatch.setattr(iv, "open_fs", lambda *a, **k: (fs, root, "sha-test"))
    monkeypatch.setattr("time.sleep", lambda s: None)


def test_remote_sample_retry_and_cleanup(tmp_path, monkeypatch):
    make_vsasv_repo(tmp_path / "repo")
    fs = _fake_remote_fs(fail_times=1)
    _patch_remote(monkeypatch, tmp_path / "repo", fs)
    res = inspect_main(["--repo", "x/y", "--out_dir", str(tmp_path / "out"), "--workers", "1"])
    assert res["warnings"] == [] and res["revision_sha"] == "sha-test"
    assert res["audio_sample"]["n"] == 8 and res["audio_sample"]["int16_exact"]["n_exact"] == 8
    # README: lỗi + thử lại thành công (2 lần gọi); 2 parquet mẫu: mỗi file một lần
    assert type(fs).calls == 4
    tmp_pq = [p for p in type(fs).tmp_paths if p.endswith(".parquet")]
    assert len(tmp_pq) == 2 and not any(__import__("os").path.exists(p) for p in tmp_pq)  # file tạm đã xoá


def test_remote_sample_fail_is_warning(tmp_path, monkeypatch):
    make_vsasv_repo(tmp_path / "repo")
    _patch_remote(monkeypatch, tmp_path / "repo", _fake_remote_fs(fail_times=None))
    out = tmp_path / "out"
    res = inspect_main(["--repo", "x/y", "--out_dir", str(out), "--workers", "1"])
    assert res["audio_sample"]["n"] == 0 and res["parquet"]["rows_total"] == 27
    assert any("2/2 parquet mẫu không đọc được" in w for w in res["warnings"])
    assert any("không tải được 1 file nhỏ" in w for w in res["warnings"])
    assert (out / "vsasv_inspect.json").exists() and (out / "meta_all.csv.gz").exists()
