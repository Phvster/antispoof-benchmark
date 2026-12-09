"""Test protocols/convert_vsasv.py + tools/decode_vsasv.py trên "repo HF" giả đúng schema VSASV
(audio struct{array: list<double>, sampling_rate}, cột file / label = người nói / utt_type)."""
import os
import tarfile

import numpy as np
import pandas as pd
import pytest
from scipy.signal import resample_poly

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("fsspec")

from common.audio import load_audio  # noqa: E402
from common.data import read_protocol  # noqa: E402
from protocols import convert_vsasv as cv  # noqa: E402
from tools.decode_vsasv import main as decode_main, to_int16  # noqa: E402
from tools.inspect_vsasv import main as inspect_main  # noqa: E402

RNG = np.random.default_rng(7)
SR = {"bonafide": 16000, "voice_conversion": 40000, "adversarial_attack": 16000, "replay": 16000}
SUBDIR = {"bonafide": "bonafide", "voice_conversion": "voice_conversion", "adversarial_attack": "adversarial_attack",
          "replay": "replay"}


def fake_rows():
    """G1: 10 người (thật + VC + AP), G2: 5 người (thật + replay), G3: 20 người (chỉ thật). Số câu khác nhau."""
    rows, s = [], 0
    for group, n_spk in (("G1", 10), ("G2", 5), ("G3", 20)):
        for _ in range(n_spk):
            spk = f"id{s:05d}"
            n_b = int(RNG.integers(2, 6))
            for i in range(n_b):  # hai kiểu đường dẫn thật như bản thật
                rows.append((spk, "bonafide", f"{spk}/{i:05d}.wav" if i % 2 else f"{spk}/bonafide/{i:05d}.wav"))
            if group == "G1":
                for i in range(int(RNG.integers(2, 5))):
                    rows.append((spk, "voice_conversion", f"{spk}/voice_conversion/{spk}_vc_{i:05d}.wav"))
                    rows.append((spk, "adversarial_attack", f"{spk}/adversarial_attack/{s * 10 + i:05d}.wav"))
            if group == "G2":
                for i in range(3):
                    rows.append((spk, "replay", f"{spk}/replay/{spk}_replay_{i:05d}.wav"))
            s += 1
    return rows


def audio_of(typ):
    sr = SR[typ]
    n = int(RNG.integers(sr // 4, sr // 2))
    x = RNG.integers(-20000, 20000, n).astype(np.float64) / 32768.0
    if typ in ("voice_conversion", "adversarial_attack"):
        x = x + RNG.normal(0, 3e-6, n)  # lệch lưới int16 như bản thật (~38% câu mẫu)
    return x, sr


def make_repo(root, rows, per_file=17, row_group_size=5):
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text("---\nlicense: cc-by-nc-4.0\n---\n", encoding="utf-8")
    audio_t = pa.struct([("array", pa.list_(pa.float64())), ("sampling_rate", pa.int64())])
    truth = {}
    order = list(range(len(rows)))
    RNG.shuffle(order)  # dòng xáo giữa các parquet như bản thật không theo người nói
    chunks = [order[i:i + per_file] for i in range(0, len(order), per_file)]
    for k, ch in enumerate(chunks):
        arrays, srs = [], []
        for j in ch:
            x, sr = audio_of(rows[j][1])
            arrays.append(x)
            srs.append(sr)
            truth[rows[j][2]] = (x, sr)
        t = pa.table({
            "file": [rows[j][2] for j in ch],
            "audio": pa.array([{"array": a, "sampling_rate": s} for a, s in zip(arrays, srs)], type=audio_t),
            "label": [rows[j][0] for j in ch],
            "utt_type": [rows[j][1] for j in ch],
        })
        path = root / "data" / f"train-{k:05d}-of-{len(chunks):05d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, str(path), row_group_size=row_group_size)
    return truth


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vsasv")
    rows = fake_rows()
    truth = make_repo(tmp / "repo", rows)
    inspect_main(["--local_dir", str(tmp / "repo"), "--out_dir", str(tmp / "inspect"), "--workers", "2"])
    proto = tmp / "proto"
    res = cv.main(["--meta", str(tmp / "inspect" / "meta_all.csv.gz"), "--out_dir", str(proto), "--no_count_check"])
    return tmp, rows, truth, proto, res


def test_convert_split(pipeline):
    tmp, rows, truth, proto, res = pipeline
    assert res["errors"]  # dữ liệu giả không khớp số liệu revision -> có cảnh báo, không dừng (--no_count_check)
    spk = pd.read_csv(proto / "vsasv_speakers.csv", dtype=str)
    assert len(spk) == 35 and set(spk["group"]) == {"G1", "G2", "G3"}
    cnt = spk.groupby(["group", "split"]).size().to_dict()
    assert cnt[("G1", "test")] == 2 and cnt[("G3", "test")] == 4  # 1 người / khối 5
    assert cnt[("G3", "dev")] in (1, 2)  # 16 người còn lại -> khối 10 đủ (1 người) + khối 6 (xác suất 0,6)

    p = {k: read_protocol(str(proto / v)) for k, v in cv.OUT_FILES.items()}
    sp = {k: set(p[k]["speaker_id"]) for k in ("train", "dev", "test")}
    assert not (sp["train"] & sp["dev"]) and not (sp["train"] & sp["test"]) and not (sp["dev"] & sp["test"])
    assert len(p["train"]) + len(p["dev"]) + len(p["test"]) == len(rows)
    assert set(p["test"]["subset"]) == {"eval"} and set(p["dev"]["subset"]) == {"dev"}

    # nhãn: chỉ bonafide = 1, attack đúng mã; file_id từ đường dẫn
    allp = pd.concat([p["train"], p["dev"], p["test"]])
    typ = {r[2][:-4].replace("/", "-"): r[1] for r in rows}
    for fid, lab, att in zip(allp["file_id"], allp["label"], allp["attack_id"]):
        assert lab == (typ[fid] == "bonafide") and att == cv.ATTACK[typ[fid]]

    # testmatched = test của người nói G1 + G2
    grp = spk.set_index("speaker_id")["group"]
    assert set(p["testmatched"]["speaker_id"]) == {s for s in sp["test"] if grp[s] in ("G1", "G2")}
    assert set(p["testmatched"]["file_id"]) <= set(p["test"]["file_id"])

    # chạy lại -> giống hệt; --speakers_ref khác -> dừng
    again = cv.main(["--meta", str(tmp / "inspect" / "meta_all.csv.gz"), "--out_dir", str(tmp / "proto2"),
                     "--no_count_check", "--speakers_ref", str(proto / "vsasv_speakers.csv")])
    assert again["md5"] == res["md5"]
    bad = tmp / "bad_speakers.csv"
    bad.write_text((proto / "vsasv_speakers.csv").read_text().replace(",train,", ",dev,", 1))
    with pytest.raises(ValueError, match="chia tập đã đổi"):
        cv.main(["--meta", str(tmp / "inspect" / "meta_all.csv.gz"), "--out_dir", str(tmp / "proto3"),
                 "--no_count_check", "--speakers_ref", str(bad)])


def test_pool_caps():
    rows = []
    for spk, nb, nv in (("a", 50, 300), ("b", 10, 5)):
        rows += [(spk, "bonafide", i) for i in range(nb)] + [(spk, "voice_conversion", i) for i in range(nv)]
    df = pd.DataFrame(rows, columns=["speaker_id", "utt_type", "i"])
    df["file_id"] = [f"{a}-{b}-{i:05d}" for a, b, i in rows]
    pool = cv.make_pool(df)
    c = pool.groupby(["speaker_id", "utt_type"]).size().to_dict()
    assert c == {("a", "bonafide"): 40, ("a", "voice_conversion"): 200, ("b", "bonafide"): 10,
                 ("b", "voice_conversion"): 5}
    a_bona = pool[(pool.speaker_id == "a") & (pool.utt_type == "bonafide")]["i"]
    assert list(a_bona) != list(range(40))  # chọn ngẫu nhiên, không lấy 40 câu đầu
    # không phụ thuộc thứ tự dòng
    shuffled = df.sample(frac=1, random_state=1)
    assert set(cv.make_pool(shuffled).index) == set(pool.index)


def test_count_check_fails_without_flag(pipeline):
    tmp = pipeline[0]
    with pytest.raises(ValueError, match="Không khớp số liệu"):
        cv.main(["--meta", str(tmp / "inspect" / "meta_all.csv.gz"), "--out_dir", str(tmp / "proto_x")])


def test_to_int16():
    x = np.array([0.0, 1.0, -1.0, 0.5 + 0.3 / 32768, 1e-6])
    q, st = to_int16(x, 16000)
    assert q.tolist() == [0, 32767, -32768, 16384, 0]
    assert st["clipped"] == 1 and st["offgrid"] == 2 and st["n_in"] == 5
    y = RNG.uniform(-0.5, 0.5, 40000)
    q, st = to_int16(y, 40000)
    assert q.size == 16000 and st["n_in"] == 40000
    assert np.array_equal(q, np.round(resample_poly(y, 2, 5) * 32768).astype(np.int16))
    with pytest.raises(ValueError):
        to_int16(y, 22050)


def test_decode_end_to_end(pipeline):
    tmp, rows, truth, proto, _ = pipeline
    out = tmp / "dec"
    res = decode_main(["--source", str(proto / "vsasv_source.csv"),
                       "--protocol", f"{proto / 'vsasv_dev.csv'}=dev", f"{proto / 'vsasv_test.csv'}=test",
                       "--local_dir", str(tmp / "repo"), "--out_tar", str(out / "devtest.tar"),
                       "--manifest", str(out / "manifest.csv"), "--stats_out", str(out / "stats.json"),
                       "--prefetch", "2"])
    dev, test = read_protocol(str(proto / "vsasv_dev.csv")), read_protocol(str(proto / "vsasv_test.csv"))
    assert res["n_files"] == len(dev) + len(test)
    assert res["stats"]["voice_conversion"]["files_with_offgrid"] == res["stats"]["voice_conversion"]["n_files"]
    assert res["stats"]["bonafide"]["files_with_offgrid"] == 0

    with tarfile.open(out / "devtest.tar") as t:
        names = t.getnames()
        t.extractall(out / "x", filter="data")
    assert sorted(names) == sorted([f"dev/{f}.npy" for f in dev["file_id"]] + [f"test/{f}.npy" for f in test["file_id"]])
    src = pd.read_csv(proto / "vsasv_source.csv", dtype=str).set_index("file_id")
    man = pd.read_csv(out / "manifest.csv", dtype={"file_id": str}).set_index("file_id")
    for sub, df in (("dev", dev), ("test", test)):
        for fid in df["file_id"]:
            x, sr = truth[src.at[fid, "file"]]
            got = load_audio(str(out / "x" / sub / f"{fid}.npy"))
            ref = resample_poly(x, 2, 5) if sr == 40000 else x
            assert got.size == ref.size and np.max(np.abs(got - ref)) <= 0.5 / 32768 + 1e-9
            assert int(man.at[fid, "n_samples"]) == ref.size and int(man.at[fid, "sr_src"]) == sr


def test_decode_detects_row_mismatch(pipeline):
    tmp, _, _, proto, _ = pipeline
    src = pd.read_csv(proto / "vsasv_source.csv", dtype=str, keep_default_na=False)
    dev = read_protocol(str(proto / "vsasv_dev.csv"))
    i = src.index[src["file_id"] == dev["file_id"].iloc[0]][0]
    src.loc[i, "file"] = "id99999/00000.wav"  # dòng parquet không còn khớp source
    bad = tmp / "bad_source.csv"
    src.to_csv(bad, index=False)
    with pytest.raises(ValueError, match="!="):
        decode_main(["--source", str(bad), "--protocol", f"{proto / 'vsasv_dev.csv'}=dev",
                     "--local_dir", str(tmp / "repo"), "--out_tar", str(tmp / "bad.tar"),
                     "--manifest", str(tmp / "bad_manifest.csv")])
    assert not os.path.exists(tmp / "bad.tar")


def test_subset_scores(tmp_path):
    from tools.subset_scores import subset
    proto = tmp_path / "sub.csv"
    proto.write_text("file_id,speaker_id,label,attack_id,subset\na,s1,1,-,eval\nc,s2,0,vc,eval\n", encoding="utf-8")
    sc = tmp_path / "aasist_l_la19_vsasvtest_A0_seed0.txt"
    sc.write_text("a 1.5\nb -2.0\nc -0.25\n", encoding="utf-8")
    out = subset(str(sc), str(proto), "vsasvtestmatched")
    assert os.path.basename(out) == "aasist_l_la19_vsasvtestmatched_A0_seed0.txt"
    assert open(out, encoding="utf-8").read() == "a 1.5\nc -0.25\n"
    sc.write_text("a 1.5\nb -2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="thiếu"):
        subset(str(sc), str(proto), "vsasvtestmatched")
