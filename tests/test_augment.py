"""Test augment A0/A1 (common/augment.py), kho MUSAN (tools/prepare_musan.py) và nối vào Dataset/train."""
import json
import os
import pickle

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml

import common.train as train_mod
from common.audio import NB_SAMP, SAMPLE_RATE
from common.augment import (AUG_CONFIGS, Augment, MusanPool, aug_rng, build_augment, mix_snr,
                            opus_codec, opus_level, peak_guard, rawboost_ssi)
from common.data import AntiSpoofDataset, sample_rng
from common.score_export import main as export_main
from protocols.convert_asvspoof2019_la import main as convert_main
from tests.smoke_test import TINY_CFG
from tools.prepare_musan import hash_split
from tools.prepare_musan import main as prepare_musan

RB = AUG_CONFIGS["A1"]["rawboost"]


def speechlike(n=NB_SAMP, seed=0, amp=0.3):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SAMPLE_RATE
    x = amp * np.sin(2 * np.pi * 180 * t) * (1 + 0.6 * np.sin(2 * np.pi * 4 * t)) + 0.02 * rng.standard_normal(n)
    return np.clip(x, -1, 1).astype(np.float32)  # như load_audio: luôn trong [-1, 1]


# ----------------------------------------------------------------------------- MUSAN giả
@pytest.fixture(scope="module")
def musan(tmp_path_factory):
    """Cây MUSAN giả (noise/, music/, speech/) -> prepare_musan -> kho .npy. Có 1 file noise im lặng."""
    root = tmp_path_factory.mktemp("musan_src") / "musan"
    rng = np.random.default_rng(5)
    for cat, sub, n in (("noise", "free-sound", 14), ("music", "fma", 10), ("speech", "librivox", 3)):
        d = root / cat / sub
        d.mkdir(parents=True)
        for i in range(n):
            L = int(rng.integers(SAMPLE_RATE // 2, 6 * SAMPLE_RATE))
            x = np.zeros(L) if (cat == "noise" and i == 0) else rng.normal(0, 0.1, L)
            sf.write(str(d / f"{cat}-{sub}-{i:04d}.wav"), (np.clip(x, -1, 1) * 32767).astype(np.int16),
                     SAMPLE_RATE, subtype="PCM_16")
    out = tmp_path_factory.mktemp("musan_npy")
    prepare_musan(["--musan_dir", str(root), "--out_dir", str(out)])
    return {"src": root, "out": out}


def test_prepare_musan_split_and_pool(musan):
    split = pd.read_csv(musan["out"] / "musan_split.csv")
    assert set(split["category"]) == {"noise", "music"}, "speech phải bị loại"
    assert len(split) == 24 and list(split.columns) == ["rel_path", "category", "split", "n_samples"]
    assert {"train", "heldout"} == set(split["split"]), "cả hai phần phải có file (dữ liệu giả)"
    assert all(split["split"] == [hash_split(r) for r in split["rel_path"]])
    for s in ("train", "heldout"):
        idx = pd.read_csv(musan["out"] / f"musan_{s}_index.csv")
        data = np.load(musan["out"] / f"musan_{s}.npy")
        assert data.dtype == np.int16
        assert set(idx["rel_path"]) == set(split.loc[split["split"] == s, "rel_path"])
        for r in idx.itertuples():  # từng đoạn trong kho giống hệt file gốc
            x, _ = sf.read(str(musan["src"] / r.rel_path), dtype="int16")
            assert np.array_equal(data[r.offset:r.offset + r.length], x)
    train_ids = set(pd.read_csv(musan["out"] / "musan_train_index.csv")["rel_path"])
    held_ids = set(pd.read_csv(musan["out"] / "musan_heldout_index.csv")["rel_path"])
    assert not train_ids & held_ids


def test_prepare_musan_reuses_split_list(musan, tmp_path):
    # Danh sách chia có sẵn (protocols/musan_split.csv) được dùng nguyên, kể cả khi khác cách chia hash
    ref = pd.read_csv(musan["out"] / "musan_split.csv")
    ref["split"] = ["heldout" if i % 2 else "train" for i in range(len(ref))]
    lst = tmp_path / "musan_split.csv"
    ref.to_csv(lst, index=False)
    out = tmp_path / "out"
    prepare_musan(["--musan_dir", str(musan["src"]), "--out_dir", str(out), "--split_list", str(lst)])
    got = pd.read_csv(out / "musan_split.csv")
    assert got.sort_values("rel_path")["split"].tolist() == ref.sort_values("rel_path")["split"].tolist()
    # Tập file khác danh sách -> lỗi
    ref.iloc[:-1].to_csv(lst, index=False)
    with pytest.raises(ValueError, match="khác"):
        prepare_musan(["--musan_dir", str(musan["src"]), "--out_dir", str(tmp_path / "o2"), "--split_list", str(lst)])


def test_musan_pool_sample_and_pickle(musan):
    pool = MusanPool(str(musan["out"]), "train")
    rng = np.random.default_rng(0)
    for _ in range(30):
        seg = pool.sample(rng, NB_SAMP)
        assert seg is not None and seg.shape == (NB_SAMP,) and seg.dtype == np.float32
        assert np.sqrt(np.mean(seg ** 2)) > 1e-5, "không được trả đoạn im lặng"
    _ = pool.data
    blob = pickle.dumps(pool)  # gửi sang worker: không kéo theo dữ liệu
    assert len(blob) < 50_000
    assert pickle.loads(blob)._data is None


def test_musan_pool_rejects_speech(musan, tmp_path):
    idx = pd.read_csv(musan["out"] / "musan_train_index.csv")
    idx.loc[0, "category"] = "speech"
    (tmp_path / "musan_train.npy").write_bytes((musan["out"] / "musan_train.npy").read_bytes())
    idx.to_csv(tmp_path / "musan_train_index.csv", index=False)
    with pytest.raises(ValueError, match="speech"):
        MusanPool(str(tmp_path), "train")


# ----------------------------------------------------------------------------- từng bước
def test_rawboost_matches_original(monkeypatch):
    """Port == bản gốc SSL_Anti-spoofing (tests/reference/rawboost_ssl.py) khi cùng dãy số ngẫu nhiên.
    Bản gốc gọi int()/float() trên mảng 1 phần tử (lỗi trên numpy >= 2) -> vá DUY NHẤT randRange để trả y[0];
    số rút ra và thứ tự rút không đổi."""
    from tests.reference import rawboost_ssl as ref

    def rand_range(x1, x2, integer):
        y = np.random.uniform(low=x1, high=x2, size=(1,))[0]
        return int(y) if integer else y

    monkeypatch.setattr(ref, "randRange", rand_range)
    for s in (0, 1, 7, 123):
        x = speechlike(seed=s).astype(np.float64)
        np.random.seed(s)
        a = ref.SSI_additive_noise(x, RB["SNRmin"], RB["SNRmax"], RB["nBands"], RB["minF"], RB["maxF"],
                                   RB["minBW"], RB["maxBW"], RB["minCoeff"], RB["maxCoeff"], RB["minG"],
                                   RB["maxG"], SAMPLE_RATE)
        b = rawboost_ssi(x, np.random.RandomState(s), **RB)
        assert np.array_equal(a, b)


def test_rawboost_snr_in_range():
    x = speechlike().astype(np.float64)
    for s in range(10):
        y = rawboost_ssi(x, np.random.default_rng(s), **RB)
        snr = 10 * np.log10(np.sum(x ** 2) / np.sum((y - x) ** 2))
        assert RB["SNRmin"] - 1e-6 <= snr <= RB["SNRmax"] + 1e-6


def test_mix_snr_exact():
    x = speechlike()
    n = np.random.default_rng(3).normal(0, 0.05, NB_SAMP).astype(np.float32)
    for snr in (5.0, 12.3, 20.0):
        y = mix_snr(x, n, snr)
        meas = 10 * np.log10(np.mean(x.astype(np.float64) ** 2) / np.mean((y - x) ** 2))
        assert abs(meas - snr) < 1e-3


def test_peak_guard_scales_not_clips():
    x = np.array([0.5, -2.0, 1.0])
    assert np.allclose(peak_guard(x), [0.25, -1.0, 0.5])
    y = np.array([0.5, -0.9])
    assert peak_guard(y) is y


def test_opus_length_and_bitrate_monotonic():
    x = speechlike()
    sizes = []
    for k in (8, 16, 24, 32):
        y, nbytes = opus_codec(x, k)
        assert y.shape == x.shape and y.dtype == np.float32 and np.all(np.isfinite(y))
        sizes.append(nbytes)
        # nén có mất mát nhưng vẫn giống tín hiệu (không trễ mẫu)
        assert np.corrcoef(x, y)[0, 1] > 0.9
    assert sizes == sorted(sizes), f"bitrate phải tăng theo kbps: {sizes}"
    assert opus_level(8) == pytest.approx(0.992) and opus_level(32) == pytest.approx(0.896)


# ----------------------------------------------------------------------------- chuỗi A1
def test_build_augment():
    assert build_augment("A0") is None and build_augment(None) is None
    with pytest.raises(ValueError, match="musan_dir"):
        build_augment("A1", None)
    with pytest.raises(ValueError):
        build_augment("A9", None)


def test_a1_output_valid_and_deterministic(musan):
    aug = Augment("A1", str(musan["out"]))
    applied = {"rawboost": 0, "musan": 0, "opus": 0}
    N = 160
    for i in range(N):
        x = speechlike(seed=i, amp=0.9)  # biên độ lớn để chạm ngưỡng peak_guard
        y = aug(x, aug_rng(0, 0, i))
        assert y.shape == x.shape and y.dtype == np.float32
        assert np.all(np.isfinite(y)) and np.max(np.abs(y)) <= 1.0 + 1e-6
        for k in aug.last:
            applied[k] += 1
        y2 = aug(x, aug_rng(0, 0, i))
        assert np.array_equal(y, y2), "cùng rng phải cho cùng kết quả"
    for k, c in applied.items():  # p = 0,5 mỗi bước, độc lập
        assert 0.35 < c / N < 0.65, (k, c)
    x = speechlike()
    assert not np.array_equal(aug(x, aug_rng(0, 0, 1)), aug(x, aug_rng(0, 1, 1))), "epoch khác phải khác"


def test_a1_musan_snr_in_range(musan, monkeypatch):
    aug = Augment("A1", str(musan["out"]))
    aug.cfg["p"] = {"rawboost": 0.0, "musan": 1.0, "opus": 0.0}
    lo, hi = aug.cfg["musan"]["snr_db"]
    for i in range(20):
        x = speechlike(seed=i, amp=0.1)
        y = aug(x, aug_rng(1, 0, i))
        snr = aug.last["musan"]
        assert lo <= snr <= hi
        meas = 10 * np.log10(np.mean(x.astype(np.float64) ** 2) / np.mean((y.astype(np.float64) - x) ** 2))
        assert abs(meas - snr) < 0.05  # biên độ nhỏ: không bị peak_guard thu nhỏ


def test_a1_silent_input_ok(musan):
    aug = Augment("A1", str(musan["out"]))
    y = aug(np.zeros(NB_SAMP, np.float32), aug_rng(0, 0, 0))
    assert np.all(np.isfinite(y)) and y.shape == (NB_SAMP,)


# ----------------------------------------------------------------------------- Dataset
@pytest.fixture(scope="module")
def protos(fake_la, tmp_path_factory):
    out = tmp_path_factory.mktemp("proto_aug")
    convert_main(["--src", fake_la["proto_dir"], "--out_dir", str(out), "--no_count_check"])
    return out


class Recorder:
    """augment giả: ghi lại đoạn được đưa vào, trả nguyên."""

    def __init__(self):
        self.seen = {}

    def __call__(self, x, rng):
        self.seen[len(self.seen)] = x.copy()
        return x


def test_a1_uses_same_crop_as_a0(fake_la, protos):
    p = str(protos / "asvspoof2019_la_train.csv")
    a0 = AntiSpoofDataset(p, fake_la["audio_dir"]["train"], mode="train", seed=1)
    rec = Recorder()
    a1 = AntiSpoofDataset(p, fake_la["audio_dir"]["train"], mode="train", seed=1, augment=rec)
    for ds in (a0, a1):
        ds.set_epoch(3)
    for i in range(len(a0)):
        x0 = a0[i][0].numpy()
        a1[i]
        assert np.array_equal(rec.seen[i], x0), "A1 phải cắt đúng đoạn như A0"
    # rng augment tách khỏi rng cắt đoạn
    assert not np.array_equal(aug_rng(1, 3, 0).random(4), sample_rng(1, 3, 0).random(4))


def test_dataset_augment_only_train(fake_la, protos):
    p = str(protos / "asvspoof2019_la_dev.csv")
    for mode in ("window", "full"):
        with pytest.raises(ValueError, match="train"):
            AntiSpoofDataset(p, fake_la["audio_dir"]["dev"], mode=mode, augment=Recorder())


def test_dataset_a1_real_augment(fake_la, protos, musan):
    p = str(protos / "asvspoof2019_la_train.csv")
    aug = build_augment("A1", str(musan["out"]))
    ds = AntiSpoofDataset(p, fake_la["audio_dir"]["train"], mode="train", seed=0, augment=aug)
    ref = AntiSpoofDataset(p, fake_la["audio_dir"]["train"], mode="train", seed=0)
    changed = 0
    for i in range(len(ds)):
        x, y, fid = ds[i]
        assert x.shape == (NB_SAMP,) and y == ref[i][1] and fid == ref[i][2]
        changed += int(not np.array_equal(x.numpy(), ref[i][0].numpy()))
    assert changed >= len(ds) // 2


# ----------------------------------------------------------------------------- train
def test_train_smoke_a1_and_resume_guard(fake_la, protos, musan, tmp_path, monkeypatch):
    monkeypatch.setattr(train_mod, "MAX_EPOCHS", 2)
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(yaml.safe_dump(TINY_CFG))
    data = ["--train_protocol", str(protos / "asvspoof2019_la_train.csv"),
            "--train_audio_dir", fake_la["audio_dir"]["train"],
            "--dev_protocol", str(protos / "asvspoof2019_la_dev.csv"),
            "--dev_audio_dir", fake_la["audio_dir"]["dev"], "--ext", ".flac"]
    out = tmp_path / "run_a1"
    base = ["--config", str(cfg), "--seed", "0", "--out_dir", str(out), "--limit_batches", "3",
            "--num_workers", "0", *data]
    st = train_mod.main([*base, "--aug", "A1", "--musan_dir", str(musan["out"]), "--max_minutes", "1e-6"])
    assert st["state"] == "paused"
    used = yaml.safe_load((out / "config_used.yaml").read_text(encoding="utf-8"))
    env = json.loads((out / "env.json").read_text(encoding="utf-8"))
    assert used["augment"]["name"] == "A1" and env["aug"] == "A1"
    assert used["augment"]["p"] == {"rawboost": 0.5, "musan": 0.5, "opus": 0.5}
    assert len(used["augment"]["musan_index_md5"]) == 32
    with pytest.raises(ValueError, match="augment"):  # resume nhầm sang A0
        train_mod.main([*base, "--aug", "A0"])
    st = train_mod.main([*base, "--aug", "A1", "--musan_dir", str(musan["out"])])  # resume đúng
    assert st["state"] == "finished" and st["last_epoch"] == 1
    # File điểm: tên phải mang đúng augment của checkpoint
    exp = ["--checkpoint", str(out / "best.pt"), "--protocol", str(protos / "asvspoof2019_la_dev.csv"),
           "--audio_dir", fake_la["audio_dir"]["dev"], "--ext", ".flac", "--mode", "window",
           "--train_name", "la19", "--test_name", "la19dev", "--seed", "0", "--out_dir", str(tmp_path / "sc"),
           "--batch_size", "4"]
    with pytest.raises(ValueError, match="augment A1"):
        export_main([*exp, "--aug", "A0"])
    assert export_main([*exp, "--aug", "A1"]).endswith("tiny_la19_la19dev_A1_seed0.txt")
    # Ngược lại: run A0 không được resume bằng A1
    out0 = tmp_path / "run_a0"
    base0 = [*base[:4], "--out_dir", str(out0), *base[6:]]
    train_mod.main([*base0, "--max_minutes", "1e-6"])
    assert "augment" not in yaml.safe_load((out0 / "config_used.yaml").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="augment"):
        train_mod.main([*base0, "--aug", "A1", "--musan_dir", str(musan["out"])])


# ============================================================================= A1b (kho Opus làm sẵn)
from common.audio import load_audio, prepare  # noqa: E402
from common.augment import OpusBank, bank_part_paths, bank_rng, opus_decode  # noqa: E402
from tools.build_opus_bank import main as build_bank  # noqa: E402

N_TRAIN_CHUNK = 5  # 16 file train giả -> 4 phần mỗi biến thể


def bank_args(fake_la, protos, musan, out, variants="0-7", extra=()):
    return ["--protocol", str(protos / "asvspoof2019_la_train.csv"), "--audio_dir", fake_la["audio_dir"]["train"],
            "--ext", ".flac", "--musan_dir", str(musan["out"]), "--out_dir", str(out), "--variants", variants,
            "--chunk", str(N_TRAIN_CHUNK), "--workers", "1", *extra]


@pytest.fixture(scope="module")
def bank(fake_la, protos, musan, tmp_path_factory):
    out = tmp_path_factory.mktemp("opus_bank")
    summ = build_bank(bank_args(fake_la, protos, musan, out))
    assert summ["remaining_parts"] == 0
    return out


def test_bank_layout_and_resume(fake_la, protos, musan, bank):
    n = fake_la["n"]["train"]
    csvs = sorted(bank.glob("v*/part*.csv"))
    assert len(csvs) == 8 * 4 and (bank / "bank_config.json").exists()
    cfg = json.loads((bank / "bank_config.json").read_text(encoding="utf-8"))
    assert cfg["chain"]["order"] == ["rawboost", "musan", "opus"] and cfg["seed_tag"] == 2
    assert cfg["chain"]["p"] == AUG_CONFIGS["A1"]["p"] and cfg["chain"]["opus"] == AUG_CONFIGS["A1"]["opus"]
    df = pd.concat([pd.read_csv(p) for p in csvs])
    assert len(df) == 8 * n and sorted(df["variant_id"].unique()) == list(range(8))
    # Chạy lại: không làm lại phần nào; xóa một phần rồi chạy lại -> cùng index, cùng âm thanh sau giải nén
    # (byte OGG khác ở số serial luồng, libsndfile chọn ngẫu nhiên; âm thanh Opus thì giống hệt)
    b, c = bank_part_paths(str(bank), 3, 2)
    old = OpusBank(str(bank), K=8)
    fids = pd.read_csv(c)["file_id"].tolist()
    old_audio = [old.get(f, 3) for f in fids]
    old_csv = open(c, encoding="utf-8").read()
    old.close()  # Windows: không ghi đè được file đang mở
    os.remove(c)
    summ = build_bank(bank_args(fake_la, protos, musan, bank))
    assert summ["remaining_parts"] == 0 and summ["n_entries"] == 8 * n
    assert open(c, encoding="utf-8").read() == old_csv
    new = OpusBank(str(bank), K=8)
    assert new.index_md5 == old.index_md5
    for f, y in zip(fids, old_audio):
        assert np.array_equal(new.get(f, 3), y)


def test_bank_entries_match_chain_and_stats(fake_la, protos, musan, bank):
    aug = Augment("A1b", str(musan["out"]), opus_bank_dir=str(bank))
    ob = aug.bank
    p = protos / "asvspoof2019_la_train.csv"
    fids = pd.read_csv(p)["file_id"].tolist()
    ob.check_files(fids)
    lo, hi = AUG_CONFIGS["A1b"]["opus"]["kbps"]
    rb = ms = 0
    for fid in fids:
        x = load_audio(os.path.join(fake_la["audio_dir"]["train"], fid + ".flac"))
        for k in range(8):
            y = ob.get(fid, k)
            assert y.shape == x.shape and y.dtype == np.float32
            assert np.all(np.isfinite(y)) and np.max(np.abs(y)) <= 1.0 + 1e-6
            m = ob.meta(fid, k)
            assert lo <= m["opus"] <= hi
            rb += m["rawboost"]
            ms += m["musan"] is not None
        # Kho = đúng bank_entry với rng default_rng([2, k, md5(file_id)]) (không phụ thuộc thứ tự / seed train)
        data, meta = aug.bank_entry(x, bank_rng(2, 5, fid))
        assert np.array_equal(peak_guard(opus_decode(data, x.shape[0])), ob.get(fid, 5))
        assert meta["kbps"] == pytest.approx(ob.meta(fid, 5)["opus"])
    N = len(fids) * 8
    assert 0.3 < rb / N < 0.7 and 0.3 < ms / N < 0.7, (rb, ms, N)  # cờ RawBoost/MUSAN p = 0,5 trong kho
    assert opus_decode(ob.read_bytes(0), int(ob.n_samples[0])).shape == (int(ob.n_samples[0]),)


def test_a1b_dataset_crop_and_branches(fake_la, protos, musan, bank):
    p = str(protos / "asvspoof2019_la_train.csv")
    aug = build_augment("A1b", str(musan["out"]), str(bank))
    ds = AntiSpoofDataset(p, fake_la["audio_dir"]["train"], mode="train", seed=2, augment=aug)
    a0 = AntiSpoofDataset(p, fake_la["audio_dir"]["train"], mode="train", seed=2)
    n_bank = n_clean = n_total = 0
    variants = set()
    for epoch in range(6):
        ds.set_epoch(epoch)
        a0.set_epoch(epoch)
        for i in range(len(ds)):
            x, _, fid = ds[i]
            x = x.numpy()
            assert x.shape == (NB_SAMP,) and x.dtype == np.float32
            last = dict(aug.last)
            n_total += 1
            if "bank_variant" in last:  # nhánh Opus: biến thể cả file, cắt ĐÚNG vị trí của A0
                k = last["bank_variant"]
                variants.add(k)
                exp = prepare(aug.bank.get(fid, k), "train", sample_rng(2, epoch, i))
                assert np.array_equal(x, exp)
                n_bank += 1
            elif not last:  # không bước nào áp -> giống hệt A0
                assert np.array_equal(x, a0[i][0].numpy())
                n_clean += 1
            else:
                assert "opus" not in last
            y2 = ds[i][0].numpy()
            assert np.array_equal(x, y2), "cùng (seed, epoch, idx) phải cho cùng kết quả"
    assert 0.35 < n_bank / n_total < 0.65, (n_bank, n_total)
    assert n_clean > 0 and len(variants) >= 6


def test_a1b_errors_and_more_variants(fake_la, protos, musan, bank, tmp_path):
    with pytest.raises(ValueError, match="opus_bank_dir"):
        build_augment("A1b", str(musan["out"]), None)
    builder = Augment("A1b", str(musan["out"]))  # không có kho: chỉ để tạo kho
    with pytest.raises(TypeError):
        builder(speechlike(), aug_rng(0, 0, 0))
    fids = pd.read_csv(protos / "asvspoof2019_la_train.csv")["file_id"].tolist()
    # K lớn hơn số biến thể đã làm -> báo thiếu ngay khi tạo Dataset
    with pytest.raises(ValueError, match="thiếu"):
        OpusBank(str(bank), K=10).check_files(fids)
    # Thêm biến thể 8–9 vào thư mục MỚI, ghép với kho cũ: không phải làm lại 0–7
    extra = tmp_path / "bank_extra"
    build_bank(bank_args(fake_la, protos, musan, extra, variants="8-9"))
    ob = OpusBank(f"{bank},{extra}", K=10)
    ob.check_files(fids)
    assert ob.K == 10 and len(ob) == len(fids)
    assert ob.index_md5 != OpusBank(str(bank), K=8).index_md5
    with pytest.raises(ValueError, match="trùng"):
        OpusBank([str(bank), str(bank)], K=8)
    # Tham số chuỗi / MUSAN khác kho -> lỗi
    bad = tmp_path / "bad"
    bad.mkdir()
    cfg = json.loads((bank / "bank_config.json").read_text(encoding="utf-8"))
    cfg["chain"]["opus"]["kbps"] = [6.0, 32.0]
    (bad / "bank_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="chain"):
        OpusBank(str(bad), K=8)
    with pytest.raises(ValueError, match="MUSAN"):
        OpusBank(str(bank), K=8, musan_index_md5="0" * 32)
    # Kho chỉ làm từ tập train
    with pytest.raises(ValueError, match="train"):
        args = bank_args(fake_la, protos, musan, tmp_path / "dev")
        args[1] = str(protos / "asvspoof2019_la_dev.csv")
        build_bank(args)


def test_a1b_pickle_for_workers(musan, bank):
    aug = build_augment("A1b", str(musan["out"]), str(bank))
    aug.bank.read_bytes(0)  # mở file handle
    blob = pickle.dumps(aug)
    aug2 = pickle.loads(blob)
    assert aug2.bank._fh == {} and aug2.musan._data is None
    assert len(blob) < 200_000
    assert aug.describe()["bank"]["K"] == 8 and len(aug.describe()["bank"]["index_md5"]) == 32


def test_train_smoke_a1b_and_resume_guard(fake_la, protos, musan, bank, tmp_path, monkeypatch):
    monkeypatch.setattr(train_mod, "MAX_EPOCHS", 2)
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(yaml.safe_dump(TINY_CFG))
    data = ["--train_protocol", str(protos / "asvspoof2019_la_train.csv"),
            "--train_audio_dir", fake_la["audio_dir"]["train"],
            "--dev_protocol", str(protos / "asvspoof2019_la_dev.csv"),
            "--dev_audio_dir", fake_la["audio_dir"]["dev"], "--ext", ".flac"]
    out = tmp_path / "run_a1b"
    base = ["--config", str(cfg), "--seed", "0", "--out_dir", str(out), "--limit_batches", "3",
            "--num_workers", "0", *data, "--musan_dir", str(musan["out"])]
    st = train_mod.main([*base, "--aug", "A1b", "--opus_bank_dir", str(bank), "--max_minutes", "1e-6"])
    assert st["state"] == "paused"
    used = yaml.safe_load((out / "config_used.yaml").read_text(encoding="utf-8"))
    assert used["augment"]["name"] == "A1b" and used["augment"]["bank"]["K"] == 8
    with pytest.raises(ValueError, match="augment"):  # resume nhầm sang A1
        train_mod.main([*base, "--aug", "A1"])
    st = train_mod.main([*base, "--aug", "A1b", "--opus_bank_dir", str(bank)])
    assert st["state"] == "finished"
    exp = ["--checkpoint", str(out / "best.pt"), "--protocol", str(protos / "asvspoof2019_la_dev.csv"),
           "--audio_dir", fake_la["audio_dir"]["dev"], "--ext", ".flac", "--mode", "window",
           "--train_name", "la19", "--test_name", "la19dev", "--seed", "0", "--out_dir", str(tmp_path / "sc"),
           "--batch_size", "4"]
    with pytest.raises(ValueError, match="augment A1b"):
        export_main([*exp, "--aug", "A1"])
    assert export_main([*exp, "--aug", "A1b"]).endswith("tiny_la19_la19dev_A1b_seed0.txt")


def test_aug_speed_reports_a1b(fake_la, protos, musan, bank):
    from tools.aug_speed import main as aug_speed
    res = aug_speed(["--protocol", str(protos / "asvspoof2019_la_train.csv"), "--audio_dir",
                     fake_la["audio_dir"]["train"], "--ext", ".flac", "--musan_dir", str(musan["out"]),
                     "--opus_bank_dir", str(bank), "--n", "8"])
    assert set(res["getitem_ms"]) == {"A0", "A1", "A1b"} and all(v > 0 for v in res["getitem_ms"].values())
