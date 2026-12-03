"""Augmentation A0 / A1 — DÙNG CHUNG (A và B). Mọi tham số nằm trong AUG_CONFIGS, không rải ra file khác.

A0 = không augment.
A1 = RawBoost cấu hình 3 + MUSAN (noise + music) SNR 5–20 dB + Opus 8–32 kbps. Đã chốt với B (03/12/2026):
- Mỗi loại áp với xác suất p = 0,5, độc lập (~12,5 % mẫu vẫn sạch).
- Thứ tự RawBoost -> MUSAN -> Opus (nhiễu ở nguồn trước, nén codec khi truyền sau, như cuộc gọi thật).
- RawBoost 3 = SSI_additive_noise, tham số mặc định của SSL_Anti-spoofing (SNR 10–40 dB, 5 dải,
  tần số 20–8000 Hz, băng thông 100–1000 Hz, hệ số 10–100, gain 0).
- MUSAN chỉ noise + music, BỎ speech (giọng người thật trộn vào mẫu giả làm mờ nhãn). Tiếng người nói nền
  sẽ thử riêng trên một tập CHẤM sau này, không dùng để train.
- MUSAN chia 80 % train / 20 % để dành (heldout) theo hash đường dẫn file; danh sách ở protocols/musan_split.csv.
- Opus qua soundfile (libsndfile >= 1.1, OGG/Opus), nén + giải nén trong bộ nhớ.
- Train A1 từ đầu, giống A0. Chỉ áp cho tập TRAIN; dev/eval không bao giờ bị augment.

Augment áp SAU khi cắt đoạn NB_SAMP mẫu (pad_random), nên A1 dùng đúng cùng đoạn cắt như A0.
(SSL_Anti-spoofing gốc áp RawBoost trên cả file rồi mới cắt; với nhiễu cộng tĩnh, khác biệt duy nhất là
năng lượng dùng để tính SNR lấy trên đoạn cắt thay vì cả file.)

Tính ngẫu nhiên: augment dùng rng riêng aug_rng(seed, epoch, idx) = default_rng([seed, epoch, idx, 1]),
TÁCH khỏi rng cắt đoạn default_rng([seed, epoch, idx]) -> kết quả không phụ thuộc num_workers hay resume.

Biên độ: sau mỗi bước, nếu max|x| > 1 thì chia cả tín hiệu cho max|x| (thu nhỏ, không cắt đỉnh).
"""
from __future__ import annotations

import copy
import io
import os

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

from common.audio import SAMPLE_RATE, pad_random

AUG_NAMES = ("A0", "A1")

AUG_CONFIGS: dict[str, dict | None] = {
    "A0": None,
    "A1": {
        "order": ["rawboost", "musan", "opus"],
        "p": {"rawboost": 0.5, "musan": 0.5, "opus": 0.5},
        # Mặc định main_SSL_LA.py (SSL_Anti-spoofing, commit 4acaa61), --algo 3
        "rawboost": {"algo": 3, "SNRmin": 10, "SNRmax": 40, "nBands": 5, "minF": 20, "maxF": 8000,
                     "minBW": 100, "maxBW": 1000, "minCoeff": 10, "maxCoeff": 100, "minG": 0, "maxG": 0},
        "musan": {"snr_db": [5.0, 20.0], "categories": ["noise", "music"], "split": "train"},
        # Bitrate danh định, đều trong khoảng; libsndfile chỉ nhận compression_level -> xem opus_level()
        "opus": {"kbps": [8.0, 32.0]},
    },
}

AUG_SEED_TAG = 1  # phần tử thứ 4 của seed rng augment, để tách khỏi rng cắt đoạn [seed, epoch, idx]
SILENCE_RMS = 1e-5  # dưới mức này coi là im lặng (không tính được SNR)


def aug_rng(seed: int, epoch: int, idx: int) -> np.random.Generator:
    """rng augment của một mẫu train: default_rng([seed, epoch, idx, 1])."""
    return np.random.default_rng([seed, epoch, idx, AUG_SEED_TAG])


def peak_guard(x: np.ndarray) -> np.ndarray:
    """Nếu vượt [-1, 1] thì thu nhỏ cả tín hiệu (không cắt đỉnh)."""
    m = float(np.max(np.abs(x))) if x.size else 0.0
    return x / m if m > 1.0 else x


# ============================================================================ RawBoost 3
# Port từ https://github.com/TakHemlata/SSL_Anti-spoofing/blob/main/RawBoost.py (commit 4acaa61,
# MIT, Copyright (c) 2022 Hemlata). Tak et al., "RawBoost", ICASSP 2022.
# Khác bản gốc: (1) dùng `rng` truyền vào thay cho np.random toàn cục; (2) randRange trả số vô hướng y[0]
# thay cho mảng 1 phần tử — bản gốc gọi int()/float() trên mảng đó, numpy >= 2 báo lỗi
# "only 0-dimensional arrays can be converted". Cùng giá trị, cùng thứ tự rút số ngẫu nhiên, nên với
# rng = np.random.RandomState(s) kết quả GIỐNG HỆT bản gốc sau np.random.seed(s)
# (kiểm bằng tests/test_augment.py::test_rawboost_matches_original).

def _rand_range(rng, x1, x2, integer):
    y = rng.uniform(low=x1, high=x2, size=(1,))[0]
    if integer:
        y = int(y)
    return y


def _norm_wav(x, always):
    if always:
        x = x / np.amax(abs(x))
    elif np.amax(abs(x)) > 1:
        x = x / np.amax(abs(x))
    return x


def _gen_notch_coeffs(rng, nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs):
    b = 1
    for _ in range(0, nBands):
        fc = _rand_range(rng, minF, maxF, 0)
        bw = _rand_range(rng, minBW, maxBW, 0)
        c = _rand_range(rng, minCoeff, maxCoeff, 1)
        if c / 2 == int(c / 2):
            c = c + 1
        f1 = fc - bw / 2
        f2 = fc + bw / 2
        if f1 <= 0:
            f1 = 1 / 1000
        if f2 >= fs / 2:
            f2 = fs / 2 - 1 / 1000
        b = np.convolve(signal.firwin(c, [float(f1), float(f2)], window="hamming", fs=fs), b)
    G = _rand_range(rng, minG, maxG, 0)
    _, h = signal.freqz(b, 1, fs=fs)
    b = pow(10, G / 20) * b / np.amax(abs(h))
    return b


def _filter_fir(x, b):
    N = b.shape[0] + 1
    xpad = np.pad(x, (0, N), "constant")
    y = signal.lfilter(b, 1, xpad)
    y = y[int(N / 2):int(y.shape[0] - N / 2)]
    return y


def rawboost_ssi(x: np.ndarray, rng, SNRmin, SNRmax, nBands, minF, maxF, minBW, maxBW,
                 minCoeff, maxCoeff, minG, maxG, fs=SAMPLE_RATE, **_) -> np.ndarray:
    """RawBoost cấu hình 3: nhiễu cộng tĩnh, không phụ thuộc tín hiệu (SSI_additive_noise). Trả float64."""
    noise = rng.normal(0, 1, x.shape[0])
    b = _gen_notch_coeffs(rng, nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs)
    noise = _filter_fir(noise, b)
    noise = _norm_wav(noise, 1)
    SNR = _rand_range(rng, SNRmin, SNRmax, 0)
    noise = noise / np.linalg.norm(noise, 2) * np.linalg.norm(x, 2) / 10.0 ** (0.05 * SNR)
    return x + noise


# ============================================================================ MUSAN
def musan_files(musan_dir: str, split: str) -> tuple[str, str]:
    """(file .npy int16 nối liền, file index .csv) do tools/prepare_musan.py tạo."""
    return (os.path.join(musan_dir, f"musan_{split}.npy"),
            os.path.join(musan_dir, f"musan_{split}_index.csv"))


class MusanPool:
    """Kho nhiễu MUSAN: một mảng int16 nối liền (mở bằng memmap, các worker dùng chung page cache)
    + index (rel_path, category, offset, length). Mở memmap lười trong từng worker, không pickle dữ liệu."""

    def __init__(self, musan_dir: str, split: str = "train", categories=("noise", "music")):
        self.musan_dir, self.split = musan_dir, split
        self.npy_path, self.index_path = musan_files(musan_dir, split)
        for f in (self.npy_path, self.index_path):
            if not os.path.exists(f):
                raise FileNotFoundError(f"thiếu {f} — tạo bằng python -m tools.prepare_musan (xem kaggle/README.md)")
        idx = pd.read_csv(self.index_path, keep_default_na=False)
        bad = sorted(set(idx["category"]) - set(categories))
        if bad:
            raise ValueError(f"{self.index_path}: có nhóm {bad} ngoài {list(categories)} (speech bị loại khỏi train)")
        idx = idx[idx["category"].isin(categories) & (idx["length"] > 0)]
        if idx.empty:
            raise ValueError(f"{self.index_path}: không có file nào thuộc {list(categories)}")
        self.offsets = idx["offset"].to_numpy(np.int64)
        self.lengths = idx["length"].to_numpy(np.int64)
        self.rel_paths = idx["rel_path"].tolist()
        self._data = None

    def __len__(self) -> int:
        return len(self.offsets)

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_data"] = None  # không pickle memmap sang worker
        return st

    @property
    def data(self) -> np.ndarray:
        if self._data is None:
            self._data = np.load(self.npy_path, mmap_mode="r")
            end = int((self.offsets + self.lengths).max())
            if self._data.dtype != np.int16 or self._data.ndim != 1 or self._data.shape[0] < end:
                raise ValueError(f"{self.npy_path}: cần int16 1-D dài >= {end}, có {self._data.dtype} {self._data.shape}")
        return self._data

    def sample(self, rng: np.random.Generator, n: int, max_tries: int = 5) -> np.ndarray | None:
        """Chọn đều một file, cắt ngẫu nhiên n mẫu (ngắn thì lặp). Trả float32, hoặc None nếu toàn im lặng."""
        for _ in range(max_tries):
            k = int(rng.integers(len(self.offsets)))
            o, L = int(self.offsets[k]), int(self.lengths[k])
            seg = pad_random(np.asarray(self.data[o:o + L]), n, rng).astype(np.float32) / 32768.0
            if np.sqrt(np.mean(np.square(seg, dtype=np.float64))) > SILENCE_RMS:
                return seg
        return None


def mix_snr(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """x + a*noise sao cho 10*log10(P_x / P_{a*noise}) = snr_db (công suất trung bình trên đoạn)."""
    px = float(np.mean(np.square(x, dtype=np.float64)))
    pn = float(np.mean(np.square(noise, dtype=np.float64)))
    a = np.sqrt(px / (pn * 10.0 ** (snr_db / 10.0)))
    return x + a * noise


# ============================================================================ Opus
def opus_level(kbps: float) -> float:
    """kbps -> compression_level của libsndfile.

    libsndfile (src/ogg_opus.c, 1.1+) đặt bitrate = 256 kbps - level * 250 kbps (level 0 -> 256, 1 -> 6),
    với một kênh. Đo thật trên 40 file dev 2019 LA (libsndfile 1.2.2, gồm cả vỏ OGG):
    8 -> 9,9; 16 -> 17,5; 24 -> 24,3; 32 -> 31,7 kbps. Đo lại bằng tools/aug_speed.py.
    """
    return float(np.clip((256.0 - kbps) / 250.0, 0.0, 1.0))


def opus_codec(x: np.ndarray, kbps: float, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Nén Opus rồi giải nén trong bộ nhớ. Trả (x' float32 cùng độ dài, số byte OGG)."""
    buf = io.BytesIO()
    sf.write(buf, np.asarray(x, dtype=np.float32), sr, format="OGG", subtype="OPUS",
             compression_level=opus_level(kbps))
    nbytes = buf.tell()
    buf.seek(0)
    y, sr2 = sf.read(buf, dtype="float32")
    if sr2 != sr:
        raise RuntimeError(f"Opus trả sample rate {sr2} != {sr}")
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = x.shape[0]
    if y.shape[0] != n:  # libsndfile 1.2.2 giữ nguyên độ dài; phòng bản khác
        y = np.pad(y, (0, n - y.shape[0])) if y.shape[0] < n else y[:n]
    return y, nbytes


def opus_available() -> bool:
    try:
        return "OPUS" in sf.available_subtypes("OGG")
    except Exception:
        return False


# ============================================================================ chuỗi A1
class Augment:
    """augment(x, rng) -> x' (float32, cùng độ dài, trong [-1, 1]). Gọi bởi AntiSpoofDataset (chỉ mode="train").

    `last` ghi lại bước nào đã áp và tham số rút được (cho test và tools/aug_speed.py).
    """

    def __init__(self, name: str, musan_dir: str | None = None):
        if name not in AUG_CONFIGS or AUG_CONFIGS[name] is None:
            raise ValueError(f"augment {name!r} không hợp lệ; có {[k for k, v in AUG_CONFIGS.items() if v]}")
        self.name = name
        self.cfg = copy.deepcopy(AUG_CONFIGS[name])
        unknown = [s for s in self.cfg["order"] if s not in ("rawboost", "musan", "opus")]
        if unknown:
            raise ValueError(f"bước augment không hỗ trợ: {unknown}")
        self.musan = None
        if "musan" in self.cfg["order"]:
            if not musan_dir:
                raise ValueError(f"{name} cần --musan_dir (thư mục có musan_train.npy + musan_train_index.csv)")
            m = self.cfg["musan"]
            self.musan = MusanPool(musan_dir, m["split"], m["categories"])
        if "opus" in self.cfg["order"] and not opus_available():
            raise RuntimeError(f"libsndfile {sf.__libsndfile_version__} không có OGG/OPUS; cần soundfile >= 0.13")
        self.last: dict = {}

    def describe(self) -> dict:
        """Ghi vào config_used.yaml / env.json: cấu hình + md5 kho MUSAN đã dùng."""
        d = {"name": self.name, **copy.deepcopy(self.cfg)}
        if self.musan is not None:
            from common.data import md5sum
            d["musan_index"] = self.musan.index_path
            d["musan_index_md5"] = md5sum(self.musan.index_path)
            d["musan_n_files"] = len(self.musan)
        d["libsndfile"] = sf.__libsndfile_version__
        return d

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        cfg = self.cfg
        n = x.shape[0]
        y = np.asarray(x, dtype=np.float64)
        u = rng.random(len(cfg["order"]))  # rút cờ áp trước, cố định số lần rút
        last = {}
        for step, ui in zip(cfg["order"], u):
            if ui >= cfg["p"][step]:
                continue
            if step == "rawboost":
                y = rawboost_ssi(y, rng, **cfg["rawboost"])
                last["rawboost"] = True
            elif step == "musan":
                noise = self.musan.sample(rng, n)
                lo, hi = cfg["musan"]["snr_db"]
                snr = float(rng.uniform(lo, hi))
                if noise is None or np.sqrt(np.mean(np.square(y))) <= SILENCE_RMS:
                    last["musan"] = None  # im lặng -> bỏ qua bước này
                    continue
                y = mix_snr(y, noise, snr)
                last["musan"] = snr
            elif step == "opus":
                lo, hi = cfg["opus"]["kbps"]
                kbps = float(rng.uniform(lo, hi))
                y, _ = opus_codec(peak_guard(y), kbps)
                y = np.asarray(y, dtype=np.float64)
                last["opus"] = kbps
            y = peak_guard(y)
        self.last = last
        out = np.ascontiguousarray(y, dtype=np.float32)
        if out.shape[0] != n or not np.all(np.isfinite(out)):
            raise RuntimeError(f"augment {self.name} hỏng mẫu: độ dài {out.shape[0]} != {n} hoặc có NaN/Inf")
        return out


def build_augment(name: str | None, musan_dir: str | None = None) -> Augment | None:
    """"A0"/None -> None (không augment); "A1" -> Augment."""
    if name is None or name == "A0":
        return None
    if name not in AUG_NAMES:
        raise ValueError(f"aug phải thuộc {AUG_NAMES}, nhận {name!r}")
    return Augment(name, musan_dir)
