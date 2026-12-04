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

A1b = A1 nhưng nhánh có Opus lấy từ KHO làm sẵn (A và B chốt 04/12/2026), vì nén Opus trên CPU Kaggle
~170 ms/mẫu làm GPU chờ dữ liệu. Giữ đúng thứ tự nhiễu -> Opus và mọi tham số của A1. A1 giữ nguyên để so sánh.
- Kho (tools/build_opus_bank.py, chỉ từ tập TRAIN, chạy CPU offline): mỗi file train có K biến thể; biến thể k
  = chuỗi A1 áp trên CẢ FILE với cờ RawBoost/MUSAN rút p = 0,5 rồi LUÔN nén Opus (bitrate đều 8–32 kbps),
  lưu dạng OGG. rng biến thể = default_rng([2, k, md5(file_id)]) -> không phụ thuộc seed train, máy, shard.
- Khi train, rng augment aug_rng(seed, epoch, idx) rút cờ [rawboost, musan, opus] như A1:
  * cờ Opus bật  -> chọn đều 1 trong K biến thể, giải nén (~3 ms), rồi cắt bằng rng cắt của A0 (Opus giữ
    nguyên độ dài, không trễ mẫu -> cùng vị trí cắt như A0);
  * cờ Opus tắt  -> cắt như A0, rồi RawBoost/MUSAN trực tiếp theo cờ, giống A1.
- Khác A1 (ghi trong CONVENTIONS.md): (a) nửa có Opus: cờ RawBoost/MUSAN và mọi tham số do kho quyết định,
  không rút lại mỗi epoch; (b) chỉ K biến thể Opus mỗi file; (c) ở nửa có Opus, SNR RawBoost/MUSAN và peak_guard
  tính trên cả file trước khi cắt (A1 cắt trước rồi mới augment); (d) 3 seed dùng chung một kho.
- K đặt trong AUG_CONFIGS["A1b"]["bank"]["K"]. Kho có cột variant_id và mỗi biến thể là thư mục riêng ->
  thêm biến thể K..K'-1 sau (kể cả ở dataset Kaggle khác) mà không làm lại các biến thể cũ.
"""
from __future__ import annotations

import copy
import glob
import hashlib
import io
import json
import os
import warnings

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

from common.audio import SAMPLE_RATE, pad_random

AUG_NAMES = ("A0", "A1", "A1b")

_A1 = {
    "order": ["rawboost", "musan", "opus"],
    "p": {"rawboost": 0.5, "musan": 0.5, "opus": 0.5},
    # Mặc định main_SSL_LA.py (SSL_Anti-spoofing, commit 4acaa61), --algo 3
    "rawboost": {"algo": 3, "SNRmin": 10, "SNRmax": 40, "nBands": 5, "minF": 20, "maxF": 8000,
                 "minBW": 100, "maxBW": 1000, "minCoeff": 10, "maxCoeff": 100, "minG": 0, "maxG": 0},
    "musan": {"snr_db": [5.0, 20.0], "categories": ["noise", "music"], "split": "train"},
    # Bitrate danh định, đều trong khoảng; libsndfile chỉ nhận compression_level -> xem opus_level()
    "opus": {"kbps": [8.0, 32.0]},
}

AUG_CONFIGS: dict[str, dict | None] = {
    "A0": None,
    "A1": _A1,
    # A1b: đúng tham số A1; nhánh Opus lấy từ kho K biến thể làm sẵn (xem docstring đầu file)
    "A1b": {**copy.deepcopy(_A1), "bank": {"K": 8, "seed_tag": 2}},
}

CHAIN_KEYS = ("order", "p", "rawboost", "musan", "opus")  # phần cấu hình quyết định âm thanh của chuỗi
AUG_SEED_TAG = 1  # phần tử thứ 4 của seed rng augment, để tách khỏi rng cắt đoạn [seed, epoch, idx]
SILENCE_RMS = 1e-5  # dưới mức này coi là im lặng (không tính được SNR)


def aug_rng(seed: int, epoch: int, idx: int) -> np.random.Generator:
    """rng augment của một mẫu train: default_rng([seed, epoch, idx, 1])."""
    return np.random.default_rng([seed, epoch, idx, AUG_SEED_TAG])


def file_hash(file_id: str) -> int:
    """32 bit đầu của md5(file_id): số nguyên ổn định, không phụ thuộc thứ tự dòng protocol."""
    return int(hashlib.md5(file_id.encode("utf-8")).hexdigest()[:8], 16)


def bank_rng(seed_tag: int, variant_id: int, file_id: str) -> np.random.Generator:
    """rng của biến thể `variant_id` của file `file_id` trong kho A1b: default_rng([2, k, md5(file_id)])."""
    return np.random.default_rng([seed_tag, variant_id, file_hash(file_id)])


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


def opus_encode(x: np.ndarray, kbps: float, sr: int = SAMPLE_RATE) -> bytes:
    """Nén Opus (OGG) trong bộ nhớ, trả các byte của file OGG."""
    buf = io.BytesIO()
    sf.write(buf, np.asarray(x, dtype=np.float32), sr, format="OGG", subtype="OPUS",
             compression_level=opus_level(kbps))
    return buf.getvalue()


def opus_decode(data: bytes, n: int, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Giải nén OGG/Opus -> float32 đúng n mẫu."""
    y, sr2 = sf.read(io.BytesIO(data), dtype="float32")
    if sr2 != sr:
        raise RuntimeError(f"Opus trả sample rate {sr2} != {sr}")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if y.shape[0] != n:  # libsndfile 1.2.2 giữ nguyên độ dài; phòng bản khác
        y = np.pad(y, (0, n - y.shape[0])) if y.shape[0] < n else y[:n]
    return y


def opus_codec(x: np.ndarray, kbps: float, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Nén Opus rồi giải nén trong bộ nhớ. Trả (x' float32 cùng độ dài, số byte OGG)."""
    data = opus_encode(x, kbps, sr)
    return opus_decode(data, x.shape[0], sr), len(data)


def opus_available() -> bool:
    try:
        return "OPUS" in sf.available_subtypes("OGG")
    except Exception:
        return False


# ============================================================================ kho Opus (A1b)
# Định dạng kho (một thư mục; nhiều thư mục ghép được, vd biến thể 0–7 và 8–15 ở hai dataset Kaggle):
#   bank_config.json              cấu hình chuỗi + md5 protocol train + md5 index MUSAN đã dùng để tạo kho
#   v000/part0000.bin             các file OGG/Opus nối liền (biến thể 0, file 0..chunk-1 của protocol)
#   v000/part0000.csv             BANK_COLUMNS: vị trí từng file trong .bin + tham số đã rút
#   v001/...                      biến thể 1, ...
# .csv được ghi SAU .bin (đổi tên nguyên tử) -> có .csv nghĩa là phần đó đã xong (chạy tiếp được nếu bị ngắt).
BANK_CONFIG = "bank_config.json"
BANK_FORMAT = 1
BANK_COLUMNS = ["file_id", "variant_id", "offset", "nbytes", "n_samples", "rawboost", "musan_snr", "kbps"]


def bank_part_paths(bank_dir: str, variant_id: int, part: int) -> tuple[str, str]:
    """(.bin, .csv) của phần `part` thuộc biến thể `variant_id`."""
    stem = os.path.join(bank_dir, f"v{variant_id:03d}", f"part{part:04d}")
    return stem + ".bin", stem + ".csv"


def bank_chain_config(name: str = "A1b") -> dict:
    """Phần cấu hình quyết định âm thanh của kho: chuỗi + seed_tag. Kho và lúc train phải trùng khớp."""
    cfg = AUG_CONFIGS[name]
    return {"aug": name, "chain": {k: copy.deepcopy(cfg[k]) for k in CHAIN_KEYS},
            "seed_tag": int(cfg["bank"]["seed_tag"])}


class OpusBank:
    """Đọc kho A1b: get(file_id, k) -> float32 cả file (đã giải nén + peak_guard).

    Chỉ dùng biến thể 0..K-1 (biến thể >= K có trong kho thì bỏ qua). Mở file .bin lười trong từng worker,
    không pickle file handle.
    """

    def __init__(self, bank_dirs, K: int, name: str = "A1b", musan_index_md5: str | None = None):
        dirs = [bank_dirs] if isinstance(bank_dirs, str) else list(bank_dirs)
        dirs = [d for part in dirs for d in str(part).split(",") if d]
        if not dirs:
            raise ValueError(f"{name} cần --opus_bank_dir (thư mục kho do tools/build_opus_bank.py tạo)")
        want = bank_chain_config(name)
        self.dirs, self.K, self.configs = dirs, int(K), []
        frames, bins = [], []
        for d in dirs:
            cpath = os.path.join(d, BANK_CONFIG)
            if not os.path.exists(cpath):
                raise FileNotFoundError(f"thiếu {cpath} — tạo kho bằng python -m tools.build_opus_bank")
            with open(cpath, encoding="utf-8") as f:
                c = json.load(f)
            if c.get("format") != BANK_FORMAT:
                raise ValueError(f"{cpath}: format {c.get('format')} != {BANK_FORMAT}")
            for k in ("chain", "seed_tag"):
                if c.get(k) != want[k]:
                    raise ValueError(f"{cpath}: {k} của kho khác {name} hiện tại: {c.get(k)} != {want[k]}")
            if musan_index_md5 is not None and c.get("musan_index_md5") != musan_index_md5:
                raise ValueError(f"{cpath}: kho tạo với MUSAN index md5 {c.get('musan_index_md5')} != "
                                 f"{musan_index_md5} đang dùng (phải cùng protocols/musan_split.csv)")
            if c.get("libsndfile") != sf.__libsndfile_version__:
                warnings.warn(f"{cpath}: kho tạo bằng libsndfile {c.get('libsndfile')}, "
                              f"đang dùng {sf.__libsndfile_version__} (chỉ ảnh hưởng giải mã, rất nhỏ)")
            self.configs.append(c)
            for csv in sorted(glob.glob(os.path.join(d, "v[0-9][0-9][0-9]", "part[0-9][0-9][0-9][0-9].csv"))):
                df = pd.read_csv(csv, dtype={"file_id": str}, keep_default_na=True)
                if list(df.columns) != BANK_COLUMNS:
                    raise ValueError(f"{csv}: cột {list(df.columns)} != {BANK_COLUMNS}")
                df["bin_id"] = len(bins)
                bins.append(csv[:-4] + ".bin")
                frames.append(df)
        prot = {c.get("train_protocol_md5") for c in self.configs}
        if len(prot) > 1:
            raise ValueError(f"các thư mục kho tạo từ protocol train khác nhau: {sorted(prot)}")
        if not frames:
            raise ValueError(f"kho {dirs} trống (không có v***/part****.csv)")
        df = pd.concat(frames, ignore_index=True)
        df = df[df["variant_id"] < self.K]
        dup = df.duplicated(["file_id", "variant_id"])
        if dup.any():
            r = df[dup].iloc[0]
            raise ValueError(f"kho có biến thể trùng: {r['file_id']} biến thể {r['variant_id']} (ghép nhầm thư mục?)")
        df = df.sort_values(["file_id", "variant_id"], ignore_index=True)
        cnt = df.groupby("file_id", sort=False).size()
        start = df.drop_duplicates("file_id")
        complete = set(cnt.index[cnt == self.K])
        self._start = {f: int(i) for f, i in zip(start["file_id"], start.index) if f in complete}
        self.n_incomplete = len(cnt) - len(complete)
        self.bin_paths = bins
        self.bin_id = df["bin_id"].to_numpy(np.int32)
        self.offset = df["offset"].to_numpy(np.int64)
        self.nbytes = df["nbytes"].to_numpy(np.int64)
        self.n_samples = df["n_samples"].to_numpy(np.int64)
        self.rawboost = df["rawboost"].to_numpy(np.int8)
        self.musan_snr = df["musan_snr"].to_numpy(np.float64)
        self.kbps = df["kbps"].to_numpy(np.float64)
        canon = df[BANK_COLUMNS[:2] + BANK_COLUMNS[3:]].to_csv(index=False, float_format="%.6f",
                                                               lineterminator="\n")
        self.index_md5 = hashlib.md5(canon.encode("utf-8")).hexdigest()
        self._fh: dict[int, object] = {}

    def __len__(self) -> int:
        return len(self._start)

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_fh"] = {}  # không pickle file handle sang worker
        return st

    def close(self) -> None:
        for fh in self._fh.values():
            fh.close()
        self._fh = {}

    def check_files(self, file_ids) -> None:
        """Mọi file train phải có đủ K biến thể; thiếu thì báo lỗi ngay, không đợi giữa epoch."""
        miss = [f for f in file_ids if f not in self._start]
        if miss:
            raise ValueError(f"kho {self.dirs} thiếu biến thể 0..{self.K - 1} cho {len(miss)}/{len(file_ids)} "
                             f"file train, vd {miss[:3]} (kho chưa làm xong, hoặc K lớn hơn số biến thể đã làm)")

    def row(self, file_id: str, k: int) -> int:
        if not 0 <= k < self.K:
            raise IndexError(f"biến thể {k} ngoài 0..{self.K - 1}")
        return self._start[file_id] + k

    def read_bytes(self, r: int) -> bytes:
        b = int(self.bin_id[r])
        fh = self._fh.get(b)
        if fh is None:
            fh = self._fh[b] = open(self.bin_paths[b], "rb")
        fh.seek(int(self.offset[r]))
        data = fh.read(int(self.nbytes[r]))
        if len(data) != int(self.nbytes[r]):
            raise IOError(f"{self.bin_paths[b]}: đọc thiếu byte ở offset {self.offset[r]}")
        return data

    def get(self, file_id: str, k: int) -> np.ndarray:
        r = self.row(file_id, k)
        return peak_guard(opus_decode(self.read_bytes(r), int(self.n_samples[r])))

    def meta(self, file_id: str, k: int) -> dict:
        r = self.row(file_id, k)
        snr = float(self.musan_snr[r])
        return {"rawboost": bool(self.rawboost[r]), "musan": None if np.isnan(snr) else snr,
                "opus": float(self.kbps[r])}

    def describe(self) -> dict:
        return {"dirs": self.dirs, "K": self.K, "index_md5": self.index_md5, "n_files": len(self),
                "train_protocol_md5": self.configs[0].get("train_protocol_md5"),
                "libsndfile_bank": sorted({str(c.get("libsndfile")) for c in self.configs})}


# ============================================================================ chuỗi A1 / A1b
class Augment:
    """augment(x, rng) -> x' (float32, cùng độ dài, trong [-1, 1]). Gọi bởi AntiSpoofDataset (chỉ mode="train").

    Dataset gọi apply(x_full, file_id, crop, rng): A1 = cắt rồi augment; A1b cần cả file + file_id để lấy biến
    thể trong kho. `last` ghi lại bước nào đã áp và tham số rút được (cho test và tools/aug_speed.py).
    opus_bank_dir=None với A1b: chỉ dùng để TẠO kho (bank_entry), không train được.
    """

    def __init__(self, name: str, musan_dir: str | None = None, opus_bank_dir=None):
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
        self.bank = None
        if "bank" in self.cfg:
            if self.cfg["order"][-1] != "opus":
                raise ValueError(f"{name}: kho Opus cần Opus là bước cuối, order = {self.cfg['order']}")
            if opus_bank_dir:
                self.bank = OpusBank(opus_bank_dir, self.cfg["bank"]["K"], name, self.musan_index_md5())
        self.last: dict = {}

    def musan_index_md5(self) -> str | None:
        if self.musan is None:
            return None
        from common.data import md5sum
        return md5sum(self.musan.index_path)

    def describe(self) -> dict:
        """Ghi vào config_used.yaml / env.json: cấu hình + md5 kho MUSAN (và kho Opus) đã dùng."""
        d = {"name": self.name, **copy.deepcopy(self.cfg)}
        if self.musan is not None:
            d["musan_index"] = self.musan.index_path
            d["musan_index_md5"] = self.musan_index_md5()
            d["musan_n_files"] = len(self.musan)
        if self.bank is not None:
            d["bank"] = {**d["bank"], **self.bank.describe()}
        d["libsndfile"] = sf.__libsndfile_version__
        return d

    def check_files(self, file_ids) -> None:
        """Dataset gọi khi khởi tạo: A1b kiểm kho có đủ K biến thể cho mọi file train."""
        if self.bank is not None:
            self.bank.check_files(file_ids)

    def _steps(self, y: np.ndarray, rng: np.random.Generator, u: np.ndarray, skip=()) -> tuple[np.ndarray, dict]:
        """Áp các bước theo `order` với cờ u (đã rút sẵn); bước trong `skip` bỏ qua, KHÔNG rút thêm số."""
        cfg = self.cfg
        n = y.shape[0]
        last = {}
        for step, ui in zip(cfg["order"], u):
            if step in skip or ui >= cfg["p"][step]:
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
        return y, last

    def _finish(self, y: np.ndarray, n: int) -> np.ndarray:
        out = np.ascontiguousarray(y, dtype=np.float32)
        if out.shape[0] != n or not np.all(np.isfinite(out)):
            raise RuntimeError(f"augment {self.name} hỏng mẫu: độ dài {out.shape[0]} != {n} hoặc có NaN/Inf")
        return out

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """A1 trên đoạn đã cắt."""
        if "bank" in self.cfg:
            raise TypeError(f"{self.name} cần cả file + file_id: dùng apply(x_full, file_id, crop, rng)")
        n = x.shape[0]
        u = rng.random(len(self.cfg["order"]))  # rút cờ áp trước, cố định số lần rút
        y, self.last = self._steps(np.asarray(x, dtype=np.float64), rng, u)
        return self._finish(y, n)

    def apply(self, x_full: np.ndarray, file_id: str, crop, rng: np.random.Generator) -> np.ndarray:
        """x_full = cả file; crop(z) = cắt đoạn train bằng rng cắt của A0 (gọi đúng MỘT lần)."""
        if "bank" not in self.cfg:
            return self(crop(x_full), rng)
        if self.bank is None:
            raise RuntimeError(f"{self.name}: chưa có kho Opus (--opus_bank_dir)")
        order = self.cfg["order"]
        u = rng.random(len(order))  # cờ [rawboost, musan, opus], rút như A1
        if u[order.index("opus")] < self.cfg["p"]["opus"]:
            k = int(rng.integers(self.bank.K))
            y_full = self.bank.get(file_id, k)
            if y_full.shape[0] != x_full.shape[0]:
                raise RuntimeError(f"{file_id}: kho có {y_full.shape[0]} mẫu, file gốc {x_full.shape[0]} "
                                   "(kho tạo từ dữ liệu khác?)")
            y = crop(y_full)
            self.last = {"bank_variant": k, **self.bank.meta(file_id, k)}
        else:
            y, self.last = self._steps(np.asarray(crop(x_full), dtype=np.float64), rng, u, skip=("opus",))
        return self._finish(y, y.shape[0])

    def bank_entry(self, x_full: np.ndarray, rng: np.random.Generator) -> tuple[bytes, dict]:
        """Một biến thể của kho: chuỗi trên CẢ FILE, cờ RawBoost/MUSAN rút với p, Opus LUÔN áp.
        Trả (byte OGG, tham số đã rút). rng = bank_rng(seed_tag, k, file_id)."""
        if "bank" not in self.cfg:
            raise TypeError(f"{self.name} không dùng kho Opus")
        order = self.cfg["order"]
        u = rng.random(len(order))
        y, last = self._steps(np.asarray(x_full, dtype=np.float64), rng, u, skip=("opus",))
        lo, hi = self.cfg["opus"]["kbps"]
        kbps = float(rng.uniform(lo, hi))
        data = opus_encode(peak_guard(y), kbps)
        return data, {"rawboost": int(bool(last.get("rawboost"))), "musan_snr": last.get("musan"), "kbps": kbps}


def build_augment(name: str | None, musan_dir: str | None = None, opus_bank_dir=None) -> Augment | None:
    """"A0"/None -> None (không augment); "A1" / "A1b" -> Augment."""
    if name is None or name == "A0":
        return None
    if name not in AUG_NAMES:
        raise ValueError(f"aug phải thuộc {AUG_NAMES}, nhận {name!r}")
    if "bank" in (AUG_CONFIGS[name] or {}) and not opus_bank_dir:
        raise ValueError(f"{name} cần --opus_bank_dir (kho Opus làm sẵn, tools/build_opus_bank.py)")
    return Augment(name, musan_dir, opus_bank_dir)
