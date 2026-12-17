"""Đọc protocol chung và Dataset train/dev/eval — DÙNG CHUNG (A và B).

Định dạng protocol (CSV, có header):
    file_id,speaker_id,label,attack_id,subset
- label: 1 = thật (bona fide), 0 = giả (spoof) — chốt 26/11/2026, giống clovaai/ASVspoof.
- attack_id: A01..A19 (hoặc mã tấn công của bộ khác); file thật ghi "-".
- subset: train | dev | eval.

Tính ngẫu nhiên của cắt train (pad_random): mỗi MẪU dùng default_rng([seed, epoch, idx])
(quy ước) -> đoạn cắt không phụ thuộc num_workers, máy chạy hay resume.
Gọi dataset.set_epoch(epoch) TRƯỚC khi tạo iterator mỗi epoch (không dùng persistent_workers,
để worker được tạo lại và nhận epoch mới).

Augment (common/augment.py, A1/A1b): chỉ cho mode="train", dùng rng riêng default_rng([seed, epoch, idx, 1]).
A1 áp SAU khi cắt; A1b nhánh Opus lấy biến thể cả file từ kho rồi mới cắt. Cả hai cắt bằng đúng rng cắt của A0
(cùng độ dài file -> cùng vị trí cắt). Dev/eval truyền augment là lỗi.
"""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from common.audio import load_audio, prepare
from common.augment import aug_rng

COLUMNS = ["file_id", "speaker_id", "label", "attack_id", "subset"]
BONAFIDE, SPOOF = 1, 0


def md5sum(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_protocol(path: str) -> pd.DataFrame:
    """Đọc + kiểm tra protocol: đúng cột, nhãn ∈ {0,1}, file_id không trùng."""
    df = pd.read_csv(path, dtype={"file_id": str, "speaker_id": str,
                                  "attack_id": str, "subset": str},
                     keep_default_na=False)
    if list(df.columns) != COLUMNS:
        raise ValueError(f"{path}: cột {list(df.columns)} != {COLUMNS}")
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError(f"{path}: nhãn phải là 0/1, có {sorted(df['label'].unique())}")
    dup = df["file_id"].duplicated()
    if dup.any():
        raise ValueError(f"{path}: file_id trùng, ví dụ {df.loc[dup, 'file_id'].iloc[0]}")
    return df


def sample_rng(seed: int, epoch: int, idx: int) -> np.random.Generator:
    """rng của một mẫu train theo quy ước: default_rng([seed, epoch, idx])."""
    return np.random.default_rng([seed, epoch, idx])


class AntiSpoofDataset(Dataset):
    """Trả (wave: FloatTensor[T], label: int, file_id: str).

    mode="train": cắt ngẫu nhiên; "window": đoạn đầu; "full": cả file (dùng batch_size=1).
    ext: ".flac" (đọc FLAC) hoặc ".npy" (int16 đã giải mã sẵn).
    augment: None (A0), hoặc common.augment.Augment (có apply(x_full, file_id, crop, rng)),
        hoặc callable augment(x, rng) -> x áp sau khi cắt; chỉ mode="train".
    """

    def __init__(self, protocol: str | pd.DataFrame, audio_dir: str, ext: str = ".flac",
                 mode: str = "window", seed: int = 0, augment=None):
        if augment is not None and mode != "train":
            raise ValueError(f"augment chỉ dùng cho mode='train', nhận mode={mode!r} (dev/eval không augment)")
        self.df = read_protocol(protocol) if isinstance(protocol, str) else protocol
        self.audio_dir = audio_dir
        self.ext = ext
        self.mode = mode
        self.seed = seed
        self.augment = augment
        self.epoch = 0
        self.file_ids = self.df["file_id"].tolist()
        self.labels = self.df["label"].astype(int).tolist()
        check = getattr(augment, "check_files", None)
        if check is not None:
            check(self.file_ids)  # A1b: kho Opus phải đủ biến thể cho mọi file train

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.file_ids)

    def __getitem__(self, i: int):
        fid = self.file_ids[i]
        x = load_audio(os.path.join(self.audio_dir, fid + self.ext))
        rng = sample_rng(self.seed, self.epoch, i) if self.mode == "train" else None
        if self.augment is None:
            x = prepare(x, self.mode, rng)
        elif hasattr(self.augment, "apply"):
            x = self.augment.apply(x, fid, lambda z: prepare(z, self.mode, rng), aug_rng(self.seed, self.epoch, i))
        else:
            x = self.augment(prepare(x, self.mode, rng), aug_rng(self.seed, self.epoch, i))
        return torch.from_numpy(np.ascontiguousarray(x)), self.labels[i], fid


class EpochSubsetSampler(torch.utils.data.Sampler):
    """Mỗi epoch rút `n` mẫu từ pool train, giữ tỉ lệ thật : giả của pool, không lặp trong một epoch.

    Quy ước VSASV (tài liệu, B duyệt 09/12/2026): epoch = 25.380 câu rút từ pool bằng default_rng([seed, epoch]).
    - Số mẫu mỗi lớp: thật = floor(n * n_thật / N), giả = phần còn lại (tất định).
    - Chọn không lặp trong từng lớp rồi xáo chung, cùng rng -> chỉ phụ thuộc (seed, epoch): resume, num_workers,
      máy chạy không đổi kết quả. Chỉ số trả ra là chỉ số của Dataset -> cắt / augment vẫn dùng
      default_rng([seed, epoch, idx]) như cũ.
    Gọi set_epoch(epoch) trước mỗi epoch (common/train.py làm việc này).
    """

    def __init__(self, labels, n: int, seed: int):
        labels = np.asarray(labels, dtype=int)
        if not 0 < n <= len(labels):
            raise ValueError(f"epoch_size {n} phải trong (0, {len(labels)}] (số mẫu pool)")
        self.idx = {c: np.flatnonzero(labels == c) for c in (BONAFIDE, SPOOF)}
        n_bona = int(n * len(self.idx[BONAFIDE]) // len(labels))
        self.take = {BONAFIDE: n_bona, SPOOF: n - n_bona}
        if self.take[SPOOF] > len(self.idx[SPOOF]):
            raise ValueError("không đủ mẫu giả cho epoch_size")
        self.n, self.seed, self.epoch = n, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def indices(self) -> np.ndarray:
        rng = np.random.default_rng([self.seed, self.epoch])
        pick = [rng.choice(self.idx[c], size=self.take[c], replace=False) for c in (BONAFIDE, SPOOF)]
        return rng.permutation(np.concatenate(pick))

    def __iter__(self):
        return iter(self.indices().tolist())

    def __len__(self) -> int:
        return self.n


def class_ratio_weights(labels) -> list[float]:
    """Trọng số CE theo tỉ lệ lớp: [giả, thật] = [n_thật / N, n_giả / N] (lớp ít -> nặng hơn).
    2019 LA train cho [0.1017, 0.8983] ≈ [0.1, 0.9] cố định; VSASV pool cho ≈ [0.5, 0.5]."""
    labels = np.asarray(labels, dtype=int)
    n, n_bona = len(labels), int((labels == BONAFIDE).sum())
    if n_bona == 0 or n_bona == n:
        raise ValueError("tập train chỉ có một lớp")
    return [n_bona / n, (n - n_bona) / n]


def worker_init_fn(worker_id: int) -> None:
    """Seed numpy/random toàn cục trong worker (phòng khi augment sau này dùng).
    Cắt train KHÔNG dùng rng toàn cục mà dùng sample_rng([seed, epoch, idx])."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)
