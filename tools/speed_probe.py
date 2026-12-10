"""Đo tốc độ thuần GPU của một model (không đọc dữ liệu): train step và predict, mẫu/s.

Dùng audio ngẫu nhiên [B, NB_SAMP] đặt sẵn trên GPU nên không phụ thuộc ổ đĩa / DataLoader.
So sánh các cấu hình cuDNN:
  det   : cudnn.deterministic=True,  benchmark=False  (như common.utils.set_seed hiện tại)
  bench : cudnn.deterministic=False, benchmark=True
Chỉ đo, KHÔNG đổi gì trong vòng train. Mọi thay đổi cấu hình train phải đi qua tài liệu quy ước.

    python -m tools.speed_probe --config models/aasist_l/config.yaml --iters 30
"""
import argparse
import json
import time

import torch

from common.audio import NB_SAMP
from common.train import CLASS_WEIGHTS, create_optimizer
from common.utils import build_model, load_yaml

MODES = {"det": (True, False), "bench": (False, True)}


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure(cfg, device, mode, batch, iters, warmup, train):
    det, bench = MODES[mode]
    torch.backends.cudnn.deterministic = det
    torch.backends.cudnn.benchmark = bench
    torch.manual_seed(0)
    model = build_model(cfg["model"]).to(device)
    x = torch.randn(batch, NB_SAMP, device=device) * 0.1
    y = torch.randint(0, 2, (batch,), device=device)
    if train:
        model.train()
        opt, _ = create_optimizer(model.parameters(), cfg["optim"], 1000, steps_per_epoch=100)  # chỉ đo tốc độ, lịch lr không dùng
        crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(CLASS_WEIGHTS, device=device))

        def step():
            opt.zero_grad()
            crit(model.logits(x), y).backward()
            opt.step()
    else:
        model.eval()

        def step():
            with torch.no_grad():
                model(x)
    for _ in range(warmup):
        step()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    _sync(device)
    dt = time.perf_counter() - t0
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return batch * iters / dt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--train_batch", type=int, default=None, help="mặc định = batch_size trong config")
    ap.add_argument("--eval_batches", type=int, nargs="+", default=[24, 64])
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    device = torch.device(a.device)
    tb = a.train_batch or cfg["train"]["batch_size"]
    res = []
    for mode in a.modes:
        r = {"mode": mode, f"train_bs{tb}": round(measure(cfg, device, mode, tb, a.iters, a.warmup, True), 1)}
        for eb in a.eval_batches:
            r[f"predict_bs{eb}"] = round(measure(cfg, device, mode, eb, a.iters, a.warmup, False), 1)
        print(f"[speed] {mode:5s} " + "  ".join(f"{k}={v} mẫu/s" for k, v in r.items() if k != "mode"),
              flush=True)
        res.append(r)
    print(json.dumps({"device": str(device),
                      "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                      "results": res}, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
