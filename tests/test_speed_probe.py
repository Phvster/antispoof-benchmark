"""tools/speed_probe.py chạy được trên CPU và trả số mẫu/s dương cho mọi cấu hình."""
from tools.speed_probe import main


def test_speed_probe_cpu():
    res = main(["--config", "models/aasist_l/config.yaml", "--iters", "1", "--warmup", "0",
                "--train_batch", "2", "--eval_batches", "2", "--device", "cpu"])
    assert [r["mode"] for r in res] == ["det", "bench"]
    assert all(v > 0 for r in res for k, v in r.items() if k != "mode")
