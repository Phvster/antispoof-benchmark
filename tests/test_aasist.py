"""Test AASIST bản đầy đủ (B): số tham số, siêu tham số khớp AASIST.conf gốc, chiều nhãn (khớp output
gốc clovaai), nạp checkpoint gốc, smoke train + file điểm trên CPU.

Kiến trúc dùng chung với AASIST-L (models/aasist_l/model.py, A port); test ở đây kiểm tra rằng
cấu hình ĐẦY ĐỦ cũng cho output trùng bản gốc tests/reference/aasist_clovaai.py."""
import copy
import os

import numpy as np
import pytest
import torch

import common.train as train_mod
from common.audio import NB_SAMP
from common.score_export import main as export_main
from common.utils import build_model, count_params, load_yaml
from models.aasist.model import AASIST
from tests.reference import aasist_clovaai as ref

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "aasist", "config.yaml")
CFG = load_yaml(CFG_PATH)
AASIST_MD5 = "40ebc8a542c4effce39770c22396ff84"  # models/weights/AASIST.pth @ a04c986


def ref_model_with_same_weights(ours: AASIST) -> torch.nn.Module:
    torch.manual_seed(123)
    m = ref.Model(copy.deepcopy(ours.model.d_args))
    m.load_state_dict(ours.model.state_dict(), strict=True)
    return m


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model(CFG["model"]).eval()


def test_param_count(model):
    n = count_params(model)
    print(f"AASIST: {n:,} tham số")
    assert n == AASIST.EXPECTED_PARAMS == 297866


def test_hyperparams_match_original_conf():
    """Giá trị copy từ config/AASIST.conf gốc (commit a04c986)."""
    a = CFG["model"]["args"]
    assert a["first_conv"] == 128
    assert a["filts"] == [70, [1, 32], [32, 32], [32, 64], [64, 64]]
    assert a["gat_dims"] == [64, 32]
    assert a["pool_ratios"] == [0.5, 0.7, 0.5, 0.5]
    assert a["temperatures"] == [2.0, 2.0, 100.0, 100.0]
    assert CFG["train"]["batch_size"] == 24
    o = CFG["optim"]
    assert (o["base_lr"], o["lr_min"], o["weight_decay"], o["scheduler"]) == (1e-4, 5e-6, 1e-4, "cosine")


def test_defaults_equal_config():
    """Gọi AASIST() không tham số phải ra đúng model như config (mặc định = AASIST.conf)."""
    torch.manual_seed(0)
    a = AASIST()
    torch.manual_seed(0)
    b = AASIST(**CFG["model"]["args"])
    assert count_params(a) == count_params(b) == 297866
    assert a.model.d_args == b.model.d_args


def test_registry_name_only():
    assert isinstance(build_model({"name": "aasist", "args": CFG["model"]["args"]}), AASIST)


def test_forward_is_logit_difference(model):
    x = torch.randn(3, NB_SAMP) * 0.1
    with torch.no_grad():
        lg = model.logits(x)
        s = model(x)
    assert lg.shape == (3, 2)
    torch.testing.assert_close(s, lg[:, 1] - lg[:, 0], atol=1e-6, rtol=0)


def test_label_direction_logits_equal_clovaai_output(model):
    m_ref = ref_model_with_same_weights(model).eval()
    x = torch.randn(2, NB_SAMP) * 0.1
    with torch.no_grad():
        _, out_ref = m_ref(x)
        out = model.logits(x)
    torch.testing.assert_close(out, out_ref, atol=1e-6, rtol=0)


def test_train_mode_matches_original(model):
    """Chế độ train (dropout, BN theo batch) vẫn trùng bản gốc. no_grad + batch 2 để vừa RAM máy local:
    no_grad không đổi hành vi train-mode (dropout/BN vẫn chạy kiểu train), chỉ không giữ đồ thị gradient."""
    ours = copy.deepcopy(model).train()
    m_ref = ref_model_with_same_weights(ours).train()
    torch.manual_seed(5)
    x = torch.randn(2, NB_SAMP) * 0.1
    with torch.no_grad():
        torch.manual_seed(9)
        out = ours.logits(x)
        torch.manual_seed(9)
        _, out_ref = m_ref(x)
    torch.testing.assert_close(out, out_ref, atol=1e-6, rtol=0)


# Chế độ cả file: một đoạn ngắn hơn cửa sổ và một đoạn dài hơn cửa sổ (không cần quá dài để kiểm độ dài thay đổi)
@pytest.mark.parametrize("n", [NB_SAMP // 3, NB_SAMP + 4123])
def test_full_mode_variable_length(model, n):
    with torch.no_grad():
        s = model(torch.randn(1, n) * 0.1)
    assert s.shape == (1,) and torch.isfinite(s).all()


def test_load_pretrained_strict(model, tmp_path):
    sd = ref_model_with_same_weights(model).state_dict()
    p = tmp_path / "orig.pth"
    torch.save(sd, p)
    m = AASIST(**CFG["model"]["args"]).eval()
    m.load_pretrained(str(p))
    x = torch.randn(1, NB_SAMP) * 0.1
    with torch.no_grad():
        torch.testing.assert_close(m.logits(x), model.logits(x), atol=1e-6, rtol=0)
    p3 = tmp_path / "bad.pth"
    torch.save({k: v for k, v in list(sd.items())[1:]}, p3)
    with pytest.raises(RuntimeError):
        m.load_pretrained(str(p3))


def test_aasist_l_weights_do_not_fit_aasist(tmp_path):
    """Nhầm checkpoint AASIST-L vào AASIST phải báo lỗi (strict), không lặng lẽ chạy sai."""
    from models.aasist_l.model import AASISTL
    p = tmp_path / "l.pth"
    torch.save(AASISTL().model.state_dict(), p)
    with pytest.raises(RuntimeError):
        AASIST().load_pretrained(str(p))


@pytest.mark.skipif(not os.environ.get("AASIST_WEIGHTS"),
                    reason="đặt AASIST_WEIGHTS=<đường dẫn AASIST.pth gốc> để chạy")
def test_load_real_pretrained():
    from common.data import md5sum
    assert md5sum(os.environ["AASIST_WEIGHTS"]) == AASIST_MD5
    m = AASIST(**CFG["model"]["args"])
    m.load_pretrained(os.environ["AASIST_WEIGHTS"])
    assert count_params(m) == 297866


def test_smoke_train_and_export_aasist(fake_la, tmp_path, monkeypatch):
    """CPU: train AASIST 1 epoch (2 batch) -> best.pt -> file điểm chế độ cửa sổ."""
    from protocols.convert_asvspoof2019_la import main as convert_main
    monkeypatch.setattr(train_mod, "MAX_EPOCHS", 1)
    proto = tmp_path / "protocols"
    convert_main(["--src", fake_la["proto_dir"], "--out_dir", str(proto), "--no_count_check"])
    out = tmp_path / "run"
    st = train_mod.main([
        "--config", CFG_PATH, "--seed", "0", "--out_dir", str(out),
        "--train_protocol", str(proto / "asvspoof2019_la_train.csv"),
        "--train_audio_dir", fake_la["audio_dir"]["train"],
        "--dev_protocol", str(proto / "asvspoof2019_la_dev.csv"),
        "--dev_audio_dir", fake_la["audio_dir"]["dev"], "--ext", ".flac",
        "--batch_size", "2", "--num_workers", "0", "--limit_batches", "2", "--device", "cpu"])
    assert st["state"] == "finished" and (out / "best.pt").exists()
    path = export_main(["--checkpoint", str(out / "best.pt"),
                        "--protocol", str(proto / "asvspoof2019_la_eval.csv"),
                        "--audio_dir", fake_la["audio_dir"]["eval"], "--mode", "window",
                        "--train_name", "la19", "--test_name", "la19eval", "--aug", "A0",
                        "--seed", "0", "--out_dir", str(tmp_path / "scores"), "--batch_size", "4",
                        "--device", "cpu"])
    assert path.replace("\\", "/").endswith("scores/window/aasist_la19_la19eval_A0_seed0.txt")
    vals = np.array([float(l.split()[1]) for l in open(path, encoding="utf-8")])
    assert len(vals) == fake_la["n"]["eval"] and np.isfinite(vals).all()
