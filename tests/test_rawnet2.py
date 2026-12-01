"""Test RawNet2 (B): số tham số, chiều nhãn (khớp output gốc clovaai), sinc buffer,
config không bị sửa, nạp checkpoint dạng gốc, smoke train + file điểm trên CPU."""
import copy
import os

import numpy as np
import pytest
import torch

import common.train as train_mod
from common.audio import NB_SAMP
from common.score_export import main as export_main
from common.utils import build_model, count_params, load_yaml
from models.rawnet2.model import RawNet2
from tests.reference import rawnet2_clovaai as ref

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "rawnet2", "config.yaml")
CFG = load_yaml(CFG_PATH)

# Đếm tay theo kiến trúc (GRU 3 lớp x 1024 chiếm ~16,1 triệu): xem PR mô tả.
EXPECTED_PARAMS = 17_621_410


def ref_model_with_same_weights(ours: RawNet2) -> torch.nn.Module:
    """Model gốc clovaai, cùng trọng số với `ours` (state_dict gốc = state_dict của ours.model)."""
    torch.manual_seed(123)
    m = ref.Model(copy.deepcopy(ours.model.d_args))
    m.load_state_dict(ours.model.state_dict(), strict=True)
    return m


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model(CFG["model"]).eval()


def test_param_count_matches_original(model):
    m_ref = ref.Model(copy.deepcopy(model.model.d_args))
    n = count_params(model)
    print(f"RawNet2: {n:,} tham số")
    assert n == count_params(m_ref) == EXPECTED_PARAMS


def test_hyperparams_match_original_conf():
    """Giá trị copy từ config/RawNet2_baseline.conf gốc (commit a04c986)."""
    a = CFG["model"]["args"]
    assert a["first_conv"] == 1024
    assert a["filts"] == [20, [20, 20], [20, 128], [128, 128]]
    assert (a["nb_fc_node"], a["gru_node"], a["nb_gru_layer"]) == (1024, 1024, 3)
    assert CFG["train"]["batch_size"] == 32
    o = CFG["optim"]
    assert (o["base_lr"], o["lr_min"], o["weight_decay"], o["scheduler"]) == (1e-4, 5e-6, 1e-4, "cosine")


def test_registry_name_only():
    m = build_model({"name": "rawnet2", "args": CFG["model"]["args"]})
    assert isinstance(m, RawNet2)


def test_config_not_mutated():
    """Bản gốc sửa thẳng d_args['filts'][2][0]; bản port không được sửa config truyền vào."""
    args = copy.deepcopy(CFG["model"]["args"])
    RawNet2(**args)
    assert args == CFG["model"]["args"]


def test_forward_is_logit_difference(model):
    x = torch.randn(3, NB_SAMP) * 0.1
    with torch.no_grad():
        lg = model.logits(x)
        s = model(x)
    assert lg.shape == (3, 2)
    torch.testing.assert_close(s, lg[:, 1] - lg[:, 0], atol=1e-6, rtol=0)


def test_label_direction_logits_equal_clovaai_output(model):
    """Không đảo cột: logits(x) == output gốc clovaai (cột 0 = giả, cột 1 = thật)."""
    m_ref = ref_model_with_same_weights(model).eval()
    x = torch.randn(2, NB_SAMP) * 0.1
    with torch.no_grad():
        _, out_ref = m_ref(x)
        out = model.logits(x)
    torch.testing.assert_close(out, out_ref, atol=1e-5, rtol=0)


def test_sinc_buffer_matches_original(model):
    """band_pass: giá trị trùng bộ lọc bản gốc dựng trong forward, là buffer không persistent."""
    m_ref = ref_model_with_same_weights(model)
    ours = model.model.Sinc_conv
    x = torch.randn(2, 1, NB_SAMP) * 0.1
    with torch.no_grad():
        y_ref = m_ref.Sinc_conv(x)  # bản gốc dựng band_pass ở đây
    torch.testing.assert_close(ours.band_pass, m_ref.Sinc_conv.band_pass, atol=1e-6, rtol=0)
    assert "band_pass" in dict(ours.named_buffers())
    assert not any("band_pass" in k for k in model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(ours(x), y_ref, atol=1e-5, rtol=0)


def test_train_mode_matches_original(model):
    """Chế độ train (BatchNorm dùng thống kê của batch) -> output trùng bản gốc."""
    ours = copy.deepcopy(model).train()
    m_ref = ref_model_with_same_weights(ours).train()
    x = torch.randn(3, NB_SAMP) * 0.1
    out = ours.logits(x)
    _, out_ref = m_ref(x)
    torch.testing.assert_close(out, out_ref, atol=1e-5, rtol=0)


@pytest.mark.parametrize("n", [NB_SAMP // 3, NB_SAMP * 2 + 123])
def test_full_mode_variable_length(model, n):
    with torch.no_grad():
        s = model(torch.randn(1, n) * 0.1)
    assert s.shape == (1,) and torch.isfinite(s).all()


def test_load_pretrained_strict(model, tmp_path):
    """Checkpoint dạng gốc (key không tiền tố, hoặc 'module.') nạp strict; thiếu key -> lỗi."""
    sd = ref_model_with_same_weights(model).state_dict()
    p = tmp_path / "orig.pth"
    torch.save(sd, p)
    m = RawNet2(**CFG["model"]["args"]).eval()
    m.load_pretrained(str(p))
    x = torch.randn(1, NB_SAMP) * 0.1
    with torch.no_grad():
        torch.testing.assert_close(m.logits(x), model.logits(x), atol=1e-6, rtol=0)
    p2 = tmp_path / "dp.pth"
    torch.save({"module." + k: v for k, v in sd.items()}, p2)
    m.load_pretrained(str(p2))
    p3 = tmp_path / "bad.pth"
    torch.save({k: v for k, v in list(sd.items())[1:]}, p3)
    with pytest.raises(RuntimeError):
        m.load_pretrained(str(p3))


def test_smoke_train_and_export_rawnet2(fake_la, tmp_path, monkeypatch):
    """CPU: train RawNet2 1 epoch (2 batch) -> best.pt -> file điểm chế độ cửa sổ."""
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
    assert path.replace("\\", "/").endswith("scores/window/rawnet2_la19_la19eval_A0_seed0.txt")
    vals = np.array([float(l.split()[1]) for l in open(path, encoding="utf-8")])
    assert len(vals) == fake_la["n"]["eval"] and np.isfinite(vals).all()
