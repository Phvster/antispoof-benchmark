"""Test XLS-R + AASIST (B). Dùng XLS-R "tí hon" ngẫu nhiên (cùng kiểu kiến trúc, nhỏ) để chạy CPU.

Kiểm: back-end trùng NGUYÊN VĂN bản gốc tests/reference/xlsr_aasist_tak.py (cùng front-end, cùng
trọng số -> cùng logits, chế độ eval và train), hướng nhãn/điểm, độ dài thay đổi, đổi tên khoá
fairseq -> HF khi nạp checkpoint tác giả (strict, báo lỗi khoá lạ), config đúng bài gốc,
smoke train 1 epoch + xuất file điểm. Cần `transformers` (pip install transformers).
"""
import copy
import os
import random
import re

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

import common.train as train_mod  # noqa: E402
from common.audio import NB_SAMP  # noqa: E402
from common.score_export import main as export_main  # noqa: E402
from common.utils import build_model, count_params, load_yaml  # noqa: E402
from models import REGISTRY  # noqa: E402
from models.xlsr_aasist import model as M  # noqa: E402
from tests.reference import xlsr_aasist_tak as ref  # noqa: E402

HERE = os.path.dirname(__file__)
CFG_PATH = os.path.join(HERE, "..", "models", "xlsr_aasist", "config.yaml")
CFG_AUTHOR = os.path.join(HERE, "..", "models", "xlsr_aasist", "config_author_ckpt.yaml")

# Cùng kiểu kiến trúc XLS-R (layer norm ở conv, stable layer norm, 7 lớp conv, stride 320) nhưng nhỏ.
TINY = dict(M.XLSR_300M_CONFIG, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=64, conv_dim=[16] * 7, num_conv_pos_embeddings=16,
            num_conv_pos_embedding_groups=2)


def tiny(seed=0):
    torch.manual_seed(seed)
    return M.XLSRAASIST(ssl_config=TINY)


def ref_with_same_weights(ours, monkeypatch):
    """Model gốc của tác giả, front-end = front-end HF của mình (thay SSLModel fairseq)."""
    front = copy.deepcopy(ours.model.ssl_model)
    monkeypatch.setattr(ref, "SSLModel", lambda device: front)
    m = ref.Model(None, "cpu")
    m.load_state_dict(ours.model.state_dict(), strict=True)
    return m


@pytest.fixture(scope="module")
def model():
    return tiny().eval()


def test_backend_logits_equal_original_eval(model, monkeypatch):
    m_ref = ref_with_same_weights(model, monkeypatch).eval()
    torch.manual_seed(1)
    x = torch.randn(2, NB_SAMP) * 0.1
    with torch.no_grad():
        out_ref = m_ref(x)
        out = model.logits(x)
    assert out.shape == (2, 2)
    torch.testing.assert_close(out, out_ref, atol=1e-6, rtol=0)


def test_backend_equal_original_train_mode(model, monkeypatch):
    ours = copy.deepcopy(model).train()
    m_ref = ref_with_same_weights(ours, monkeypatch).train()
    torch.manual_seed(5)
    x = torch.randn(2, NB_SAMP) * 0.1
    def reseed():  # layerdrop/dropout của HF có thể dùng torch hoặc numpy RNG tùy phiên bản
        torch.manual_seed(9); np.random.seed(9); random.seed(9)
    with torch.no_grad():
        reseed()
        out = ours.logits(x)
        reseed()
        out_ref = m_ref(x)
    torch.testing.assert_close(out, out_ref, atol=1e-6, rtol=0)


def test_forward_is_logit_difference(model):
    x = torch.randn(3, NB_SAMP) * 0.1
    with torch.no_grad():
        lg = model.logits(x)
        s = model(x)
    assert s.shape == (3,)
    torch.testing.assert_close(s, lg[:, 1] - lg[:, 0], atol=1e-6, rtol=0)


def test_spec_augment_off(model):
    c = model.model.ssl_model.model.config
    assert c.mask_time_prob == 0.0 and c.mask_feature_prob == 0.0


@pytest.mark.parametrize("n", [NB_SAMP // 3, NB_SAMP + 4123])
def test_full_mode_variable_length(model, n):
    with torch.no_grad():
        s = model(torch.randn(1, n) * 0.1)
    assert s.shape == (1,) and torch.isfinite(s).all()


# ---- checkpoint tác giả: khoá fairseq ------------------------------------------------------
_HF_TO_FAIRSEQ = [
    (r"^feature_extractor\.conv_layers\.(\d+)\.conv\.(weight|bias)$", r"feature_extractor.conv_layers.\1.0.\2"),
    (r"^feature_extractor\.conv_layers\.(\d+)\.layer_norm\.(weight|bias)$", r"feature_extractor.conv_layers.\1.2.1.\2"),
    (r"^feature_projection\.layer_norm\.(weight|bias)$", r"layer_norm.\1"),
    (r"^feature_projection\.projection\.(weight|bias)$", r"post_extract_proj.\1"),
    (r"^encoder\.pos_conv_embed\.conv\.bias$", r"encoder.pos_conv.0.bias"),
    (r"^encoder\.pos_conv_embed\.conv\.(?:weight_g|parametrizations\.weight\.original0)$", r"encoder.pos_conv.0.weight_g"),
    (r"^encoder\.pos_conv_embed\.conv\.(?:weight_v|parametrizations\.weight\.original1)$", r"encoder.pos_conv.0.weight_v"),
    (r"^encoder\.layer_norm\.(weight|bias)$", r"encoder.layer_norm.\1"),
    (r"^encoder\.layers\.(\d+)\.attention\.(k|v|q|out)_proj\.(weight|bias)$", r"encoder.layers.\1.self_attn.\2_proj.\3"),
    (r"^encoder\.layers\.(\d+)\.layer_norm\.(weight|bias)$", r"encoder.layers.\1.self_attn_layer_norm.\2"),
    (r"^encoder\.layers\.(\d+)\.feed_forward\.intermediate_dense\.(weight|bias)$", r"encoder.layers.\1.fc1.\2"),
    (r"^encoder\.layers\.(\d+)\.feed_forward\.output_dense\.(weight|bias)$", r"encoder.layers.\1.fc2.\2"),
    (r"^encoder\.layers\.(\d+)\.final_layer_norm\.(weight|bias)$", r"encoder.layers.\1.final_layer_norm.\2"),
]


def fake_author_checkpoint(ours: M.XLSRAASIST, prefix="") -> dict:
    """Dựng state_dict giống best_SSL_model_LA.pth: back-end + XLS-R theo tên fairseq + khoá pretrain thừa."""
    sd = {}
    for k, v in ours.model.state_dict().items():
        if k.startswith("ssl_model.model."):
            hk = k[len("ssl_model.model."):]
            for pat, rep in _HF_TO_FAIRSEQ:
                if re.match(pat, hk):
                    sd["ssl_model.model." + re.sub(pat, rep, hk)] = v.clone()
                    break
            else:
                raise AssertionError(f"test thiếu quy tắc ngược cho {hk}")
        else:
            sd[k] = v.clone()
    sd["ssl_model.model.quantizer.vars"] = torch.zeros(1, 4, 8)
    sd["ssl_model.model.project_q.weight"] = torch.zeros(4, 8)
    sd["ssl_model.model.final_proj.weight"] = torch.zeros(4, 32)
    sd["ssl_model.model.mask_emb"] = torch.zeros(32)
    return {prefix + k: v for k, v in sd.items()}


@pytest.mark.parametrize("prefix", ["", "module."])
def test_load_author_checkpoint_fairseq_names(model, tmp_path, prefix):
    p = tmp_path / "best_SSL_model_LA.pth"
    torch.save(fake_author_checkpoint(model, prefix), p)
    m = tiny(seed=123).eval()  # trọng số khác hẳn trước khi nạp
    ignored = m.load_pretrained(str(p))
    assert sorted(ignored) == ["final_proj.weight", "mask_emb", "project_q.weight", "quantizer.vars"]
    x = torch.randn(2, NB_SAMP) * 0.1
    with torch.no_grad():
        torch.testing.assert_close(m.logits(x), model.logits(x), atol=1e-6, rtol=0)


def test_unknown_fairseq_key_raises(model, tmp_path):
    sd = fake_author_checkpoint(model)
    sd["ssl_model.model.encoder.something_new.weight"] = torch.zeros(1)
    p = tmp_path / "bad.pth"
    torch.save(sd, p)
    with pytest.raises(KeyError, match="không đổi tên được"):
        tiny(seed=1).load_pretrained(str(p))


def test_missing_backend_key_raises(model, tmp_path):
    sd = fake_author_checkpoint(model)
    del sd["out_layer.weight"]
    p = tmp_path / "bad2.pth"
    torch.save(sd, p)
    with pytest.raises(RuntimeError, match="back-end"):
        tiny(seed=1).load_pretrained(str(p))


def test_config_matches_original_training():
    """main_SSL_LA.py gốc: Adam lr 1e-6 cố định, wd 1e-4, batch 14."""
    cfg = load_yaml(CFG_PATH)
    o = cfg["optim"]
    assert (o["optimizer"], o["base_lr"], o["weight_decay"], o["scheduler"]) == ("adam", 1e-6, 1e-4, "none")
    assert cfg["train"]["batch_size"] == 14
    assert cfg["model"]["args"]["ssl_weights"] == "facebook/wav2vec2-xls-r-300m"
    assert load_yaml(CFG_AUTHOR)["model"]["args"]["ssl_weights"] is None


def test_not_in_registry():
    """Cố ý KHÔNG đăng ký: test chung tests/test_models_registry.py dựng model mặc định (317 triệu tham số)."""
    assert "xlsr_aasist" not in REGISTRY


@pytest.mark.skipif(not os.environ.get("XLSR_FULL"), reason="đặt XLSR_FULL=1 để dựng XLS-R 300M thật (~1,3 GB RAM)")
def test_full_size_architecture_param_count():
    m = build_model(load_yaml(CFG_AUTHOR)["model"])
    n = count_params(m)
    print(f"XLS-R 300M + AASIST: {n:,} tham số")
    assert 310e6 < n < 330e6


@pytest.mark.skipif(not os.environ.get("XLSR_AUTHOR_CKPT"),
                    reason="đặt XLSR_AUTHOR_CKPT=<best_SSL_model_LA.pth> để thử nạp checkpoint thật")
def test_load_real_author_checkpoint():
    m = build_model(load_yaml(CFG_AUTHOR)["model"])
    ignored = m.load_pretrained(os.environ["XLSR_AUTHOR_CKPT"])
    print("khoá fairseq bỏ qua:", ignored)


def test_smoke_train_and_export_xlsr(fake_la, tmp_path, monkeypatch):
    """CPU: train XLS-R tí hon 1 epoch (2 batch) theo config gốc -> best.pt -> file điểm cửa sổ."""
    import yaml
    from protocols.convert_asvspoof2019_la import main as convert_main
    monkeypatch.setattr(train_mod, "MAX_EPOCHS", 1)
    cfg = load_yaml(CFG_PATH)
    cfg["model"]["args"] = {"ssl_weights": None, "ssl_config": TINY}
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    proto = tmp_path / "protocols"
    convert_main(["--src", fake_la["proto_dir"], "--out_dir", str(proto), "--no_count_check"])
    out = tmp_path / "run"
    st = train_mod.main([
        "--config", str(cfg_path), "--seed", "0", "--out_dir", str(out),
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
    assert path.replace("\\", "/").endswith("scores/window/xlsr_aasist_la19_la19eval_A0_seed0.txt")
    vals = np.array([float(l.split()[1]) for l in open(path, encoding="utf-8")])
    assert len(vals) == fake_la["n"]["eval"] and np.isfinite(vals).all()
