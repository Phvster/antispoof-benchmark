"""Test LFCC-LCNN: số tham số, LFCC so với tính tay numpy/scipy, hằng số front-end trùng checkpoint gốc,
giao diện điểm (= z gốc), CE [0.1, 0.9] trên [0, z] = BCE có trọng số, nạp pretrained, lịch lr 'step',
smoke train + file điểm trên CPU."""
import os

import numpy as np
import pytest
import scipy.fft
import scipy.signal
import torch
import torch.nn.functional as F

import common.train as train_mod
from common.audio import NB_SAMP
from common.score_export import main as export_main
from common.utils import build_model, count_params, load_yaml
from models.lfcc_lcnn.model import LFCCLCNN, dct_ortho_matrix

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "lfcc_lcnn", "config.yaml")
CFG = load_yaml(CFG_PATH)
REF_NPZ = os.path.join(os.path.dirname(__file__), "reference", "lfcc_lcnn_frontend_orig.npz")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model(CFG["model"]).eval()


def test_param_count(model):
    assert count_params(model) == LFCCLCNN.EXPECTED_PARAMS == 275253
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 269729


def test_hyperparams_match_original_recipe():
    """00_train.sh: batch 64, lr 3e-4, StepLR(10 epoch, x0,5), Adam không weight decay."""
    o = CFG["optim"]
    assert CFG["train"]["batch_size"] == 64
    assert (o["optimizer"], o["base_lr"], o["weight_decay"]) == ("adam", 3e-4, 0.0)
    assert (o["scheduler"], o["step_size_epochs"], o["gamma"]) == ("step", 10, 0.5)
    assert o["betas"] == [0.9, 0.999]


def test_frontend_constants_match_original_checkpoint(model):
    """lfcc_fb (trimf) và ma trận DCT (gốc tạo bằng torch.rfft) trùng giá trị lưu trong
    la_trained_network.pt chính thức (trích ra tests/reference/lfcc_lcnn_frontend_orig.npz)."""
    ref = np.load(REF_NPZ)
    fe = model.model.m_frontend[0]
    np.testing.assert_allclose(fe.lfcc_fb.numpy(), ref["lfcc_fb"], atol=1e-5, rtol=0)
    np.testing.assert_allclose(fe.l_dct.weight.numpy(), ref["dct"], atol=1e-6, rtol=0)


def test_dct_matrix_is_scipy_dct2_ortho():
    c = dct_ortho_matrix(20).numpy()
    np.testing.assert_allclose(c, scipy.fft.dct(np.eye(20), type=2, norm="ortho", axis=0), atol=1e-6)


def lfcc_numpy(x, fb, n_fft=1024, hop=160, win_len=320, n_bins=256):
    """Tính tay LFCC theo util_frontend.LFCC gốc: pre-emphasis 0,97, STFT (center, pad 0, Hamming
    tuần hoàn 320 đặt giữa khung 1024), |X|^2, 256 bin đầu, filterbank, log10, DCT-II ortho,
    c0 = log10 năng lượng, delta + delta-delta (pad lặp biên)."""
    eps = np.finfo(np.float32).eps
    y = x.astype(np.float64).copy()
    y[1:] = x[1:] - 0.97 * x[:-1]
    y = np.pad(y, (n_fft // 2, n_fft // 2))
    win = np.zeros(n_fft)
    left = (n_fft - win_len) // 2
    win[left:left + win_len] = scipy.signal.get_window("hamming", win_len, fftbins=True)
    n_frames = 1 + (len(y) - n_fft) // hop
    frames = np.stack([y[i * hop:i * hop + n_fft] * win for i in range(n_frames)])
    sp = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    sp = sp[:, :n_bins]
    fbf = np.log10(sp @ fb + eps)
    c = scipy.fft.dct(fbf, type=2, norm="ortho", axis=1)
    c[:, 0] = np.log10((sp / n_fft).sum(axis=1) + eps)

    def delta(v):
        p = np.concatenate([v[:1], v, v[-1:]])
        return p[2:] - p[:-2]

    d = delta(c)
    return np.concatenate([c, d, delta(d)], axis=1)


def test_lfcc_matches_numpy_reference(model):
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(NB_SAMP) * 0.1).astype(np.float32)
    fe = model.model.m_frontend[0]
    with torch.no_grad():
        ours = fe(torch.from_numpy(x)[None])[0].numpy()
    ref = lfcc_numpy(x, fe.lfcc_fb.numpy().astype(np.float64))
    assert ours.shape == (1 + NB_SAMP // 160, 60) == ref.shape
    np.testing.assert_allclose(ours, ref, atol=1e-4, rtol=0)  # thực tế ~2e-6


def test_interface_score_is_original_logit(model):
    x = torch.randn(3, NB_SAMP) * 0.1
    with torch.no_grad():
        lg = model.logits(x)
        s = model(x)
        z = model.model(x)
    assert lg.shape == (3, 2) and s.shape == (3,)
    assert torch.all(lg[:, 0] == 0)
    torch.testing.assert_close(s, z, atol=0, rtol=0)
    # xác suất "thật" theo softmax = sigmoid(z) của bản gốc (_compute_score khi train)
    torch.testing.assert_close(lg.softmax(1)[:, 1], torch.sigmoid(z), atol=1e-6, rtol=0)


def test_weighted_ce_on_zero_z_is_weighted_bce():
    """CE weight [0.1, 0.9] trên [0, z] = BCE-with-logits có trọng số w_y, chuẩn hoá theo tổng w_y."""
    z = torch.randn(16)
    y = torch.randint(0, 2, (16,))
    w = torch.tensor(train_mod.CLASS_WEIGHTS)
    ce = F.cross_entropy(torch.stack([torch.zeros_like(z), z], 1), y, weight=w)
    bce = F.binary_cross_entropy_with_logits(z, y.float(), weight=w[y], reduction="sum") / w[y].sum()
    torch.testing.assert_close(ce, bce, atol=1e-6, rtol=0)


def test_frontend_has_no_gradient_and_backbone_learns(model):
    m = LFCCLCNN().train()
    x = torch.randn(4, NB_SAMP) * 0.1
    loss = F.cross_entropy(m.logits(x), torch.tensor([0, 1, 0, 1]))
    loss.backward()
    fe = m.model.m_frontend[0]
    assert fe.lfcc_fb.grad is None and fe.l_dct.weight.grad is None
    assert m.model.m_output_act[0].weight.grad is not None
    assert m.model.m_transform[0][0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("n", [NB_SAMP // 3, NB_SAMP * 2 + 123])
def test_full_mode_variable_length(model, n):
    with torch.no_grad():
        s = model(torch.randn(1, n) * 0.1)
    assert s.shape == (1,) and torch.isfinite(s).all()


def test_load_pretrained_strict(model, tmp_path):
    """Checkpoint dạng gốc (state_dict của Model, không tiền tố, hoặc 'module.') nạp strict."""
    sd = model.model.state_dict()
    p = tmp_path / "trained_network.pt"
    torch.save(sd, p)
    m = LFCCLCNN().eval()
    m.load_pretrained(str(p))
    x = torch.randn(1, NB_SAMP) * 0.1
    with torch.no_grad():
        torch.testing.assert_close(m(x), model(x), atol=1e-6, rtol=0)
    p2 = tmp_path / "dp.pt"
    torch.save({"module." + k: v for k, v in sd.items()}, p2)
    m.load_pretrained(str(p2))
    p3 = tmp_path / "bad.pt"
    torch.save({k: v for k, v in sd.items() if not k.startswith("m_output_act")}, p3)
    with pytest.raises(RuntimeError):
        m.load_pretrained(str(p3))


@pytest.mark.skipif(not os.environ.get("LFCC_LCNN_WEIGHTS"),
                    reason="đặt LFCC_LCNN_WEIGHTS=<la_trained_network.pt gốc> để chạy")
def test_load_real_pretrained():
    m = LFCCLCNN()
    m.load_pretrained(os.environ["LFCC_LCNN_WEIGHTS"])
    assert count_params(m) == 275253


def test_step_scheduler_halves_every_10_epochs():
    p = torch.nn.Parameter(torch.zeros(1))
    spe = 3
    opt, sched = train_mod.create_optimizer([p], CFG["optim"], 100 * spe, spe)
    lrs = []
    for epoch in range(25):
        lrs.append(opt.param_groups[0]["lr"])
        for _ in range(spe):
            opt.step()
            sched.step()
    expect = [3e-4 * 0.5 ** (e // 10) for e in range(25)]
    np.testing.assert_allclose(lrs, expect, rtol=1e-9)
    with pytest.raises(ValueError):
        train_mod.create_optimizer([p], CFG["optim"], 100)


def test_smoke_train_and_export_lfcc_lcnn(fake_la, tmp_path, monkeypatch):
    """CPU: train LFCC-LCNN 1 epoch (2 batch) -> best.pt -> file điểm cửa sổ + cả file."""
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
    for mode in ("window", "full"):
        path = export_main(["--checkpoint", str(out / "best.pt"),
                            "--protocol", str(proto / "asvspoof2019_la_eval.csv"),
                            "--audio_dir", fake_la["audio_dir"]["eval"], "--mode", mode,
                            "--train_name", "la19", "--test_name", "la19eval", "--aug", "A0",
                            "--seed", "0", "--out_dir", str(tmp_path / "scores"), "--batch_size", "4",
                            "--device", "cpu"])
        assert path.replace("\\", "/").endswith(f"scores/{mode}/lfcc_lcnn_la19_la19eval_A0_seed0.txt")
        vals = np.array([float(l.split()[1]) for l in open(path, encoding="utf-8")])
        assert len(vals) == fake_la["n"]["eval"] and np.isfinite(vals).all()
