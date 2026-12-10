"""
LFCC-LCNN — baseline ASVspoof 2021 LA (Xin Wang, NII).

Copyright (c) 2020, Xin Wang, National Institute of Informatics. BSD 3-Clause License.
(dct gốc trong sandbox/util_dsp.py chuyển thể từ zh217/torch-dct, MIT.)

Port từ https://github.com/asvspoof-challenge/2021, thư mục LA/Baseline-LFCC-LCNN,
commit 9b33f5eca887bd3bf629e3fb79428cd9bb7ac972:
  - project/baseline_LA/model.py      (Model: m_frontend, m_transform, m_before_pooling, m_output_act)
  - sandbox/util_frontend.py          (LFCC, trimf, delta)
  - sandbox/util_dsp.py               (LinearDCT / dct)
  - sandbox/block_nn.py               (BLSTMLayer, MaxFeatureMap2D)
Kiến trúc và tên module giữ NGUYÊN VĂN để nạp thẳng checkpoint gốc
(https://www.asvspoof.org/asvspoof2021/pre_trained_LA_LFCC-LCNN.zip) bằng load_state_dict strict=True.

Chỗ đổi so với bản gốc (đánh dấu "[port]"), output không đổi (tests/test_lfcc_lcnn.py so với numpy/scipy):
  1. torch.stft: bản gốc dùng layout thực (..., 2) cũ của PyTorch 1.6 rồi torch.norm(., 2, -1).pow(2);
     ở đây return_complex=True rồi .abs().pow(2) — cùng giá trị.
  2. LinearDCT: bản gốc khởi tạo bằng dct() dùng torch.rfft (đã bị xoá khỏi PyTorch). Ở đây khởi tạo
     trực tiếp bằng ma trận DCT-II trực chuẩn (cùng giá trị; weight vẫn nằm trong state_dict như gốc).
  3. Bỏ phần không thuộc mạng của khung NII: protocol_parse, fileinfo, in score ra log, Loss().
  4. Chỉ giữ 1 front-end (bản gốc là list 1 phần tử, v_submodels = 1) — vẫn là ModuleList để giữ tên khoá.

Wrapper LFCCLCNN (cuối file) theo giao diện chung:
  bản gốc ra 1 số z/câu (embedding trước sigmoid; train: sigmoid + BCE, nhãn 1 = thật; suy luận: z).
  logits(x) = [0, z]  -> softmax(logits)[:, 1] = sigmoid(z) đúng xác suất "thật" của bản gốc;
  forward(x) = logits[:,1] - logits[:,0] = z = điểm suy luận gốc (điểm cao = thật).
  Không đổi Linear(96, 1).

Khác công thức train gốc (do QUY ƯỚC CHUNG, không phải do port — xem CONVENTIONS.md):
  - input cửa sổ 64.600 mẫu (common/audio.py) thay vì cả câu không cắt;
  - CE trọng số [0.1, 0.9] trên logits [0, z] (= BCE có trọng số) thay vì BCE không trọng số;
  - chọn checkpoint theo dev EER, dừng sớm sau 10 epoch (gốc: theo dev loss, no-best-epochs 50);
  - chấm dev ở model.eval() (gốc mặc định giữ train mode khi validation);
  - train từ đầu (00_train.sh gốc fine-tune từ checkpoint 2019 LA);
  - sampler ngẫu nhiên thường (gốc: block_shuffle_by_length, vì câu dài ngắn khác nhau).
Giữ như gốc: Adam lr 3e-4, betas mặc định, không weight decay, batch 64, StepLR (x0,5 mỗi 10 epoch).
"""

import sys

import numpy as np
import torch
import torch.nn as torch_nn
import torch.nn.functional as torch_nn_func
from torch import Tensor


# ============================================================================ sandbox/block_nn.py
class BLSTMLayer(torch_nn.Module):
    """ Wrapper over dilated conv1D
    Input tensor:  (batchsize=1, length, dim_in)
    Output tensor: (batchsize=1, length, dim_out)
    We want to keep the length the same
    """
    def __init__(self, input_dim, output_dim):
        super(BLSTMLayer, self).__init__()
        if output_dim % 2 != 0:
            print("Output_dim of BLSTMLayer is {:d}".format(output_dim))
            print("BLSTMLayer expects a layer size of even number")
            sys.exit(1)
        # bi-directional LSTM
        self.l_blstm = torch_nn.LSTM(input_dim, output_dim // 2, \
                                     bidirectional=True)
    def forward(self, x):
        # permute to (length, batchsize=1, dim)
        blstm_data, _ = self.l_blstm(x.permute(1, 0, 2))
        # permute it backt to (batchsize=1, length, dim)
        return blstm_data.permute(1, 0, 2)


class MaxFeatureMap2D(torch_nn.Module):
    """ Max feature map (along 2D)

    Input: (batch, channel, ...) -> Output: (batch, channel//2, ...)
    By default, Max-feature-map is on channel dimension.
    """
    def __init__(self, max_dim = 1):
        super().__init__()
        self.max_dim = max_dim

    def forward(self, inputs):
        # suppose inputs (batchsize, channel, length, dim)

        shape = list(inputs.size())

        if self.max_dim >= len(shape):
            print("MaxFeatureMap: maximize on %d dim" % (self.max_dim))
            print("But input has %d dimensions" % (len(shape)))
            sys.exit(1)
        if shape[self.max_dim] // 2 * 2 != shape[self.max_dim]:
            print("MaxFeatureMap: maximize on %d dim" % (self.max_dim))
            print("But this dimension has an odd number of data")
            sys.exit(1)
        shape[self.max_dim] = shape[self.max_dim]//2
        shape.insert(self.max_dim, 2)

        # view to (batchsize, 2, channel//2, ...)
        # maximize on the 2nd dim
        m, i = inputs.view(*shape).max(self.max_dim)
        return m


# ============================================================================ sandbox/util_dsp.py
def dct_ortho_matrix(n: int) -> Tensor:
    """[port] Ma trận DCT-II trực chuẩn C[k, i] = s_k cos(pi k (2i+1) / 2n), s_0 = sqrt(1/n),
    s_k = sqrt(2/n). Bằng `dct(torch.eye(n), norm='ortho').t()` của bản gốc (gốc dùng torch.rfft)."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.cos(np.pi * k * (2 * i + 1) / (2 * n)) * np.sqrt(2.0 / n)
    c[0] /= np.sqrt(2.0)
    return torch.from_numpy(c.astype(np.float32))


class LinearDCT(torch_nn.Linear):
    """Implement any DCT as a linear layer (y = C x). [port] chỉ hỗ trợ type 'dct', norm 'ortho'
    — cấu hình duy nhất LFCC dùng."""
    def __init__(self, in_features, type, norm=None, bias=False):
        if type != 'dct' or norm != 'ortho':
            raise NotImplementedError("[port] chỉ có LinearDCT(type='dct', norm='ortho')")
        self.type = type
        self.N = in_features
        self.norm = norm
        super(LinearDCT, self).__init__(in_features, in_features, bias=bias)

    def reset_parameters(self):
        self.weight.data = dct_ortho_matrix(self.N)
        self.weight.requires_grad = False # don't learn this!


# ============================================================================ sandbox/util_frontend.py
def trimf(x, params):
    """
    trimf: similar to Matlab definition
    https://www.mathworks.com/help/fuzzy/trimf.html?s_tid=srchtitle

    """
    if len(params) != 3:
        print("trimp requires params to be a list of 3 elements")
        sys.exit(1)
    a = params[0]
    b = params[1]
    c = params[2]
    if a > b or b > c:
        print("trimp(x, [a, b, c]) requires a<=b<=c")
        sys.exit(1)
    y = torch.zeros_like(x, dtype=torch.float32)  # nii_conf.d_dtype = torch.float32
    if a < b:
        index = torch.logical_and(a < x, x < b)
        y[index] = (x[index] - a) / (b - a)
    if b < c:
        index = torch.logical_and(b < x, x < c)
        y[index] = (c - x[index]) / (c - b)
    y[x == b] = 1
    return y

def delta(x):
    """ x (batch, Length, dim) -> output (batch, Length, dim); delta along Length dimension
    """
    length = x.shape[1]
    output = torch.zeros_like(x)
    x_temp = torch_nn_func.pad(x.unsqueeze(1), (0, 0, 1, 1),
                               'replicate').squeeze(1)
    output = -1 * x_temp[:, 0:length] + x_temp[:,2:]
    return output


class LFCC(torch_nn.Module):
    """ Based on asvspoof.org baseline Matlab code.
    Difference: with_energy is added to set the first dimension as energy
    """
    def __init__(self, fl, fs, fn, sr, filter_num,
                 with_energy=False, with_emphasis=True,
                 with_delta=True, flag_for_LFB=False,
                 num_coef=None, min_freq=0, max_freq=1):
        """ fl: frame length, fs: frame shift, fn: FFT points, sr: sampling rate,
        filter_num: number of filters; min_freq/max_freq: fraction of sr // 2.
        """
        super(LFCC, self).__init__()
        self.fl = fl
        self.fs = fs
        self.fn = fn
        self.sr = sr
        self.filter_num = filter_num
        self.num_coef = num_coef

        # decide the range of frequency bins
        if min_freq >= 0 and min_freq < max_freq and max_freq <= 1:
            self.min_freq_bin = int(min_freq * (fn//2+1))
            self.max_freq_bin = int(max_freq * (fn//2+1))
            self.num_fft_bins = self.max_freq_bin - self.min_freq_bin
        else:
            print("LFCC cannot work with min_freq {:f} and max_freq {:}".format(
                min_freq, max_freq))
            sys.exit(1)

        # build the triangle filter bank
        f = (sr / 2) * torch.linspace(min_freq, max_freq, self.num_fft_bins)
        filter_bands = torch.linspace(min(f), max(f), filter_num+2)

        filter_bank = torch.zeros([self.num_fft_bins, filter_num])
        for idx in range(filter_num):
            filter_bank[:, idx] = trimf(
                f, [filter_bands[idx],
                    filter_bands[idx+1],
                    filter_bands[idx+2]])
        self.lfcc_fb = torch_nn.Parameter(filter_bank, requires_grad=False)

        # DCT as a linear transformation layer
        self.l_dct = LinearDCT(filter_num, 'dct', norm='ortho')

        # opts
        self.with_energy = with_energy
        self.with_emphasis = with_emphasis
        self.with_delta = with_delta
        self.flag_for_LFB = flag_for_LFB
        if self.num_coef is None:
            self.num_coef = filter_num

        return

    def forward(self, x):
        """ x: tensor(batch, length) -> lfcc_output: tensor(batch, frame_num, dim_num)
        """
        # pre-emphsis
        if self.with_emphasis:
            # to avoid side effect
            x_copy = torch.zeros_like(x) + x
            x_copy[:, 1:] = x[:, 1:]  - 0.97 * x[:, 0:-1]
        else:
            x_copy = x

        # STFT  [port] return_complex=True; |X|^2 thay cho torch.norm(x_stft, 2, -1).pow(2)
        x_stft = torch.stft(x_copy, self.fn, self.fs, self.fl,
                            window=torch.hamming_window(self.fl).to(x.device),
                            onesided=True, pad_mode="constant", return_complex=True)
        # amplitude
        sp_amp = x_stft.abs().pow(2).permute(0, 2, 1).contiguous()

        if self.min_freq_bin > 0 or self.max_freq_bin < (self.fn//2+1):
            sp_amp = sp_amp[:, :, self.min_freq_bin:self.max_freq_bin]

        # filter bank
        fb_feature = torch.log10(torch.matmul(sp_amp, self.lfcc_fb) +
                                 torch.finfo(torch.float32).eps)

        # DCT (if necessary, remove DCT)
        lfcc = self.l_dct(fb_feature) if not self.flag_for_LFB else fb_feature

        # Truncate the output of l_dct when necessary
        if not self.flag_for_LFB and self.num_coef != self.filter_num:
            lfcc = lfcc[:, :, :self.num_coef]


        # Add energy
        if self.with_energy:
            power_spec = sp_amp / self.fn
            energy = torch.log10(power_spec.sum(axis=2)+
                                 torch.finfo(torch.float32).eps)
            lfcc[:, :, 0] = energy

        # Add delta coefficients
        if self.with_delta:
            lfcc_delta = delta(lfcc)
            lfcc_delta_delta = delta(lfcc_delta)
            lfcc_output = torch.cat((lfcc, lfcc_delta, lfcc_delta_delta), 2)
        else:
            lfcc_output = lfcc

        # done
        return lfcc_output


# ============================================================================ project/baseline_LA/model.py
class Model(torch_nn.Module):
    """ Model definition (phần mạng của baseline_LA/model.py; [port] bỏ protocol/fileinfo/Loss)
    """
    def __init__(self, in_dim=1, out_dim=1):
        super(Model, self).__init__()

        # mean std of input and output (khung NII yêu cầu, không dùng; giữ để khớp state_dict)
        self.input_mean = torch_nn.Parameter(torch.zeros([in_dim]), requires_grad=False)
        self.input_std = torch_nn.Parameter(torch.ones([in_dim]), requires_grad=False)
        self.output_mean = torch_nn.Parameter(torch.zeros([out_dim]), requires_grad=False)
        self.output_std = torch_nn.Parameter(torch.ones([out_dim]), requires_grad=False)

        # Working sampling rate
        self.m_target_sr = 16000

        # frame shift (number of waveform points)
        self.frame_hops = [160]
        # frame length
        self.frame_lens = [320]
        # FFT length
        self.fft_n = [1024]

        # LFCC dim (base component)
        self.lfcc_dim = [20]
        self.lfcc_with_delta = True
        # only uses [0, 0.5 * Nyquist_freq range for LFCC]
        self.lfcc_max_freq = 0.5

        # number of frames to be kept for each trial
        # no truncation
        self.v_truncate_lens = [None for x in self.frame_hops]

        # number of sub-models (by default, a single model)
        self.v_submodels = len(self.frame_lens)

        # dimension of embedding vectors
        # here, the embedding is just the activation before sigmoid()
        self.v_emd_dim = 1

        self.m_transform = []
        self.m_before_pooling = []
        self.m_output_act = []
        self.m_frontend = []

        for idx, (trunc_len, fft_n, lfcc_dim) in enumerate(zip(
                self.v_truncate_lens, self.fft_n, self.lfcc_dim)):

            fft_n_bins = fft_n // 2 + 1
            if self.lfcc_with_delta:
                lfcc_dim = lfcc_dim * 3

            self.m_transform.append(
                torch_nn.Sequential(
                    torch_nn.Conv2d(1, 64, [5, 5], 1, padding=[2, 2]),
                    MaxFeatureMap2D(),
                    torch.nn.MaxPool2d([2, 2], [2, 2]),

                    torch_nn.Conv2d(32, 64, [1, 1], 1, padding=[0, 0]),
                    MaxFeatureMap2D(),
                    torch_nn.BatchNorm2d(32, affine=False),
                    torch_nn.Conv2d(32, 96, [3, 3], 1, padding=[1, 1]),
                    MaxFeatureMap2D(),

                    torch.nn.MaxPool2d([2, 2], [2, 2]),
                    torch_nn.BatchNorm2d(48, affine=False),

                    torch_nn.Conv2d(48, 96, [1, 1], 1, padding=[0, 0]),
                    MaxFeatureMap2D(),
                    torch_nn.BatchNorm2d(48, affine=False),
                    torch_nn.Conv2d(48, 128, [3, 3], 1, padding=[1, 1]),
                    MaxFeatureMap2D(),

                    torch.nn.MaxPool2d([2, 2], [2, 2]),

                    torch_nn.Conv2d(64, 128, [1, 1], 1, padding=[0, 0]),
                    MaxFeatureMap2D(),
                    torch_nn.BatchNorm2d(64, affine=False),
                    torch_nn.Conv2d(64, 64, [3, 3], 1, padding=[1, 1]),
                    MaxFeatureMap2D(),
                    torch_nn.BatchNorm2d(32, affine=False),

                    torch_nn.Conv2d(32, 64, [1, 1], 1, padding=[0, 0]),
                    MaxFeatureMap2D(),
                    torch_nn.BatchNorm2d(32, affine=False),
                    torch_nn.Conv2d(32, 64, [3, 3], 1, padding=[1, 1]),
                    MaxFeatureMap2D(),
                    torch_nn.MaxPool2d([2, 2], [2, 2]),

                    torch_nn.Dropout(0.7)
                )
            )

            self.m_before_pooling.append(
                torch_nn.Sequential(
                    BLSTMLayer((lfcc_dim//16) * 32, (lfcc_dim//16) * 32),
                    BLSTMLayer((lfcc_dim//16) * 32, (lfcc_dim//16) * 32)
                )
            )

            self.m_output_act.append(
                torch_nn.Linear((lfcc_dim // 16) * 32, self.v_emd_dim)
            )

            self.m_frontend.append(
                LFCC(self.frame_lens[idx],
                     self.frame_hops[idx],
                     self.fft_n[idx],
                     self.m_target_sr,
                     self.lfcc_dim[idx],
                     with_energy=True,
                     max_freq = self.lfcc_max_freq)
            )

        self.m_frontend = torch_nn.ModuleList(self.m_frontend)
        self.m_transform = torch_nn.ModuleList(self.m_transform)
        self.m_output_act = torch_nn.ModuleList(self.m_output_act)
        self.m_before_pooling = torch_nn.ModuleList(self.m_before_pooling)

    def _front_end(self, wav, idx, trunc_len, datalength):
        """ waveform -> x_sp_amp: front-end featues, (batch, frame_num, frame_feat_dim)
        """
        with torch.no_grad():
            x_sp_amp = self.m_frontend[idx](wav.squeeze(-1))

        # return
        return x_sp_amp

    def _compute_embedding(self, x, datalength):
        """ x (batchsize, length[, 1]) -> output (batchsize * number_filter, output_dim)
        """
        batch_size = x.shape[0]

        # buffer to store output scores from sub-models
        output_emb = torch.zeros([batch_size * self.v_submodels,
                                  self.v_emd_dim],
                                  device=x.device, dtype=x.dtype)

        # compute scores for each sub-models
        for idx, (fs, fl, fn, trunc_len, m_trans, m_be_pool, m_output) in \
            enumerate(
                zip(self.frame_hops, self.frame_lens, self.fft_n,
                    self.v_truncate_lens, self.m_transform,
                    self.m_before_pooling, self.m_output_act)):

            # extract front-end feature
            x_sp_amp = self._front_end(x, idx, trunc_len, datalength)

            #  1. unsqueeze to (batch, 1, frame_length, fft_bin)
            #  2. compute hidden features
            hidden_features = m_trans(x_sp_amp.unsqueeze(1))

            #  3. (batch, channel, frame//N, feat_dim//N) ->
            #     (batch, frame//N, channel * feat_dim//N)
            hidden_features = hidden_features.permute(0, 2, 1, 3).contiguous()
            frame_num = hidden_features.shape[1]
            hidden_features = hidden_features.view(batch_size, frame_num, -1)

            #  4. pass through LSTM then summing
            hidden_features_lstm = m_be_pool(hidden_features)

            #  5. pass through the output layer
            tmp_emb = m_output((hidden_features_lstm + hidden_features).mean(1))

            output_emb[idx * batch_size : (idx+1) * batch_size] = tmp_emb

        return output_emb

    def forward(self, x):
        """[port] trả embedding z (batch,) = _compute_score(..., inference=True) của bản gốc."""
        return self._compute_embedding(x, None).squeeze(1)


# ============================================================================ wrapper giao diện chung
class LFCCLCNN(torch_nn.Module):
    """LFCC-LCNN (baseline ASVspoof 2021 LA) theo giao diện chung.

    Nhãn quy ước: 1 = thật, 0 = giả (bản gốc cũng vậy: bonafide -> 1).
      logits(x)  = [0, z]  (cột 0 = giả, cột 1 = thật); softmax -> sigmoid(z) như bản gốc
      forward(x) = logits[:, 1] - logits[:, 0] = z   (điểm cao = thật; = điểm suy luận gốc)
    """

    EXPECTED_PARAMS = 275253  # gồm 5.524 tham số cố định (lfcc_fb, DCT, mean/std); 269.729 tham số học

    def __init__(self):
        super().__init__()
        self.model = Model()

    def logits(self, x: Tensor) -> Tensor:
        z = self.model(x).unsqueeze(1)
        return torch.cat([torch.zeros_like(z), z], dim=1)

    def forward(self, x: Tensor) -> Tensor:
        out = self.logits(x)
        return out[:, 1] - out[:, 0]

    def load_pretrained(self, path: str) -> None:
        """Nạp checkpoint gốc (trained_network.pt trong pre_trained_LA_LFCC-LCNN.zip), strict=True."""
        sd = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("state_dict", "model"):
            if isinstance(sd, dict) and isinstance(sd.get(key), dict):
                sd = sd[key]
        sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
        # input_mean/std, output_mean/std: khung NII tạo theo in_dim/out_dim của dữ liệu -> lấy shape từ checkpoint
        for k in ("input_mean", "input_std", "output_mean", "output_std"):
            if k in sd:
                setattr(self.model, k, torch_nn.Parameter(sd[k].clone().float(), requires_grad=False))
        self.model.load_state_dict(sd, strict=True)
