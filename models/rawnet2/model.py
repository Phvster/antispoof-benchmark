"""
RawNet2 (baseline chống giả mạo của ASVspoof 2021), tác giả gốc Hemlata Tak (EURECOM).

Port từ https://github.com/clovaai/aasist, file models/RawNet2Spoof.py,
commit a04c9863f63d44471dde8a6abcb3b082b07cd1d1 (giấy phép MIT, xem tests/reference/LICENSE_AASIST).
Bài báo: Tak et al., "End-to-end anti-spoofing with RawNet2", ICASSP 2021 (arXiv 2011.01108).

Kiến trúc giữ NGUYÊN VĂN. Khác bản gốc đúng hai chỗ, đều không đổi output
(tests/test_rawnet2.py so khớp với bản gốc ở tests/reference/rawnet2_clovaai.py):
- SincConv: bản gốc tính lại bộ lọc band_pass bằng vòng lặp numpy MỖI LẦN forward,
  dù bộ lọc không bao giờ thay đổi (không phải tham số học). Ở đây tính MỘT LẦN trong
  __init__ và lưu bằng register_buffer(persistent=False): tự theo .to(device), không vào
  state_dict (nên state_dict giống hệt bản gốc), forward nhanh hơn nhiều.
- Model.__init__: bản gốc sửa thẳng vào d_args["filts"][2][0] của config truyền vào;
  ở đây deepcopy trước để không làm hỏng config của người gọi.
Các dòng đã sửa có chú thích "[port]". Wrapper RawNet2 theo giao diện chung ở cuối file.

Hai điều GIỮ NGUYÊN dù trông lạ (để kết quả so được với bài báo):
- Residual_block.forward: bản gốc tính bn1 + lrelu ra `out` nhưng rồi `out = self.conv1(x)`
  dùng lại x, nên bn1/lrelu không có tác dụng (bn1 vẫn có tham số, vẫn được đếm).
- Lớp cuối trả log-softmax thay vì logits thô. CrossEntropyLoss áp log_softmax thêm lần nữa,
  nhưng log_softmax(log_softmax(z)) == log_softmax(z), nên loss giống hệt clovaai. Điểm
  forward = out[:,1] - out[:,0] = log p(thật) - log p(giả).
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class SincConv(nn.Module):
    @staticmethod
    def to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    @staticmethod
    def to_hz(mel):
        return 700 * (10**(mel / 2595) - 1)

    def __init__(
        self,
        out_channels,
        kernel_size,
        in_channels=1,
        sample_rate=16000,
        stride=1,
        padding=0,
        dilation=1,
        bias=False,
        groups=1,
    ):
        super().__init__()

        if in_channels != 1:

            msg = (
                "SincConv only support one input channel (here, in_channels = {%i})"
                % (in_channels))
            raise ValueError(msg)

        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate

        # Forcing the filters to be odd (i.e, perfectly symmetrics)
        if kernel_size % 2 == 0:
            self.kernel_size = self.kernel_size + 1

        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        if bias:
            raise ValueError("SincConv does not support bias.")
        if groups > 1:
            raise ValueError("SincConv does not support groups.")

        # initialize filterbanks using Mel scale
        NFFT = 512
        f = int(self.sample_rate / 2) * np.linspace(0, 1, int(NFFT / 2) + 1)
        fmel = self.to_mel(f)  # Hz to mel conversion
        fmelmax = np.max(fmel)
        fmelmin = np.min(fmel)
        filbandwidthsmel = np.linspace(fmelmin, fmelmax, self.out_channels + 1)
        filbandwidthsf = self.to_hz(filbandwidthsmel)  # Mel to Hz conversion
        self.mel = filbandwidthsf
        self.hsupp = torch.arange(-(self.kernel_size - 1) / 2,
                                  (self.kernel_size - 1) / 2 + 1)

        # [port] Bản gốc dựng band_pass trong forward() mỗi lần gọi. Ở đây dựng một lần,
        # cùng công thức và cùng kiểu dữ liệu, rồi lưu thành buffer không persistent.
        band_pass = torch.zeros(self.out_channels, self.kernel_size)
        for i in range(len(self.mel) - 1):
            fmin = self.mel[i]
            fmax = self.mel[i + 1]
            hHigh = (2 * fmax / self.sample_rate) * np.sinc(
                2 * fmax * self.hsupp / self.sample_rate)
            hLow = (2 * fmin / self.sample_rate) * np.sinc(
                2 * fmin * self.hsupp / self.sample_rate)
            hideal = hHigh - hLow

            band_pass[i, :] = Tensor(np.hamming(
                self.kernel_size)) * Tensor(hideal)
        self.register_buffer("band_pass", band_pass, persistent=False)  # [port]

    def forward(self, x):
        # [port] Dùng buffer đã dựng sẵn thay cho vòng lặp numpy của bản gốc.
        filters = self.band_pass.view(self.out_channels, 1, self.kernel_size)

        return F.conv1d(
            x,
            filters,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            bias=None,
            groups=1,
        )


class Residual_block(nn.Module):
    def __init__(self, nb_filts, first=False):
        super(Residual_block, self).__init__()
        self.first = first

        if not self.first:
            self.bn1 = nn.BatchNorm1d(num_features=nb_filts[0])

        self.lrelu = nn.LeakyReLU(negative_slope=0.3)

        self.conv1 = nn.Conv1d(
            in_channels=nb_filts[0],
            out_channels=nb_filts[1],
            kernel_size=3,
            padding=1,
            stride=1,
        )

        self.bn2 = nn.BatchNorm1d(num_features=nb_filts[1])
        self.conv2 = nn.Conv1d(
            in_channels=nb_filts[1],
            out_channels=nb_filts[1],
            padding=1,
            kernel_size=3,
            stride=1,
        )

        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            self.conv_downsample = nn.Conv1d(
                in_channels=nb_filts[0],
                out_channels=nb_filts[1],
                padding=0,
                kernel_size=1,
                stride=1,
            )

        else:
            self.downsample = False
        self.mp = nn.MaxPool1d(3)

    def forward(self, x):
        identity = x
        if not self.first:
            out = self.bn1(x)
            out = self.lrelu(out)
        else:
            out = x

        out = self.conv1(x)  # giữ nguyên bản gốc: dùng x, không dùng out (xem docstring)
        out = self.bn2(out)
        out = self.lrelu(out)
        out = self.conv2(out)

        if self.downsample:
            identity = self.conv_downsample(identity)

        out += identity
        out = self.mp(out)
        return out


class Model(nn.Module):
    def __init__(self, d_args):
        super().__init__()
        d_args = copy.deepcopy(d_args)  # [port] bản gốc sửa thẳng vào config người gọi truyền vào
        self.d_args = copy.deepcopy(d_args)  # bản chưa bị sửa, để test dựng lại model gốc

        self.Sinc_conv = SincConv(
            out_channels=d_args["filts"][0],
            kernel_size=d_args["first_conv"],
            in_channels=d_args["in_channels"],
        )

        self.first_bn = nn.BatchNorm1d(num_features=d_args["filts"][0])
        self.selu = nn.SELU(inplace=True)
        self.block0 = nn.Sequential(
            Residual_block(nb_filts=d_args["filts"][1], first=True))
        self.block1 = nn.Sequential(
            Residual_block(nb_filts=d_args["filts"][1]))
        self.block2 = nn.Sequential(
            Residual_block(nb_filts=d_args["filts"][2]))
        d_args["filts"][2][0] = d_args["filts"][2][1]
        self.block3 = nn.Sequential(
            Residual_block(nb_filts=d_args["filts"][2]))
        self.block4 = nn.Sequential(
            Residual_block(nb_filts=d_args["filts"][2]))
        self.block5 = nn.Sequential(
            Residual_block(nb_filts=d_args["filts"][2]))
        self.avgpool = nn.AdaptiveAvgPool1d(1)

        self.fc_attention0 = self._make_attention_fc(
            in_features=d_args["filts"][1][-1],
            l_out_features=d_args["filts"][1][-1])
        self.fc_attention1 = self._make_attention_fc(
            in_features=d_args["filts"][1][-1],
            l_out_features=d_args["filts"][1][-1])
        self.fc_attention2 = self._make_attention_fc(
            in_features=d_args["filts"][2][-1],
            l_out_features=d_args["filts"][2][-1])
        self.fc_attention3 = self._make_attention_fc(
            in_features=d_args["filts"][2][-1],
            l_out_features=d_args["filts"][2][-1])
        self.fc_attention4 = self._make_attention_fc(
            in_features=d_args["filts"][2][-1],
            l_out_features=d_args["filts"][2][-1])
        self.fc_attention5 = self._make_attention_fc(
            in_features=d_args["filts"][2][-1],
            l_out_features=d_args["filts"][2][-1])

        self.bn_before_gru = nn.BatchNorm1d(
            num_features=d_args["filts"][2][-1])
        self.gru = nn.GRU(
            input_size=d_args["filts"][2][-1],
            hidden_size=d_args["gru_node"],
            num_layers=d_args["nb_gru_layer"],
            batch_first=True,
        )

        self.fc1_gru = nn.Linear(in_features=d_args["gru_node"],
                                 out_features=d_args["nb_fc_node"])

        self.fc2_gru = nn.Linear(
            in_features=d_args["nb_fc_node"],
            out_features=d_args["nb_classes"],
            bias=True,
        )

        self.sig = nn.Sigmoid()
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, x, Freq_aug=None):

        nb_samp = x.shape[0]
        len_seq = x.shape[1]
        x = x.view(nb_samp, 1, len_seq)

        x = self.Sinc_conv(x)
        x = F.max_pool1d(torch.abs(x), 3)
        x = self.first_bn(x)
        x = self.selu(x)

        x0 = self.block0(x)
        y0 = self.avgpool(x0).view(x0.size(0),
                                   -1)  # torch.Size([batch, filter])
        y0 = self.fc_attention0(y0)
        y0 = self.sig(y0).view(y0.size(0), y0.size(1),
                               -1)  # torch.Size([batch, filter, 1])
        x = x0 * y0 + y0  # (batch, filter, time) x (batch, filter, 1)

        x1 = self.block1(x)
        y1 = self.avgpool(x1).view(x1.size(0),
                                   -1)  # torch.Size([batch, filter])
        y1 = self.fc_attention1(y1)
        y1 = self.sig(y1).view(y1.size(0), y1.size(1),
                               -1)  # torch.Size([batch, filter, 1])
        x = x1 * y1 + y1  # (batch, filter, time) x (batch, filter, 1)

        x2 = self.block2(x)
        y2 = self.avgpool(x2).view(x2.size(0),
                                   -1)  # torch.Size([batch, filter])
        y2 = self.fc_attention2(y2)
        y2 = self.sig(y2).view(y2.size(0), y2.size(1),
                               -1)  # torch.Size([batch, filter, 1])
        x = x2 * y2 + y2  # (batch, filter, time) x (batch, filter, 1)

        x3 = self.block3(x)
        y3 = self.avgpool(x3).view(x3.size(0),
                                   -1)  # torch.Size([batch, filter])
        y3 = self.fc_attention3(y3)
        y3 = self.sig(y3).view(y3.size(0), y3.size(1),
                               -1)  # torch.Size([batch, filter, 1])
        x = x3 * y3 + y3  # (batch, filter, time) x (batch, filter, 1)

        x4 = self.block4(x)
        y4 = self.avgpool(x4).view(x4.size(0),
                                   -1)  # torch.Size([batch, filter])
        y4 = self.fc_attention4(y4)
        y4 = self.sig(y4).view(y4.size(0), y4.size(1),
                               -1)  # torch.Size([batch, filter, 1])
        x = x4 * y4 + y4  # (batch, filter, time) x (batch, filter, 1)

        x5 = self.block5(x)
        y5 = self.avgpool(x5).view(x5.size(0),
                                   -1)  # torch.Size([batch, filter])
        y5 = self.fc_attention5(y5)
        y5 = self.sig(y5).view(y5.size(0), y5.size(1),
                               -1)  # torch.Size([batch, filter, 1])
        x = x5 * y5 + y5  # (batch, filter, time) x (batch, filter, 1)

        x = self.bn_before_gru(x)
        x = self.selu(x)
        x = x.permute(0, 2, 1)  # (batch, filt, time) >> (batch, time, filt)
        self.gru.flatten_parameters()
        x, _ = self.gru(x)
        x = x[:, -1, :]
        last_hidden = self.fc1_gru(x)
        x = self.fc2_gru(last_hidden)
        output = self.logsoftmax(x)

        return last_hidden, output

    def _make_attention_fc(self, in_features, l_out_features):

        l_fc = []

        l_fc.append(
            nn.Linear(in_features=in_features, out_features=l_out_features))

        return nn.Sequential(*l_fc)


class RawNet2(nn.Module):
    """RawNet2 (clovaai/aasist RawNet2Spoof) theo giao diện chung.

    Nhãn quy ước (chốt 26/11/2026) giống clovaai: 1 = thật, 0 = giả -> KHÔNG đảo cột.
      logits(x)  = output gốc [B, 2] (log-softmax; cột 0 = giả, cột 1 = thật)
      forward(x) = logits[:, 1] - logits[:, 0]  (điểm cao = thật)
    Hyperparam mặc định = config/RawNet2_baseline.conf gốc (xem models/rawnet2/config.yaml).
    Không có checkpoint pretrained chính thức trong clovaai -> train từ đầu.
    """

    def __init__(self, first_conv=1024, in_channels=1,
                 filts=(20, (20, 20), (20, 128), (128, 128)),
                 blocks=(2, 4), nb_fc_node=1024, gru_node=1024, nb_gru_layer=3):
        super().__init__()
        from common.audio import NB_SAMP  # không viết số cứng ngoài common/audio.py
        d_args = {"nb_samp": NB_SAMP, "first_conv": first_conv, "in_channels": in_channels,
                  "filts": [filts[0]] + [list(f) for f in filts[1:]],
                  "blocks": list(blocks),  # có trong .conf gốc nhưng Model không dùng
                  "nb_fc_node": nb_fc_node, "gru_node": gru_node,
                  "nb_gru_layer": nb_gru_layer, "nb_classes": 2}
        self.model = Model(d_args)

    def logits(self, x: Tensor) -> Tensor:
        _, out = self.model(x)
        return out

    def forward(self, x: Tensor) -> Tensor:
        out = self.logits(x)
        return out[:, 1] - out[:, 0]

    def load_pretrained(self, path: str) -> None:
        """Nạp checkpoint dạng gốc clovaai (state_dict của Model), strict=True."""
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and isinstance(sd.get("model"), dict):
            sd = sd["model"]
        sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
        self.model.load_state_dict(sd, strict=True)
