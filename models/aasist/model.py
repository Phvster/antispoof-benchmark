"""
AASIST (bản đầy đủ), tác giả gốc Jee-weon Jung et al. (NAVER Corp.).

Dùng lại NGUYÊN kiến trúc đã port của A ở models/aasist_l/model.py (bản port clovaai/aasist
models/AASIST.py, commit a04c9863f63d44471dde8a6abcb3b082b07cd1d1, MIT). AASIST và AASIST-L
là CÙNG một lớp Model, chỉ khác kích thước trong config (clovaai config/AASIST.conf so với
config/AASIST-L.conf). Vì vậy ở đây chỉ đổi giá trị mặc định, KHÔNG chép lại hay sửa code của A.

Bài báo: Jung et al., "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph
Attention Networks", ICASSP 2022 (arXiv 2110.01200).

Giao diện chung (kế thừa từ AASISTL, nhãn 1 = thật, 0 = giả, không đảo cột):
  logits(x)  = output gốc [B, 2] (cột 0 = giả, cột 1 = thật)
  forward(x) = logits[:, 1] - logits[:, 0]  (điểm cao = thật)
  load_pretrained(path) nạp models/weights/AASIST.pth gốc, strict.
"""
from models.aasist_l.model import AASISTL


class AASIST(AASISTL):
    """AASIST đầy đủ: mặc định = config/AASIST.conf gốc (commit a04c986). 297.866 tham số."""

    EXPECTED_PARAMS = 297866

    def __init__(self, first_conv=128,
                 filts=(70, (1, 32), (32, 32), (32, 64), (64, 64)),
                 gat_dims=(64, 32), pool_ratios=(0.5, 0.7, 0.5, 0.5),
                 temperatures=(2.0, 2.0, 100.0, 100.0), freq_aug=False):
        super().__init__(first_conv=first_conv, filts=filts, gat_dims=gat_dims,
                         pool_ratios=pool_ratios, temperatures=temperatures, freq_aug=freq_aug)
