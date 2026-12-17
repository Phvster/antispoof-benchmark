# CONVENTIONS.md — tóm tắt quy ước chung (bản trong repo)

Nguồn chính thức: https://claude.ai/artifact/WLWq2e6Ymw3TL58PBT445X
Nếu file này khác tài liệu đó → tài liệu thắng; cập nhật lại file này.

## Còn chờ duyệt trong tài liệu
- T3: chi tiết fine-tune (A đề xuất 17/12/2026, đã code ở `a/vsasv-train`, **cần B đồng ý + cập nhật vào tài liệu**) — xem mục VSASV.

## Phân công
- A: LFCC-LCNN, LiteAntiSpoofNet, AASIST-L — đo độ trễ & kích thước .tflite trên Android.
- B: RawNet2, AASIST, XLS-R + AASIST — script chấm chung, điểm XLS-R làm nhãn mềm cho A distill.

## Dữ liệu
| Bộ | Train | Dev | Test |
|---|---|---|---|
| ASVspoof 2019 LA | train chính thức | dev chính thức | eval chính thức (71.237 file) |
| VSASV bản HF 2024 (revision 92de668) | pool train (40 thật / 200 mỗi loại giả mỗi người nói) | 10% người nói còn lại, theo nhóm | 20% người nói, theo nhóm |
| In-the-Wild | – | – | toàn bộ (chỉ thử tổng quát) |
| LiveKit tự thu | tùy thí nghiệm | tách theo người nói | tách theo người nói |

- VSASV bản HF 2024 (B duyệt 09/12/2026, `protocols/convert_vsasv.py`, `tools/decode_vsasv.py`):
  - Không có test chính thức. Người nói chia 3 nhóm: G1 = thật + VC + AP (144), G2 = thật + replay (19), G3 = chỉ thật (978).
    Mỗi nhóm, seed 42, xếp theo số câu: test 1/khối 5, dev 1/khối 10 số còn lại. Danh sách: `protocols/vsasv_speakers.csv`.
  - attack_id: `vc` / `ap` / `replay`. Không có TTS.
  - VC 40 kHz → 16 kHz `resample_poly(2, 5)`; mọi loại làm tròn `round(x·32768)`, cắt, lưu `.npy` int16.
  - Pool train: tối đa 40 câu thật + 200 câu mỗi loại giả / người nói, chọn ngẫu nhiên seed 42 (45.920 câu). Dev / test đủ.
  - Mỗi epoch rút 25.380 câu từ pool bằng `default_rng([seed, epoch])`, giữ tỉ lệ thật : giả (cần sampler trong `common/`).
  - Trọng số loss theo tỉ lệ lớp của tập train (≈ `[0.5, 0.5]` với pool), áp cho mọi model.
  - Tập chấm phụ `vsasvtestmatched` = người nói G1 + G2 trong test, lọc từ điểm `vsasvtest`. EER cao hơn hẳn → học vẹt nguồn thu.
  - Thứ tự khi thiếu thời gian: T1 → T3 → T2; T2 không đủ 3 seed thì ghi số seed.
  - T1 = chấm `best.pt` 2019 LA trên `vsasvdev` / `vsasvtest` (train `la19`); T2 = train từ đầu trên pool (train `vsasv`);
    T3 = fine-tune `best.pt` 2019 LA trên pool (train `la19-vsasv`; đề xuất A: **cùng model, seed, augment**). Notebook `kaggle/vsasv.ipynb`.
  - T3 (đề xuất A 17/12/2026, chờ B): `common.train --init_from <best.pt 2019 LA>` chỉ nạp trọng số; optimizer, lịch lr,
    epoch, early stopping mới, **giữ nguyên công thức trong `models/<model>/config.yaml`** (không thêm siêu tham số
    fine-tune). Train như T2 (`--epoch_size 25380 --class_weights train_ratio`, chọn theo dev EER `vsasvdev`, patience 10).
    md5 checkpoint nguồn ghi ở mục `init_from` của config.
  - Augment khi train VSASV (đề xuất A, chờ B): A0 / A1 như 2019 LA; A1b cần kho Opus làm từ `vsasv_trainpool.csv` (không dùng kho 2019 LA).
- Tập chấm Opus (từ 2019 LA eval, `tools/make_opus_eval.py`, cùng protocol eval, seed cố định `[3, cond, md5(file_id)]`):
  `la19evalopus16` = chỉ nén Opus 16 kbps; `la19evalnoiseopus16` = MUSAN **heldout** SNR đều 5–20 dB → Opus 16 kbps
  (đường đi thật: nhiễu rồi mới nén). Không RawBoost. md5 `manifest.csv` ghi ở `protocols/README.md`. Dùng để so A0 / A1 / A1b.

- Nhãn (chốt 26/11/2026): `1 = thật (bona fide)`, `0 = giả (spoof)`. **Điểm càng cao càng THẬT.** Giống code chính thức ASVspoof/AASIST/RawNet2/SSL_Anti-spoofing nên không đổi dấu. Chỉ khi đưa lên Android mới đổi thành `p_fake`.
- Protocol: cột `file_id, speaker_id, label, attack_id, subset`; ghi md5 từng file protocol vào bảng kết quả.
- Không dùng test để chọn epoch, ngưỡng hay siêu tham số.

## Tiền xử lý
- 16 kHz, mono, PCM 16-bit chia 32768 về [-1, 1]; dùng chung `load_audio()`.
- Độ dài: **64.600 mẫu** (~4,04 s, đúng nb_samp của code AASIST) — đã chốt. Dùng hằng số `NB_SAMP` trong `common/audio.py`, không viết số cứng ở nơi khác.
- Train: cắt ngẫu nhiên, lặp nếu ngắn; rng theo từng mẫu `default_rng([seed, epoch, idx])` (không phụ thuộc num_workers, máy, resume). Chấm chế độ cửa sổ: đoạn đầu, lặp nếu ngắn. Chấm chế độ cả file: toàn bộ.
- Thêm một lần chấm sau khi cắt im lặng bằng Silero VAD ngưỡng 0.5.
- Đặc trưng (LFCC, log-mel…) tính BÊN TRONG model; đầu vào luôn là waveform.

## Huấn luyện
- 3 seed: **0, 1, 2**; báo mean ± std và seed tốt nhất.
- Chọn checkpoint theo **dev EER** (tính ở chế độ cửa sổ). Tối đa 100 epoch, dừng sớm sau 10 epoch dev EER không giảm.
- Weighted CE như code AASIST: 0,1 cho giả (nhãn 0), 0,9 cho thật (nhãn 1, lớp ít) → tensor `[0.1, 0.9]`.
- Augmentation: A0 = không; A1 = RawBoost (cấu hình 3) + Opus 8–32 kbps + MUSAN SNR 5–20 dB; A1b = A1 với Opus từ kho
  làm sẵn (xem dưới). Báo riêng.
  Chi tiết A1 (A và B chốt 03/12/2026, code ở `common/augment.py` — **cần cập nhật vào tài liệu**):
  - Chỉ áp cho train, SAU khi cắt 64.600 mẫu; rng riêng `default_rng([seed, epoch, idx, 1])` → A1 cắt đúng đoạn như A0.
  - Mỗi loại p = 0,5, độc lập; thứ tự RawBoost → MUSAN → Opus. Vượt [-1, 1] thì thu nhỏ cả tín hiệu, không cắt đỉnh.
  - RawBoost 3 = `SSI_additive_noise`, mặc định SSL_Anti-spoofing: SNR 10–40 dB, 5 dải, 20–8000 Hz, băng thông 100–1000 Hz, hệ số 10–100, gain 0.
  - MUSAN: chỉ noise + music (bỏ speech vì lý do nhãn). Chia 80 % train / 20 % heldout theo hash, danh sách ở `protocols/musan_split.csv` (+ md5).
    Tiếng người nói nền: để sau, chỉ thử riêng trên một tập CHẤM, không dùng để train.
  - Opus: bitrate danh định đều 8–32 kbps, nén + giải nén trong bộ nhớ qua `soundfile` (libsndfile ≥ 1.1, OGG/Opus).
  - Train A1 từ đầu, giống A0 (XLS-R: từ XLS-R gốc của Meta, không từ checkpoint của tác giả bài báo).
- A1b (A và B chốt 04/12/2026, code ở `common/augment.py` — **cần cập nhật vào tài liệu**): A1 với nhánh Opus lấy từ
  kho làm sẵn, vì nén Opus trên CPU Kaggle ~170 ms/mẫu khiến GPU chờ dữ liệu ~92 % thời gian. A1 giữ nguyên để so.
  - Giữ đúng thứ tự **nhiễu → Opus** như A1 và mọi tham số A1 (p = 0,5; RawBoost 3; MUSAN noise + music SNR 5–20 dB,
    phần train; Opus đều 8–32 kbps, liên tục, không rời rạc).
  - Kho (`tools/build_opus_bank.py`, CPU offline, **chỉ từ tập train**): mỗi file train có K biến thể (K = 8, đặt ở
    `AUG_CONFIGS["A1b"]["bank"]["K"]`). Biến thể k = chuỗi A1 trên cả file, cờ RawBoost / MUSAN rút p = 0,5, rồi luôn
    nén Opus; rng `default_rng([2, k, md5(file_id)])`. Index có `variant_id` → thêm biến thể sau không phải làm lại.
  - Khi train: rút cờ [RawBoost, MUSAN, Opus] bằng `default_rng([seed, epoch, idx, 1])` như A1. Cờ Opus bật → chọn
    đều 1 trong K biến thể, cắt bằng rng cắt của A0 (Opus giữ nguyên độ dài, không trễ mẫu → cùng vị trí cắt).
    Cờ Opus tắt → cắt như A0 rồi RawBoost / MUSAN trực tiếp, giống hệt A1.
  - **Khác A1:** (a) nửa có Opus: cờ RawBoost / MUSAN và tham số do kho quyết định, không rút lại mỗi epoch;
    (b) chỉ K biến thể Opus mỗi file; (c) nửa có Opus: SNR RawBoost / MUSAN và thu nhỏ biên độ (peak_guard) tính trên cả
    file trước khi cắt (A1 cắt trước rồi mới augment); (d) 3 seed dùng chung một kho.
  - Ghi vào config chạy: K, md5 index kho (`augment.bank.index_md5`), md5 protocol train và md5 index MUSAN của kho.
  - So A1b với A1 trên tập chấm có nhiễu + Opus (không chỉ dev sạch). Lần chạy thử RawNet2 A1 (9 epoch, paused)
    giữ nguyên làm mốc, không resume bằng A1b.
- Ghi: phiên bản PyTorch, GPU, batch size, lr, thời gian train.
- Optimizer / lịch lr / batch: theo công thức gốc của từng model, đặt trong `models/<tên>/config.yaml`.
  LFCC-LCNN (A, 10/12/2026 — **cần cập nhật vào tài liệu**): port baseline ASVspoof 2021 LA (commit `9b33f5e`), kiến trúc
  nguyên văn; mạng ra 1 số z → `logits = [0, z]`, điểm = z (cao = thật), nên CE `[0.1, 0.9]` = BCE có trọng số. Adam lr 3e-4,
  batch 64, lr x0,5 mỗi 10 epoch (scheduler `step` trong `common/train.py`), như `00_train.sh`. Khác công thức gốc do quy ước
  chung: input 64.600 mẫu, CE có trọng số, chọn theo dev EER + patience 10 (gốc: dev loss, 50), dev ở `eval()`, train từ đầu
  (gốc fine-tune từ checkpoint 2019).

## Đánh giá
- File điểm: `scores/<mode>/<model>_<train>_<test>_<aug>_seed<k>.txt` với `<mode>` = `window` | `full` (đã chốt), mỗi dòng `file_id score`. Checkpoint pretrained của tác giả: `seed = pretrained`.
- Chỉ dùng script chấm chung (dựa trên evaluation của clovaai/aasist): EER ở `common/metrics.py`, chấm file điểm + min t-DCF ở `eval/score.py` (theo tài liệu; repo `Phvster/antispoof-benchmark`).
- Bắt buộc: EER toàn tập; min t-DCF (2019 LA, dùng điểm ASV của BTC); EER theo từng kiểu tấn công; FPR giọng thật tại ngưỡng EER của dev.
- Ngưỡng vận hành = điểm EER trên dev, áp nguyên sang test.
- Mỗi model đăng ký tên trong `models/__init__.py::REGISTRY`; `tests/test_models_registry.py` kiểm tra giao diện cho mọi model.
- Model: `logits(x)` cột 0 = giả, cột 1 = thật; `score = logit[:,1] - logit[:,0]` (cao = thật). AASIST/clovaai đã cùng nhãn → không đảo cột.
- Kiểm chứng pipeline bằng pretrained clovaai ở **chế độ cửa sổ**: AASIST-L ≈ EER 0,99% / min t-DCF 0,0309; AASIST ≈ 0,83% / 0,0275.

## Android (A đo cho mọi model, cùng một máy, ghi tên máy)
- Số tham số, GFLOPs / cửa sổ 4 s.
- Kích thước .tflite float32 và INT8 dynamic-range.
- Độ trễ median / cửa sổ, CPU 4 luồng, 100 lần sau 10 lần khởi động.
- EER sau TFLite trên cùng tập test.
- Ngưỡng chấp nhận: < 150 ms/cửa sổ; EER tăng ≤ 0,3 điểm % sau INT8.

## Quy trình nộp
1. Train → chọn checkpoint theo dev → xuất file điểm → chạy script chấm chung.
2. Điền một dòng vào bảng kết quả trong tài liệu, đẩy file điểm + config lên thư mục chung (thiếu file điểm = không tính).
3. Người kia chấm lại chéo từ file điểm.
4. Muốn đổi quy ước: comment vào đúng mục trong tài liệu, cả hai đồng ý rồi mới chạy lại.
