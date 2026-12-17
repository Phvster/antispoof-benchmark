# kaggle/ — chạy AASIST-L, LFCC-LCNN trên Kaggle

| Notebook | Accelerator | Việc |
|---|---|---|
| `prepare_npy.ipynb` | None (CPU) | một lần: protocol chung + giải mã FLAC → `.npy` → tạo Dataset |
| `aasist_l.ipynb` | **GPU T4 ×2** | hàng đợi (model, seed) cho AASIST-L + LFCC-LCNN: chấm pretrained, train 2 việc song song, resume, xuất file điểm |
| `prepare_musan.ipynb` | None (CPU) | một lần, chỉ cho A1: MUSAN noise + music → kho `.npy` → tạo Dataset |
| `build_opus_bank.ipynb` | None (CPU) | cho A1b: kho Opus làm sẵn từ tập train; 2 tập chấm Opus từ 2019 LA eval |
| `inspect_vsasv.ipynb` | None (CPU) | VSASV bản HF 2024: khảo sát cấu trúc (chỉ đọc) → `meta_all.csv.gz` |
| `prepare_vsasv.ipynb` | None (CPU) | VSASV bản HF 2024: protocol chung + `.npy` int16 trong tar (2 lần: `devtest`, `train`) |
| `vsasv.ipynb` | **GPU T4 ×2** | VSASV: hàng đợi (model, seed, augment, T1/T2/T3) cho mọi model — chấm checkpoint 2019 LA, fine-tune, train từ đầu |

Cả hai cần **Internet: bật**. Chạy bằng **Save Version → Save & Run All (Commit)**. Không chạy tay từng cell,
vì phiên tương tác bị ngắt khi đóng tab.

## 0. Repo private: token chỉ đọc

1. Trên GitHub, tạo **fine-grained token**:
   - Repository access: *Only select repositories* → `Phvster/antispoof-benchmark`;
   - Permissions: **Contents: Read-only** (không cần quyền nào khác).
2. Trên Kaggle, trong notebook: **Add-ons → Secrets → Add secret**, tên `GITHUB_TOKEN`, rồi bật secret đó cho notebook.
3. Notebook đọc token qua `UserSecretsClient` lúc clone. Token không bao giờ được in ra hay ghi vào notebook:
   - repo clone vào `/tmp`, nằm ngoài `/kaggle/working`, nên không lọt vào output version;
   - sau khi clone, remote được đặt lại thành URL không có token.

Mỗi notebook có `REPO_REF` = **hash commit đã push**, không dùng tên nhánh, để mọi seed và mọi version chạy cùng
một code. `env.json` của mỗi run ghi lại `git_commit`.

## 1. Chuẩn bị một lần: dataset `.npy` (`prepare_npy.ipynb`)

Kaggle chỉ có 4 nhân CPU yếu nên đọc FLAC chậm. Vì vậy giải mã sẵn sang `.npy` int16 **một lần**.
`load_audio()` đọc `.npy` cho kết quả **giống hệt** FLAC. Test `test_flac_vs_npy_identical` kiểm tra điều này, và notebook cũng
so lại một file mỗi tập.

1. Input: dataset ASVspoof 2019 LA gốc. Cell 0: sửa `LA` cho đúng đường dẫn của dataset.
2. Save & Run All. Output khoảng 13 GB (giới hạn 20 GB):
   ```
   protocols/asvspoof2019_la_{train,dev,eval}.csv
   train/<file_id>.npy   dev/<file_id>.npy   eval/<file_id>.npy
   asv_scores/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt     # cho min t-DCF
   ```
3. Ghi md5 protocol mà Cell 2 in ra vào `protocols/README.md`.
4. **New Dataset** từ output của version này. Tên dataset là tham số `NPY_DATASET` trong `aasist_l.ipynb`.

## 2. Chạy thử lần đầu (`TRIAL_RUN = True`, mặc định)

`TRIAL_RUN = True` đặt `--max_minutes 10` và `--stop_after_epochs 2`: mỗi phiên chạy tối đa 2 epoch rồi dừng ở trạng thái `paused`.
Cờ này không đổi `MAX_EPOCHS`, nên lịch learning rate và kết quả giống hệt chạy liền.

**Chép dữ liệu sang ổ local (`COPY_TO_LOCAL = True`, mặc định).** Lần chạy thử đầu đọc thẳng từ `/kaggle/input`
(ổ mạng) chỉ được khoảng 28–30 file/s, nên mất 55 phút/epoch. Cell 1b chép `train/` và `dev/` (khoảng 50 nghìn file) sang
`/tmp/la_npy` bằng 64 luồng, rồi in số file/s và dung lượng ổ. Dữ liệu giống hệt từng bit nên kết quả không đổi. Tập `eval/`
chỉ được chép khi cần (chấm pretrained hoặc xuất điểm).

**Chấm pretrained (`RUN_PRETRAINED_CHECK`, danh sách model).** AASIST-L đã kiểm chứng: EER = **0,992%** (commit `ca4c91d`),
chỉ thêm lại `"aasist_l"` khi đổi `load_audio`, `score_export`, `metrics` hoặc model. Mặc định `["lfcc_lcnn"]` cho lần chạy
đầu có LFCC-LCNN: Cell 2 tải `pre_trained_LA_LFCC-LCNN.zip` (asvspoof.org, kiểm md5), chấm 2019 LA eval ở chế độ **cửa sổ**
và **cả file** (bản gốc chấm cả câu). Chưa có số công bố trên 2019 LA eval cho checkpoint này, nên notebook chỉ dừng khi EER
cửa sổ > 15% (lỗi thô: đảo dấu/nhãn); hai số EER đo được ghi lại làm mốc. Xong thì đặt `RUN_PRETRAINED_CHECK = []`.

**Version 1** (Cell 0: `NPY_DATASET`, `PREV_RUN = None`):
- Nếu `RUN_PRETRAINED_CHECK` có `"aasist_l"`: Cell 2 chấm pretrained AASIST-L ở **chế độ cửa sổ**, ghi
  `scores/window/aasist_l_la19_la19eval_A0_seedpretrained.txt`. Kỳ vọng EER ≈ 0,99%; nếu nằm ngoài khoảng [0,5; 1,5]% thì notebook dừng.
  Có `"lfcc_lcnn"`: ghi `scores/{window,full}/lfcc_lcnn_la19_la19eval_A0_seedpretrained.txt` (xem trên).
- Cell 4 in tiến độ của từng seed mỗi 2 phút: số batch, mẫu/s, **% thời gian chờ dữ liệu**, thời gian còn lại.
- Cell 4/4b: **hàng đợi (model, seed, augment) theo GPU** (`JOBS`, vd `("lfcc_lcnn", 0, "A1b")`). Mỗi GPU
  (`CUDA_VISIBLE_DEVICES`) train một việc và ghi `last.pt` vào `runs/<model>_seed<k>` (A0) hoặc `runs/<model>_<aug>_seed<k>`;
  có việc A1/A1b thì phải đặt `MUSAN_DATASET` (và `OPUS_BANK_DATASET` cho A1b) — các việc A0 trong cùng phiên không bị ảnh hưởng; việc nào xong (early stop /
  finished) thì xuất điểm ngay trên GPU đó rồi nhận việc kế tiếp. Việc đã có đủ file điểm tự bỏ qua. Mỗi việc là một tiến trình
  `common.train` riêng với `models/<model>/config.yaml`, nên chạy chung hàng đợi không đổi kết quả của từng model.
- Cell 6 in số phút / epoch, tách thành train và dev, kèm thời gian chờ dữ liệu của mỗi phần, để tính quota và biết còn nghẽn ở đâu.

**Version 2**: Add Input → Your Work → output của version 1. Cell 0: `PREV_RUN = "/kaggle/input/<output v1>"`.
- Cell 3 chép `runs/` và `scores/` của version 1. `--resume auto` nạp `last.pt` rồi chạy tiếp từ đúng epoch.
- Kiểm tra: `log.csv` phải **liền mạch** (epoch 0, 1 từ v1, rồi 2, 3 từ v2, không trùng, không mất).
  Nếu v1 chỉ kịp 1 epoch (như lần chạy thử 27/11) thì v2 chạy epoch 1, 2.
- Cảnh báo "config khác `last.pt`" khi resume là **vô hại** nếu chỉ khác đường dẫn dữ liệu (`/kaggle/input/...` ↔ `/tmp/la_npy/...`).
  Khác bất kỳ thứ gì khác (batch, lr, model) thì dừng lại kiểm tra.

**Đo tốc độ GPU (`RUN_SPEED_PROBE = True`, Cell 1a).** Chạy model trên audio ngẫu nhiên đặt sẵn trên GPU 0 (không đọc ổ đĩa),
in số mẫu/s khi train (batch 24) và khi chấm (batch 24, 64), ở hai chế độ cuDNN:
`det` (deterministic, như train hiện tại) và `bench` (`cudnn.benchmark`). Chỉ đo, không đổi cách train.

Mang về các thứ sau rồi đưa cho `experiment-auditor`:
- tốc độ chép ở Cell 1b (file/s, thời gian chép);
- `log.csv` + `run_status.json` + `env.json` của cả hai version;
- số phút / epoch.

## 3. Train thật (`TRIAL_RUN = False`)

- Phiên Save & Run All tối đa 12 giờ. Notebook tính giờ từ đầu phiên: train phải xong trước phút 660 (`TRAIN_DEADLINE`),
  tức là thời gian chép dữ liệu đã được trừ vào ngân sách `--max_minutes`.
- Seed xong mà phiên còn dưới `EXPORT_MINUTES` (45 phút trước mốc `SESSION_LIMIT` = 715) thì chưa xuất điểm; version sau
  tự xuất (train tự bỏ qua). Không bắt đầu train một việc nếu còn dưới `MIN_START_MINUTES` của model đó
  (AASIST-L 45 phút; LFCC-LCNN 20 phút — chỉnh lại theo số phút/epoch thật ở Cell 6). `EXPORT_MINUTES` cũng theo model.
- `--max_minutes` chỉ chặn việc **bắt đầu** epoch mới. Epoch đang chạy dở sẽ chạy hết, nên đừng tăng quá 660.
- Resume như version 2 ở trên, **giữ nguyên `JOBS` ở mọi version**. Lặp lại tới khi Cell 5 báo mọi việc "XONG".
  Thêm model mới vào hàng đợi giữa chừng được: việc chưa có `last.pt` trong `PREV_RUN` thì train từ đầu.
- File điểm dev/eval (chế độ cửa sổ, thêm chế độ cả file nếu `EXPORT_FULL`) xuất từ `best.pt` ngay khi seed xong; Cell 5
  tóm tắt seed nào đã xong / còn thiếu điểm.

Crop train dùng `default_rng([seed, epoch, idx])`, nên kết quả không phụ thuộc `num_workers` hay việc resume.

## 3b. Augment A1 (RawBoost 3 + MUSAN + Opus)

Cấu hình đã chốt với B nằm trong `common/augment.py` (`AUG_CONFIGS["A1"]`) và `CONVENTIONS.md`. A1 là **run riêng, train từ đầu**:
thư mục `runs/<model>_A1_seed<k>`, file điểm `..._A1_seed<k>.txt`. Run A0 giữ tên cũ nên resume A0 không bị ảnh hưởng.

1. **Một lần: kho MUSAN** (`prepare_musan.ipynb`, CPU, Internet bật). Đặt `MUSAN_SRC` (dataset MUSAN có sẵn) hoặc `None` để tải
   từ OpenSLR (~11 GB). Output `musan_npy/` (~5–6 GB) → **New Dataset**.
   Lần đầu: tải `musan_split.csv` về, commit vào `protocols/` + ghi md5 vào `protocols/README.md` (PR), để B dùng đúng cách chia.
2. **Notebook train** (`rawnet2.ipynb` / `aasist_l.ipynb`), Cell 0:
   - `REPO_REF` = commit có `common/augment.py`;
   - `AUG = "A1"` (`rawnet2.ipynb`) hoặc thêm việc `(model, seed, "A1")` vào `JOBS` (`aasist_l.ipynb`),
     `MUSAN_DATASET = "/kaggle/input/datasets/<user>/<musan-npy>"`;
   - run A1 nằm ở thư mục riêng `runs/<model>_A1_seed<k>`, train từ đầu (không resume từ checkpoint A0; `common.train` báo lỗi
     nếu trộn). Trong `aasist_l.ipynb` các việc A0 và A1/A1b chạy chung một phiên, cùng `PREV_RUN`.
3. Notebook chép `musan_train.npy` sang `/tmp/musan_npy` và (khi `RUN_AUG_SPEED`) chạy `tools.aug_speed` trên 200 mẫu train:
   in bitrate Opus đo được và **ms/mẫu trên 1 nhân CPU**. Mang số này về cùng `log.csv`.

**Tốc độ (đo trên laptop, 100 đoạn dev 2019 LA thật, 1 nhân):** RawBoost 4,2 ms; MUSAN 0,5 ms; **Opus 42 ms**; cả chuỗi A1 trung bình
~24 ms/mẫu. Bitrate Opus đo được (gồm vỏ OGG): 8 → 9,5; 16 → 16,9; 24 → 23,7; 32 → 31,0 kbps.
- **AASIST-L** (~17 mẫu/s/GPU) cần ~0,4 nhân cho augment → gần như không chậm hơn A0.
- **RawNet2** (~165 mẫu/s/GPU) cần ~4 nhân cho augment, mà 2 seed chia 4 nhân → dự kiến **nghẽn CPU**, train mỗi epoch chậm
  khoảng 2 lần (cột `train_data_wait_sec` trong `log.csv` sẽ cho số thật). Vẫn vừa một phiên 12 giờ cho mỗi cặp seed.
  Chạy 1 seed/phiên không giúp: tổng CPU vẫn là 4 nhân.

## 3c. Augment A1b (A1 với Opus từ kho làm sẵn) + tập chấm Opus

Lý do: trên CPU Kaggle Opus ~170 ms/mẫu → RawNet2 A1 47 phút/epoch, GPU chờ dữ liệu 92 %. A1b giữ thứ tự nhiễu → Opus và mọi
tham số A1; nhánh có Opus (p = 0,5) lấy 1 trong K = 8 biến thể làm sẵn (giải nén ~3 ms). Khác A1 ở 4 điểm: xem `CONVENTIONS.md`.

1. **Kho** (`build_opus_bank.ipynb`, CPU, không tốn quota GPU): `MUSAN_DATASET`, `VARIANTS = "0-7"`, `RUN_BANK = True`.
   ~200k lần chạy chuỗi trên 4 vCPU, ước tính vài giờ (in ms/file từng phần). Chưa xong trong một phiên: version sau gắn output
   version trước, đặt `PREV_BANK`. Xong → output `opus_bank/` → **New Dataset**. Cell 4 in ms/mẫu A0 / A1 / A1b trên CPU Kaggle.
2. **Notebook train**: `AUG = "A1b"` (`rawnet2.ipynb`) hoặc việc `(model, seed, "A1b")` trong `JOBS` (`aasist_l.ipynb`), `MUSAN_DATASET` như A1, `OPUS_BANK_DATASET = "/kaggle/input/datasets/<user>/<opus-bank>"`.
   Run riêng `runs/<model>_A1b_seed<k>`, file điểm `..._A1b_seed<k>.txt`. Không resume từ run A1 (`common.train` báo lỗi).
3. **Thêm biến thể** (vd K = 16): `VARIANTS = "8-15"` → dataset mới; sửa `AUG_CONFIGS["A1b"]["bank"]["K"]` (đổi quy ước →
   báo B); notebook train: `OPUS_BANK_DATASET = "<kho 0-7>,<kho 8-15>"`.
4. **Tập chấm Opus** (`RUN_EVAL_SETS = True`, nên `RUN_BANK = False`, version riêng): `la19evalopus16` (chỉ Opus) và
   `la19evalnoiseopus16` (MUSAN heldout SNR 5–20 dB → Opus), FLAC 16-bit, cùng protocol eval → chấm bằng `common.score_export`
   với `--audio_dir <tập>/flac --ext .flac --test_name la19evalopus16`. Ghi md5 `manifest.csv` vào `protocols/README.md`.
   Output mỗi tập → **New Dataset** riêng.
5. **Chấm tập Opus trong `aasist_l.ipynb`**: đặt `EXTRA_TESTS = {"la19evalopus16": "<dataset>", "la19evalnoiseopus16": "<dataset>"}`
   (dataset do bước 4 tạo; lồng thư mục cấp nào cũng được). Cell 1 duyệt cả dataset, kiểm tra tập sinh từ đúng
   protocol eval và **có đủ từng file** `<file_id>.flac` (thiếu thì in cấu trúc thư mục + vd file thiếu rồi dừng ngay), in md5
   `manifest.csv`. Lỗi khi chép/chấm tập phụ chỉ ghi cảnh báo, không dừng việc train. Hàng đợi chấm `best.pt` của **mọi việc đã xong** (cửa sổ) chỉ khi
   hàng đợi train đã hết → GPU rảnh làm, việc train không chậm. Mỗi tập chép sang ổ local một lần (~10 phút). AASIST-L ~21
   phút/tập/seed, LFCC-LCNN ~3 phút. File điểm `<model>_la19_<tập>_<aug>_seed<k>.txt`; đã có thì bỏ qua, thiếu giờ thì
   version sau chấm tiếp.

## 3e. VSASV bản HF 2024 — bước 1: khảo sát (`inspect_vsasv.ipynb`, chỉ đọc)

Repo HF `hustep-lab/VSASV-Dataset`: gated, parquet ~69 GB, CC-BY-NC-4.0, bản phát hành thiếu so với bài báo. Chưa biết
cấu trúc (có test chính thức không, cột nhãn / attack / người nói, sample rate) nên **chưa viết converter**; notebook này
chỉ đọc footer + cột metadata + vài chục mẫu audio mỗi thư mục (`tools/inspect_vsasv.py`), không tải toàn bộ audio.

1. huggingface.co: đồng ý điều khoản trên trang dataset, chờ duyệt. Tạo token **Read** → Kaggle secret `HF_TOKEN`
   (bật cùng `GITHUB_TOKEN`). Token chỉ truyền vào biến môi trường của tiến trình con, không in, không ghi output.
2. `REPO_REF` = hash commit có `tools/inspect_vsasv.py`. Accelerator None, Internet bật. Thử nhanh: `MAX_PARQUET = 5`.
3. Save & Run All. Cell 3 in tóm tắt: schema, giá trị từng cột, crosstab (nhãn × attack, thư mục × nhãn...), số người nói
   chung giữa các thư mục, sample rate / độ dài mẫu, ước lượng giờ audio và dung lượng `.npy`.
4. Mang cả thư mục `vsasv_inspect/` về (`vsasv_inspect.json`, `meta_all.csv.gz`, ...). Ghi `revision_sha`: converter sẽ
   ghim đúng bản HF này. Từ kết quả mới chốt (với B): cách chia test, cột người nói, attack, giới hạn dung lượng.

## 3f. VSASV bản HF 2024 — bước 2: protocol + `.npy` (`prepare_vsasv.ipynb`)

Quy ước: tài liệu quy ước, mục "[A] Quy ước cho VSASV bản HF 2024" (B duyệt 09/12/2026); revision HF ghim
`92de668`. Secrets như bước 1 (`GITHUB_TOKEN`, `HF_TOKEN`), Accelerator None, Internet bật.

1. (Nên) thêm output của `inspect_vsasv.ipynb` làm Input để có sẵn `meta_all.csv.gz`; không có thì Cell 2 tự đọc lại
   metadata từ HF (không tải audio).
2. Cell 2 chạy `protocols.convert_vsasv`: danh sách người nói phải giống hệt `protocols/vsasv_speakers.csv` đã commit và số câu
   phải khớp bảng đã chốt, không thì dừng.
3. Chạy **2 version** (giới hạn output 20 GB), mỗi version → **New Dataset**:
   - `PART = "devtest"`: `vsasv_devtest.tar` (`dev/` 21.451 + `test/` 46.617 câu, ~13 GB);
   - `PART = "train"`: `vsasv_train.tar` (`train/` pool 45.920 câu, ~9 GB).
   Mỗi version tải lại ~69 GB parquet. Thử nhanh: `LIMIT_PARQUET = 3` (thiếu câu, không tạo dataset).
4. Mang về: md5 protocol (Cell 2), md5 manifest (Cell 4) → `protocols/README.md`; `vsasv_<PART>_stats.json`: xem dòng
   **AP** (nhiễu AP có còn sau khi làm tròn int16 không) trước khi train.
5. Dùng: `tar -xf vsasv_<PART>.tar -C /tmp/vsasv` → `--audio_dir /tmp/vsasv/{train,dev,test} --ext .npy`; train bằng
   `vsasv_trainpool.csv`, dev `vsasv_dev.csv`; chấm `vsasv_test.csv` (tên test `vsasvtest`), rồi lọc điểm theo
   `vsasv_testmatched.csv` (tên `vsasvtestmatched`, không chạy model lại).

## 3g. VSASV — chấm / train T1, T2, T3 (`vsasv.ipynb`, mọi model)

Quy ước: tài liệu quy ước, mục "[A] Quy ước cho VSASV bản HF 2024". Model bất kỳ có `models/<model>/config.yaml`
(rawnet2, aasist, aasist_l, lfcc_lcnn; xlsr_aasist khi đã gộp nhánh của B).

| T | Việc | Tên train trong file điểm | Input cần |
|---|---|---|---|
| T1 | chấm `best.pt` 2019 LA, không train (~15 phút/việc) | `la19` | dataset `devtest` + output run 2019 LA |
| T3 | fine-tune `best.pt` 2019 LA cùng (model, seed, augment) | `la19-vsasv` | + dataset `train` |
| T2 | train từ đầu trên pool | `vsasv` | dataset `devtest` + `train` |

1. Input: 2 dataset của `prepare_vsasv.ipynb` (`devtest`, `train`; dạng `.tar` hay Kaggle đã giải nén đều được, notebook
   tự tìm), output notebook train 2019 LA (có `runs/<model>[_<aug>]_seed<k>/best.pt`) cho T1 / T3, MUSAN nếu A1 / A1b.
2. Cell 0: `REPO_REF`, `VSASV_DEVTEST`, `VSASV_TRAIN`, `LA_RUNS` (nhiều thư mục: dấu phẩy; tên run khác thì dùng `LA_CKPT`),
   `JOBS = [(model, seed, aug, "T1" | "T2" | "T3"), ...]`. Cell 1 kiểm tra **trước khi dùng GPU**: md5 4 protocol
   đúng bản đã chốt (`protocols/README.md`), đủ từng file `.npy`, checkpoint 2019 LA đúng seed + augment + protocol train.
3. Train: `--epoch_size 25380 --class_weights train_ratio`, dev `vsasvdev`; T3 thêm `--init_from <best.pt 2019 LA>`
   (chỉ nạp trọng số, optimizer / lr / epoch mới). Thư mục run `runs/<model>_<T>_<aug>_seed<k>`, resume như notebook 2019 LA
   (`PREV_RUN`).
4. Chấm từ `best.pt`: `vsasvdev`, `vsasvtest` (cửa sổ; `EXPORT_FULL = True` thêm cả file), rồi `vsasvtestmatched` lọc từ
   điểm `vsasvtest` (`tools.subset_scores`). Cell 5 in EER nhanh; số chính thức: `eval/score.py` / `eval/summarize.py`.
5. A1b trên VSASV: cần kho Opus làm từ `vsasv_trainpool.csv`: `build_opus_bank.ipynb` với `SOURCE = "vsasv"`,
   `VSASV_TRAIN = <dataset vsasv-train>`, `MUSAN_DATASET` (CPU, ~82 giờ audio ≈ 3,5 lần 2019 LA). Nhanh hơn: 2 notebook
   song song `VARIANTS = "0-3"` và `"4-7"` → 2 dataset → `OPUS_BANK_DATASET = "<kho 0-3>,<kho 4-7>"`. Cell 1 chặn kho 2019 LA.

## 4. t-DCF

min t-DCF (2019 LA) cần file điểm ASV của BTC **`ASVspoof2019.LA.asv.eval.gi.trl.scores.txt`**.
`prepare_npy.ipynb` đã chép file này vào `asv_scores/` của dataset `.npy`. Chấm bằng `eval/score.py` (B phụ trách) từ các file
điểm trong `scores/`.

## 5. Sau khi chạy

- Mang `runs/aasist_l_seed*/` (gồm `log.csv`, `env.json`, `config_used.yaml`, `run_status.json`) và `scores/` về.
  Gọi `experiment-auditor` trước khi điền bảng kết quả.
- Không commit `*.pt`, `*.pth`, `*.npy` (đã có trong `.gitignore`).

## 6. Gộp 3 seed thành một dòng bảng kết quả (`eval/summarize.py`)

Khi đã có đủ file điểm dev + eval của seed 0, 1, 2 (seed 2 thường ở version khác: gom tất cả vào cùng
một thư mục `scores/window/`), chạy (local hoặc thêm một cell trên Kaggle):

```
python -m eval.summarize --scores_dir scores --mode window \
    --model rawnet2 --train la19 --test la19eval --dev_test la19dev --aug A0 \
    --protocol <NPY_DATASET>/protocols/asvspoof2019_la_eval.csv \
    --dev_protocol <NPY_DATASET>/protocols/asvspoof2019_la_dev.csv \
    --asv_scores <NPY_DATASET>/asv_scores/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt \
    --out_json results/rawnet2_la19_la19eval_A0_window.json
```

- Mỗi seed được chấm bằng nguyên `eval.score.score()`; script chỉ gộp: mean ± std (**std mẫu, ddof = 1**),
  EER theo attack, tỉ lệ báo nhầm giọng thật / lọt giọng giả tại ngưỡng dev, md5 protocol + từng file điểm.
- **Seed tốt nhất chọn theo dev EER chế độ cửa sổ**, không theo eval. Khi chấm `--mode full` vẫn cần file
  dev trong `scores/window/` để chọn seed.
- 2019 LA bắt buộc `--asv_scores` (thiếu là lỗi, vì min t-DCF là metric bắt buộc). Tập khác (In-the-Wild, VSASV)
  không có t-DCF.
- In thêm bảng phụ **EER theo từng attack** (mean ± std), cũng là metric bắt buộc; đủ số liệu nằm trong `--out_json`.
- Thiếu file của seed nào là lỗi. Muốn xem kết quả tạm khi chưa đủ seed: `--seeds 0 1` (dòng bảng ghi `n=2`).
- Cuối output là header + **một dòng markdown** dán thẳng vào bảng kết quả. Người kia chạy lại đúng lệnh này để chấm chéo.
- Chế độ cả file: đổi `--mode full` (cần file trong `scores/full/`).
