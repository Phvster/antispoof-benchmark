# protocols/

Protocol dùng chung, định dạng CSV có header: `file_id,speaker_id,label,attack_id,subset`
(label 1 = thật, 0 = giả — chốt 26/11/2026; attack `-` cho file thật).
Script kiểm tra số nhãn 1 chính thức: train 2.580, dev 2.548, eval 7.355.

Sinh bằng `python -m protocols.convert_asvspoof2019_la --src <ASVspoof2019_LA_cm_protocols> --out_dir protocols`.

## md5

md5 file CSV: sinh trên Kaggle bằng `prepare_npy.ipynb` (commit `ca4c91d`), dataset `phvster/asvspoof-la-npy`.
md5 file BTC gốc: xem output Cell 2 của `prepare_npy.ipynb` (dòng `md5 src`) rồi điền vào.

| File | Số dòng | md5 file BTC gốc | md5 file CSV |
|---|---|---|---|
| asvspoof2019_la_train.csv | 25.380 | _chưa có_ | `4eddfbde03e33018b0f74462067ee068` |
| asvspoof2019_la_dev.csv | 24.844 | _chưa có_ | `69a90a703b6cfe506a67cb727af9d10b` |
| asvspoof2019_la_eval.csv | 71.237 | _chưa có_ | `ffd9f515d2f44031672d73cf0e637286` |

## MUSAN (augment A1)

`musan_split.csv` (`rel_path,category,split,n_samples`): danh sách file MUSAN noise + music và phần của từng file
(`train` 80 % / `heldout` 20 %, chia theo md5 của `rel_path`). Sinh bằng `kaggle/prepare_musan.ipynb`
(`tools/prepare_musan.py`), rồi commit vào đây để A và B dùng đúng một cách chia. Phần `heldout` không bao giờ dùng để train.

Sinh trên Kaggle bằng `prepare_musan.ipynb` (commit `082183d`), nguồn MUSAN gốc đầy đủ (Kaggle Dataset "musan noise",
có đủ `music/`, `noise/`, `speech/`; speech bị bỏ). File lưu nguyên dạng LF (`.gitattributes`: `-text`) để md5 không đổi.

| File | Số dòng (không kể header) | md5 |
|---|---|---|
| musan_split.csv | 1.590 | `f7e626f1392c971faad7da7c87441d31` |

| Loại | train | heldout | Tổng |
|---|---|---|---|
| noise | 745 file, 4,92 giờ | 185 file, 1,31 giờ | 930 file |
| music | 517 file, 33,58 giờ | 143 file, 9,03 giờ | 660 file |

Tỉ lệ heldout thực tế 20,6 % số file (chia theo hash nên không đúng tuyệt đối 20 %).

## Tập chấm Opus (từ 2019 LA eval)

Sinh bằng `kaggle/build_opus_bank.ipynb` (`tools/make_opus_eval.py`). md5 là của `manifest.csv` (mỗi dòng có md5 mẫu int16
của từng file), nên không phụ thuộc cách nén FLAC.

| Tên test | Điều kiện | Số file | md5 manifest.csv |
|---|---|---|---|
| la19evalopus16 | Opus 16 kbps | 71.237 | _chưa có_ |
| la19evalnoiseopus16 | MUSAN heldout SNR 5–20 dB → Opus 16 kbps | 71.237 | _chưa có_ |

## VSASV bản HF 2024 (`convert_vsasv.py`)

Repo HF `hustep-lab/VSASV-Dataset`, revision `92de668616780ed4f3d7f58a82262f82b56b4557`. Quy ước: tài liệu quy ước, mục
"[A] Quy ước cho VSASV bản HF 2024" (B duyệt 09/12/2026). Sinh từ `meta_all.csv.gz` của `tools/inspect_vsasv.py`:
`python -m protocols.convert_vsasv --meta <meta_all.csv.gz> --out_dir <dir> --speakers_ref protocols/vsasv_speakers.csv`.

`vsasv_speakers.csv` (`speaker_id,group,split,n_utts`) được commit: là danh sách người nói từng tập (chia theo nhóm G1/G2/G3,
seed 42). File giữ nguyên LF (`.gitattributes`). Các protocol khác sinh lại được, script dừng nếu khác số liệu dưới đây.

| File | Câu | Người nói | Thật / VC / AP / replay | md5 (sinh local 09/12 từ meta khảo sát 08/12) |
|---|---|---|---|---|
| vsasv_speakers.csv | – | 1.141 | – | `4c61899a551afa6860d320727af972cf` |
| vsasv_train.csv | 152.895 | 820 | 71.547 / 40.414 / 40.414 / 520 | `8f2c8357f66ce518f0784ae902c1b2b7` |
| vsasv_trainpool.csv | 45.920 | 820 | 23.320 / 11.040 / 11.040 / 520 | `e70226b07a99481eda926f895d31ae39` |
| vsasv_dev.csv | 21.451 | 92 | 7.403 / 6.984 / 6.984 / 80 | `c9f38915c10aaa3159da61abe18d9d0a` |
| vsasv_test.csv | 46.617 | 229 | 19.355 / 13.551 / 13.551 / 160 | `2d1221c021e32a0b284b9fee68c5fffd` |
| vsasv_testmatched.csv | 29.587 | 33 | 2.325 / 13.551 / 13.551 / 160 | `866850fcdadc718f39902a15319d59cd` |

Subset của test ghi `eval`. md5 manifest `.npy` (`prepare_vsasv.ipynb`, Cell 4, REPO_REF `f82325d`, chạy Kaggle 17/12/2026; md5 protocol in ra
khớp bảng trên): devtest `911c31ae44c457d6c158021b972163fa` (68.068 câu, tar 12 GB), train `9bff84e69751429f511cea76f08fe0cf`
(45.920 câu, tar 8,9 GB). Kaggle Datasets: `vsasv-devtest`, `vsasv-train` (của A, chia sẻ riêng; VSASV là CC-BY-NC-4.0, gated
— không để public). AP: 100% file lệch lưới int16 trên HF (sai số làm tròn RMS ≈ 0,29 LSB) — đang kiểm |AP − VC|.
