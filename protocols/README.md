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
của từng file), nên không phụ thuộc cách nén FLAC. Tạo từ commit `bcc4399`, dataset Kaggle: mỗi tập là `flac.tar` +
`manifest.csv` + `config.json` (xem `kaggle/README.md` mục 3c).

| Tên test | Điều kiện | Số file | md5 manifest.csv |
|---|---|---|---|
| la19evalopus16 | Opus 16 kbps | 71.237 | `08261ec32918694e4044646c8fece4e9` |
| la19evalnoiseopus16 | MUSAN heldout SNR 5–20 dB → Opus 16 kbps | 71.237 | `c409fa3e4b3d047ad011108adf203bc7` |

## In-the-Wild (chỉ để chấm)

`itw_eval.csv`: sinh bằng `kaggle/prepare_itw.ipynb` (`python -m protocols.convert_in_the_wild`) từ `meta.csv` của bản
phát hành gốc (Müller et al., Interspeech 2022). `file_id` = tên file bỏ `.wav`; `bona-fide` → 1, `spoof` → 0;
`attack_id` = `-` (thật) / `itw` (giả, bộ dữ liệu không ghi công cụ tạo deepfake); `subset = eval`. Tên test: **`itw`**.
Không có điểm ASV → không tính min t-DCF; EER theo attack chỉ có một nhóm `itw` (= EER toàn tập).
Nguồn: Kaggle Dataset `abdallamohamed312/in-the-wild-audio-deepfake` (`meta.csv` ở gốc; `.wav` chia `release_in_the_wild/real/` 19.963 + `fake/` 11.816 — notebook kiểm thư mục khớp nhãn
`meta.csv`; dùng `meta.csv`, không dùng `modified_meta.csv`).

| File | Số dòng | Thật / giả | Người nói | md5 meta.csv gốc | md5 file CSV |
|---|---|---|---|---|---|
| itw_eval.csv | 31.779 | 19.963 / 11.816 | 54 (bài báo ghi 58) | `6315d9c1b5d450398b0fb340af79c3e4` | `934988d08c35633806c4b18829196aa0` |
