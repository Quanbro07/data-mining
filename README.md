# Đồ án Tiền xử lý Dữ liệu (Data Preprocessing) — Chuỗi thời gian (NVDA) & Văn bản (Financial Tweets)

> **Môn học:** Khai phá dữ liệu (Data Mining) — Bộ môn Khoa học Máy tính, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM
> **Phạm vi:** Thực hành hoàn chỉnh quy trình khám phá (EDA), kiểm định giả thuyết thống kê, thiết kế pipeline tiền xử lý có kiểm soát, trích xuất đặc trưng và đánh giá định lượng trên mô hình học máy cho cả **Phần (a) — Dữ liệu Chuỗi thời gian (Time Series)** và **Phần (b) — Dữ liệu Văn bản (Text Data)**.

---

## 1. Thông tin Sinh viên

| Thông tin                            | Chi tiết                                         |
| :------------------------------------ | :------------------------------------------------ |
| **Họ và tên**                | `Trần Ngọc Quân`                             |
| **MSSV**                        | `24127518`                                      |
| **Lớp**                        | `Khai thác dữ liệu và ứng dụng - 24KHMT1` |
| **Email liên hệ**             | `tnquan2407@clc.fitus.edu.vn`                   |
| **Repository GitHub**           | `https://github.com/Quanbro07/data-mining`      |
| **Jupyter Book (GitHub Pages)** | `https://quanbro07.github.io/data-mining/`      |

---

## 2. Tổng quan Đồ án

Repository này xây dựng một **Jupyter Book** hoàn chỉnh gồm hai phần thực nghiệm độc lập, tập trung vào lập luận thống kê và kiểm chứng định lượng ở từng bước tiền xử lý:

### Phần (a) — Dữ liệu Chuỗi thời gian (`NVDA`, `2000-01-03` – `2026-11-11`)

1. **EDA chuyên sâu:** Time Plot, **ACF/PACF** tự cài đặt qua Durbin-Levinson (`max_lag = 38`), thống kê trượt đa tỉ lệ ($W \in \{7, 30, 90\}$).
2. **Điền khuyết MCAR (`5%`) & Ljung-Box:** So sánh `Forward Fill`, nội suy đa thức bậc 1–3 (`Linear`, `Quadratic`, `Cubic`) và `Cubic Spline` theo `MAE`, `RMSE` và kiểm định Ljung-Box ($\text{lag} = 38$).
3. **Kiểm định & Biến đổi tính dừng:** Bộ ba kiểm định **ADF**, **Phillips-Perron (PP)** và **KPSS** qua 5 trạng thái (`Close`, `Box-Cox`, `Log`, `Box-Cox + Diff1`, `Log + Diff1`).
4. **Phân rã chuỗi & Strict RVR:** Đối chiếu **Additive**, **Multiplicative** và **STL (LOESS)** (`period = 252`, `seasonal = 9`) trên thang **Log**.
5. **Trích xuất đặc trưng & Phát hiện dị thường:** Mã hóa chu kỳ ($\sin/\cos$), cờ ngày lễ Mỹ (`holidays.US()`, `58` phiên), rolling stats; đối chiếu **4 phương pháp phát hiện dị thường** (STL $3\sigma$, Z-score, Isolation Forest đơn/đa tỉ lệ, **Autoencoder 1D** PyTorch `Conv1d`).
6. **Đánh giá định lượng & Audit Data Leakage:** `RandomForestRegressor` (PACF `p = 8`, `32` đặc trưng) vs 3 baseline; loại bỏ *look-ahead bias* của STL để thiết lập mô hình **No-leak** (`28` đặc trưng nhân quả, giảm `97.32%` MAE so với Raw Price, `DirAcc = 51.84%`).
7. **`[Nâng cao]` Phân tích nhân quả Granger (Granger Causality):** Hệ `4` biến đa biến dừng (`Log_Return`, `Volatility`, `Vol_Change`, `Close_Pos`), chọn độ trễ `p = 9` theo BIC (`VAR`), kiểm định `12` cặp có hướng + hiệu chỉnh **Bonferroni** ($\alpha_{\text{bonf}} = 0.00417$) và trực quan hóa đồ thị có hướng (`Volatility` nhận `3` mũi tên mạnh; `Log_Return` không nhận mũi tên mạnh nào).

### Phần (b) — Dữ liệu Văn bản (`Financial Tweets Sentiment`, `38,091` tweets)

1. **Text EDA & Kiểm định phi tham số:** Phân bố nhãn (`Bullish`, `Neutral`, `Bearish`), độ dài văn bản/ký tự/từ, kiểm định **Mann-Whitney U** + hiệu chỉnh **Bonferroni** + cỡ hiệu ứng $r_{rb}$, **Word Cloud** & Top-50 (phát hiện nhiễu `aap` và bot `marketscreener`), **TTR/STTR** và **Định luật Zipf** (log-binned OLS).
2. **Pipeline Chuẩn hóa 6 bước:** Giảm `68.75%` kích thước từ vựng (`98,321` $\to$ `30,729`) đồng thời bảo toàn `$cashtag`, `%`, `q1–q4`, lọc `12` tweet rỗng (`38,079` hợp lệ) và chia tập **Train/Test phân tầng 80/20** (`30,463` / `7,616`).
3. **So sánh 5 phương pháp Tokenization:** `Word-Level (NLTK)`, `Sentence-level` (clean & giữ dấu câu), `Character-level` và `Subword BPE` (`tokenizers`, `vocab=8000`, `0%` OOV).
4. **Stop Words & Mutual Information:** Đo MI cho từng token và đối chiếu `MultinomialNB` trên `Keep All`, `NLTK Default` và `Domain-Aware` (giữ từ phủ định/hướng giá, Macro-F1 `0.6879`).
5. **Stemming & Lemmatization:** So sánh `Porter`, `Snowball` (tốt nhất: 5-fold CV Macro-F1 `0.7126`) và `WordNet Lemmatizer` (có POS tagging) qua `Collision Rate` và `LogisticRegression`.
6. **Vector hóa & Không gian Đặc trưng:** Đối chiếu **BoW (1–3g)**, **TF-IDF (1–3g)** và **Word2Vec Skip-gram** (`Word2VecTorch`, $d=100$) qua Sparsity, Cosine Same/Diff/Gap, Silhouette và t-SNE 2D (*Antonym Collapse*).
7. **`[Nâng cao]` Sentence Transformer vs TF-IDF:** So sánh `all-MiniLM-L6-v2` (`384-d`) với `TF-IDF (1-gram)` và `TF-IDF (1–2 gram)` trên phân cụm **K-Means ($k=3$)** và phân lớp **LinearSVC** (`TF-IDF 1–2 gram` đạt `Acc = 0.7563`, `Macro-F1 = 0.7403`).

---

## 3. Mô tả Tập dữ liệu & Liên kết Tài nguyên ngoài

### 3.1. Phần (a) — Cổ phiếu NVIDIA (`NVDA`)

- **Nguồn & Khoảng thời gian:** Tải tự động qua `yfinance` (`yf.download("NVDA", start="2000-01-01", end="2026-11-12")`), giai đoạn `2000-01-03` đến `2026-11-11` (`6,756` phiên giao dịch ngày làm việc).
- **Kích thước & Chất lượng:** `6,756` dòng × `5` cột (`~316.7 KB`), `0` giá trị thiếu tự nhiên, lưu tại `data/raw/a_timeseries/nvda_raw.csv`.

| Thuộc tính                | Kiểu dữ liệu   | Mô tả                                                    |
| :-------------------------- | :---------------- | :--------------------------------------------------------- |
| `Date` (Index)            | `DatetimeIndex` | Ngày giao dịch thị trường chứng khoán Mỹ           |
| `Close`                   | `float64`       | Giá đóng cửa điều chỉnh (chuỗi phân tích chính) |
| `High`, `Low`, `Open` | `float64`       | Giá cao nhất, thấp nhất và mở cửa trong phiên      |
| `Volume`                  | `int64`         | Khối lượng cổ phiếu khớp lệnh                       |

### 3.2. Phần (b) — Cảm xúc Tweet Tài chính (`Financial Tweets Sentiment`)

- **Nguồn:** `TimKoornstra/financial-tweets-sentiment` (`split="train"`) tải trực tiếp qua thư viện `datasets`.
- **Kích thước & Chất lượng:** `38,091` dòng × `3` cột (`~6.8 MB` trong bộ nhớ), `0` giá trị thiếu tự nhiên, lưu tại `data/raw/text_b/financial_tweets_sentiment_raw.csv`.
- **Phân bố nhãn:** `1 = Bullish` (`17,368` — `45.60%`), `0 = Neutral` (`12,181` — `31.98%`), `2 = Bearish` (`8,542` — `22.43%`).

| Thuộc tính  | Kiểu dữ liệu      | Mô tả                                                                          |
| :------------ | :------------------- | :------------------------------------------------------------------------------- |
| `tweet`     | `object` (`str`) | Nội dung tweet tài chính thô (`$cashtag`, URL, `@mention`, `#hashtag`) |
| `sentiment` | `int64`            | Nhãn cảm xúc (`0`: Neutral, `1`: Bullish, `2`: Bearish)                 |
| `url`       | `object` (`str`) | Đường dẫn nguồn của tweet / bản tin                                       |

### 3.3. Liên kết tài nguyên ngoài

- **Tập dữ liệu Phần (a) — Yahoo Finance (`NVDA`):** [NVIDIA Corporation (NVDA) — Yahoo Finance](https://finance.yahoo.com/quote/NVDA/) (tải qua `yfinance==1.8.0`) và tham chiếu [Stock Market Data — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/stock-market-data)
- **Tập dữ liệu Phần (b) — HuggingFace:** [TimKoornstra/financial-tweets-sentiment](https://huggingface.co/datasets/TimKoornstra/financial-tweets-sentiment)
- **Mô hình Sentence Transformer (`[Nâng cao]`):** [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **Đặc tả yêu cầu đồ án (HCMUS CS-TA):** [Tiền xử lý dữ liệu — Data Mining Lab Book](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/)

---

## 4. Cấu trúc Repository

```text
data-mining/
├── README.md                                  # Tổng quan, thông tin SV, mô tả dữ liệu, hướng dẫn cài đặt & build
├── requirements.txt                           # Thư viện Python và phiên bản môi trường
├── book/                                      # Mã nguồn cuốn Jupyter Book (MyST / Jupyter Book 2)
│   ├── myst.yml                               # Cấu hình mục lục & metadata của Jupyter Book
│   ├── index.md                               # Trang mở đầu giới thiệu quy trình & pipeline Phần (a) & (b)
│   ├── 03_temporal_preprocessing.ipynb        # Notebook Phần (a): EDA, tiền xử lý, Autoencoder 1D & đánh giá RF
│   ├── 06_text_preprocessing.ipynb            # Notebook Phần (b): Text EDA, chuẩn hóa, NLP pipeline & all-MiniLM-L6-v2
│   ├── wordcloud_custom.py                    # Module hỗ trợ vẽ Word Cloud tùy chỉnh cho Phần (b)
│   ├── word2vec_torch.py                      # Module cài đặt Word2Vec Skip-gram bằng PyTorch
│   └── report.md                              # Báo cáo phân tích so sánh & thảo luận cho Phần (a) & (b)
└── data/
    ├── raw/
    │   ├── a_timeseries/
    │   │   └── nvda_raw.csv                   # Dữ liệu thô OHLCV NVDA (6,756 × 5)
    │   └── text_b/
    │       └── financial_tweets_sentiment_raw.csv  # Dữ liệu thô Financial Tweets (38,091 × 3)
    └── processed/
        ├── a_timeseries/                      # 36 file CSV kết quả từng giai đoạn Phần (a)
        │   ├── se_ff.csv, se_p1.csv, se_p2.csv, se_p3.csv, se_spline.csv
        │   ├── se_box_cox.csv, se_log.csv, box_cox_diff_1.csv, log_diff_1.csv
        │   ├── stl_trend.csv, stl_seasional.csv, stl_resid.csv
        │   ├── detrended.csv, deseasonalized.csv
        │   ├── df_detrend_day_extract.csv, df_deseasonal_day_extract.csv
        │   ├── df_detrend_month_extract.csv, df_deseasonal_month_extract.csv
        │   ├── df_residual_extract_{7,30,90}.csv
        │   ├── df_detrend_extract_{7,30,90}.csv
        │   ├── df_deseasonal_extract_{7,30,90}.csv
        │   ├── anomolies.csv, anomaly_ae.csv, anomaly_z_score.csv
        │   ├── df_iforest_size_30.csv, df_iforest_all.csv, df_compare.csv
        │   ├── feat_all.csv, df_model_full.csv
        │   └── granger.csv
        └── text_b/                            # Dữ liệu sau xử lý, 12 CSV tổng hợp & embeddings Phần (b)
            ├── train_clean.csv, test_clean.csv, tweets_normalized_all.csv
            ├── eda_length_stats.csv, eda_mannwhitney_tests.csv
            ├── eda_lexical_richness.csv, eda_zipf_summary.csv
            ├── norm_pipeline_stats.csv, tokenization_comparison.csv
            ├── stopwords_mi_nb_comparison.csv, stemming_lemmatization_comparison.csv
            ├── vectorization_feature_space_comparison.csv, minilm_kmeans_comparison.csv
            ├── minilm_svc_comparison.csv, text_b_summary.csv
            └── word2vec_train_embeddings.npz, minilm_l6_v2_embeddings.npz
```

---

## 5. Hướng dẫn Cài đặt Môi trường, Chạy Notebook & Build Jupyter Book

### Bước 1: Tạo môi trường ảo và cài đặt phụ thuộc (`Python >= 3.10`)

```bash
git clone https://github.com/Quanbro07/data-mining.git
cd data-mining

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

> **Thư viện chính sử dụng:**
>
> - *Phần (a) Chuỗi thời gian:* `numpy==2.5.4`, `pandas==3.1.1`, `scipy==1.18.1`, `statsmodels==0.15.0`, `scikit-learn==1.9.1`, `torch==2.15.0`, `holidays==0.108`, `yfinance==1.8.0`, `matplotlib==3.11.2`.
> - *Phần (b) Văn bản:* `nltk==3.10.4`, `tokenizers==0.23.3`, `datasets==5.2.0`, `sentence-transformers==6.3.0`, `seaborn==0.13.2`, `torch==2.15.0`, `scikit-learn==1.9.1`.
> - *Build Book:* `jupyter-book==2.1.7` (MyST Engine).

### Bước 2: Chạy sạch các Notebook từ đầu đến cuối

1. Mở [book/03_temporal_preprocessing.ipynb](book/03_temporal_preprocessing.ipynb) và [book/06_text_preprocessing.ipynb](book/06_text_preprocessing.ipynb) trong JupyterLab / VS Code.
2. Chọn kernel `.venv`, đảm bảo có kết nối Internet ở lần chạy đầu tiên để:
   - `yfinance` tải dữ liệu `NVDA` cho Phần (a).
   - `datasets` tải `TimKoornstra/financial-tweets-sentiment`, `nltk` tải tài nguyên (`punkt`, `stopwords`, `wordnet`, `averaged_perceptron_tagger`) và `sentence-transformers` tải `all-MiniLM-L6-v2` cho Phần (b).
3. Chạy **Run All** từ cell đầu đến cell cuối ở mỗi notebook để tái tạo toàn bộ biểu đồ, kiểm định, kết quả huấn luyện và tự động xuất dữ liệu vào `data/raw/` và `data/processed/`.

### Bước 3: Build & Xem trước Jupyter Book (MyST / `book/myst.yml`)

Dự án sử dụng **Jupyter Book 2 (`jupyter-book==2.1.7`)** cấu hình qua [book/myst.yml](book/myst.yml):

```bash
cd book

# Xem trước cuốn book ở chế độ local server:
jupyter book start

# Hoặc build phiên bản HTML tĩnh (mặc định xuất vào book/_build/html):
jupyter book build --html
```

Khi đẩy mã nguồn lên nhánh `main` của GitHub, GitHub Actions sẽ tự động build từ `book/myst.yml` và xuất bản lên **GitHub Pages**.
