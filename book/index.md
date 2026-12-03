# Đồ án Tiền xử lý Dữ liệu — Chuỗi thời gian (NVDA) & Văn bản (Financial Tweets)

> **Phạm vi:** Phân tích thống kê khám phá (EDA), kiểm định giả thuyết thống kê, thiết kế pipeline tiền xử lý có kiểm soát, trích xuất đặc trưng, phát hiện dị thường và đánh giá định lượng trên mô hình học máy cho cả **Phần (a) — Dữ liệu Chuỗi thời gian (Time Series)** và **Phần (b) — Dữ liệu Văn bản (Text Data)**.

---

## 1. Giới thiệu & Mục tiêu đồ án

Tiền xử lý dữ liệu là một quy trình kỹ thuật đòi hỏi nền tảng **thống kê toán học**, **lập luận phân tích phê bình** và **thiết kế pipeline tái sản xuất được**. Cuốn Jupyter Book này trình bày hoàn chỉnh quy trình thực nghiệm cho hai phần dữ liệu:

### Phần (a) — Dữ liệu Chuỗi thời gian (`NVDA`, `2000-01-03` – `2026-11-11`)
1. **EDA Chuỗi thời gian:** Phân tích Time Plot, cấu trúc tự tương quan **ACF/PACF** (`max_lag = 38`, tính PACF bằng đệ quy Durbin-Levinson cho hệ Yule-Walker) và thống kê trượt đa tỉ lệ ($W \in \{7, 30, 90\}$).
2. **Điền khuyết có kiểm soát:** Tạo khuyết **MCAR** (`5%` — thực tế `4.99%`), đối chiếu `Forward Fill`, `Linear`, `Quadratic`, `Cubic` và `Cubic Spline` theo `MAE`, `RMSE` cùng kiểm định tự tương quan phần dư **Ljung-Box** ($\text{lag} = 38$).
3. **Kiểm định & Biến đổi tính dừng:** Kết hợp bộ ba kiểm định đối nghịch **ADF**, **Phillips-Perron (PP)** và **KPSS** qua các phép biến đổi **Box-Cox**, **Log** và **Sai phân bậc 1 & 2**.
4. **Phân rã chuỗi thời gian:** So sánh phân rã cổ điển (**Additive**, **Multiplicative**) với **STL (LOESS)** (`period = 252`, `seasonal = 9`), phản biện chỉ số RVR bằng **Strict RVR** và chuyển trục phân rã sang thang **Log**.
5. **Trích xuất đặc trưng (Log-STL):** Mã hóa chu kỳ ($\sin/\cos$ với $T_{\text{tuần}} = 5$, $T_{\text{tháng}} = 12$), cờ ngày lễ Mỹ (`holidays.US()`, `58` phiên) và thống kê trượt (`mean`, `std`, `max`, `min`, `skew`) trên `log_resid`, `log_detrended`, `log_deseasonalized`.
6. **Phát hiện dị thường đa góc nhìn:** Đối chiếu 4 kỹ thuật — **STL $3\sigma$** (`248` điểm), **Z-score** (`324` điểm), **Isolation Forest** đơn (`68` điểm) vs đa tỉ lệ (`67` điểm, đồng thuận `99.21%`) và mạng tích chập **Autoencoder 1D** (PyTorch `Conv1d`, cửa sổ trượt `30` ngày).
7. **Đánh giá định lượng & Kiểm chứng Data Leakage:** Xây dựng ma trận `32` đặc trưng (`p = 8` từ PACF trên `log_diff_1`), huấn luyện `RandomForestRegressor` so với 3 baseline (`Raw Price`, `Naive`, `Return-only`), kiểm chứng *look-ahead bias* của STL toàn chuỗi và thiết lập mô hình chuẩn **No-leak** (`28` đặc trưng nhân quả).
8. **`[Nâng cao]` Phân tích nhân quả Granger (Granger Causality):** Xây dựng hệ `4` biến đa biến dừng (`Log_Return`, `Volatility`, `Vol_Change`, `Close_Pos`), chọn bậc trễ `p_opt = 9` theo `BIC` từ mô hình `VAR`, kiểm định `12` cặp có hướng kèm hiệu chỉnh **Bonferroni** ($\alpha_{\text{bonf}} = 0.00417$) và trực quan hóa bằng đồ thị có hướng.

### Phần (b) — Dữ liệu Văn bản (`Financial Tweets Sentiment`)
1. **Text EDA & Kiểm định thống kê:** Phân tích phân bố nhãn (`Bullish`, `Neutral`, `Bearish`), độ dài văn bản/ký tự/từ, kiểm định **Mann-Whitney U** (hiệu chỉnh **Bonferroni** & cỡ hiệu ứng **rank-biserial $r_{rb}$**), **Word Cloud** & Top-50 từ khóa (phát hiện nhiễu `aap` và bot tin tức `marketscreener`), độ đa dạng từ vựng (**TTR/STTR**) và **Định luật Zipf** (log-binned OLS).
2. **Pipeline Chuẩn hóa 6 bước:** Đo lường định lượng sự suy giảm kích thước từ vựng (`98,321` $\to$ `30,729`, `-68.75%`), bảo toàn ký hiệu tài chính (`$cashtag`, `%`, `q1–q4`), lọc `12` tweet rỗng và chia tập **Train/Test phân tầng 80/20** (`30,463` / `7,616`).
3. **So sánh 5 phương pháp Tokenization:** Đối chiếu `Word-Level (NLTK)`, `Sentence-level` (clean & giữ dấu câu), `Character-level` và `Subword BPE` (`tokenizers`, `vocab_size = 8,000`) theo kích thước từ vựng, tỷ lệ OOV trên tập Test và độ dài chuỗi trung bình.
4. **Stop Words & Mutual Information:** Tính điểm **Mutual Information (MI)** cho từng token và thực nghiệm **Multinomial Naive Bayes** trên 3 cấu hình (`Keep All`, `NLTK Default`, `Domain-Aware` giữ lại từ phủ định/hướng giá).
5. **Stemming & Lemmatization:** So sánh `Porter Stemmer`, `Snowball Stemmer` và `WordNet Lemmatizer` (có POS tagging) qua **Collision Rate** và **5-fold Stratified CV** với `LogisticRegression`.
6. **Vector hóa & Không gian Đặc trưng:** Đối chiếu **BoW** (1-gram, 1–2 gram, 1–3 gram), **TF-IDF** (1-gram, 1–2 gram, 1–3 gram) và **Word2Vec Skip-gram** (`Word2VecTorch`, $d = 100$) qua độ thưa, Cosine Same/Diff/Gap, Silhouette và chiếu **t-SNE 2D** (phát hiện *Antonym Collapse*).
7. **`[Nâng cao]` Sentence Transformer vs TF-IDF:** So sánh **Sentence Transformer** (`all-MiniLM-L6-v2`, 384 chiều) với `TF-IDF (1-gram)` và `TF-IDF (1-2 gram)` trên phân cụm **K-Means ($k = 3$)** và phân lớp có giám sát **LinearSVC**.

---

## 2. Đặc tả Tập dữ liệu

### 2.1. Phần (a) — Cổ phiếu NVIDIA (`NVDA`)
- **Tên tập dữ liệu:** Dữ liệu giao dịch theo ngày cổ phiếu **NVIDIA (`NVDA`)**
- **Nguồn thu thập:** `yfinance` (`yf.download("NVDA", start="2000-01-01", end="2026-11-12")`), tham chiếu công khai từ [Stock Market Data trên Kaggle](https://www.kaggle.com/datasets/paultimothymooney/stock-market-data)
- **Khoảng thời gian:** `2000-01-03` đến `2026-11-11` (`6,756` phiên giao dịch ngày làm việc)
- **Kích thước dữ liệu thô:** `6,756` dòng × `5` cột (`~316.7 KB`), không có giá trị thiếu tự nhiên (`0` missing)

| Thuộc tính | Kiểu dữ liệu | Mô tả |
| :--- | :--- | :--- |
| `Date` (Index) | `DatetimeIndex` | Ngày giao dịch trên sàn chứng khoán Mỹ (`0` phiên vào T7/CN) |
| `Close` | `float64` | Giá đóng cửa điều chỉnh (từ `0.089064` đầu năm `2000` lên vượt `186` cuối `2026`) |
| `High` | `float64` | Giá cao nhất trong phiên |
| `Low` | `float64` | Giá thấp nhất trong phiên |
| `Open` | `float64` | Giá mở cửa phiên giao dịch |
| `Volume` | `int64` | Khối lượng cổ phiếu khớp lệnh |

### 2.2. Phần (b) — Cảm xúc Tweet Tài chính (`Financial Tweets Sentiment`)
- **Tên tập dữ liệu:** `TimKoornstra/financial-tweets-sentiment` (`split="train"`)
- **Nguồn thu thập:** [HuggingFace Datasets — TimKoornstra/financial-tweets-sentiment](https://huggingface.co/datasets/TimKoornstra/financial-tweets-sentiment)
- **Kích thước dữ liệu thô:** `38,091` dòng × `3` cột (`~6.8 MB` trong bộ nhớ), `0` giá trị thiếu tự nhiên; lưu tại `data/raw/b_text/financial_tweets_sentiment_raw.csv`
- **Phân bố nhãn cảm xúc:** `1 = Bullish` (`17,368` — `45.60%`), `0 = Neutral` (`12,181` — `31.98%`), `2 = Bearish` (`8,542` — `22.43%`)

| Thuộc tính | Kiểu dữ liệu | Mô tả |
| :--- | :--- | :--- |
| `tweet` | `object` (`str`) | Nội dung tweet tài chính thô (chứa `$cashtag`, URL, `@mention`, `#hashtag`, ký tự đặc biệt) |
| `sentiment` | `int64` | Nhãn cảm xúc (`0`: Neutral, `1`: Bullish, `2`: Bearish) |
| `url` | `object` (`str`) | Đường dẫn nguồn gốc của tweet / bản tin |

---

## 3. Kiến trúc Pipeline Tiền xử lý

### 3.1. Pipeline Phần (a) — Chuỗi thời gian (`NVDA`)

```mermaid
flowchart TD
    A["Tải dữ liệu NVDA qua yfinance (6,756 x 5)"] --> B["Lưu dữ liệu thô: data/raw/a_timeseries/nvda_raw.csv"]
    B --> C["Time Series EDA: Time Plot, ACF/PACF (max_lag=38), Rolling (7, 30, 90)"]
    C --> D["Tạo khuyết MCAR (5%) & Nội suy: FF, P1, P2, P3, Spline"]
    D --> E["Đánh giá: MAE, RMSE & Ljung-Box (lag=38)"]
    C --> F["Kiểm định tính dừng: ADF, PP, KPSS"]
    F --> G["Biến đổi Box-Cox, Log & Sai phân bậc 1 & 2"]
    G --> H["Phân rã: Additive, Multiplicative & STL (period=252) + Strict RVR"]
    H --> I["Trích xuất đặc trưng Log-STL: Sin/Cos (T=5, T=12), US Holidays (58), Rolling (7, 30, 90)"]
    I --> J["Phát hiện dị thường: STL 3-Sigma, Z-score, Isolation Forest, Autoencoder 1D (Conv1d)"]
    G --> K["Chọn bậc trễ PACF (p=8) & ghép 32 đặc trưng (df_full)"]
    I --> K
    K --> L["Đánh giá Random Forest vs 3 Baselines & loại Data Leakage (No-leak 28 features)"]
    G --> N["Nâng cao: Phân tích Nhân quả Granger (4 biến, VAR p=9, Directed Graph)"]
    L --> M["Xuất 36 file CSV kết quả vào data/processed/a_timeseries/"]
    N --> M
```

### 3.2. Pipeline Phần (b) — Dữ liệu Văn bản (`Financial Tweets Sentiment`)

```mermaid
flowchart TD
    T1["Tải TimKoornstra/financial-tweets-sentiment (38,091 x 3)"] --> T2["Lưu thô: data/raw/b_text/financial_tweets_sentiment_raw.csv"]
    T2 --> T3["Text EDA: Độ dài, Mann-Whitney U + Bonferroni, Word Cloud, TTR/STTR, Zipf OLS"]
    T3 --> T4["Chuẩn hóa 6 bước (giữ $cashtag, %, q1-q4) -> 38,079 tweets hợp lệ"]
    T4 --> T5["Chia Train/Test phân tầng 80/20 (30,463 / 7,616)"]
    T5 --> T6["So sánh 5 phương pháp Tokenization (Word, Sentence x2, Char, Subword BPE)"]
    T5 --> T7["Stopwords + Mutual Information + MultinomialNB (Keep All vs NLTK vs Domain-Aware)"]
    T7 --> T8["Stemming & Lemmatization (Porter, Snowball, WordNet POS) + 5-Fold CV LR"]
    T8 --> T9["Vector hóa: BoW (1-3g), TF-IDF (1-3g), Word2Vec Skip-gram (d=100) + t-SNE"]
    T5 --> T10["Nâng cao: all-MiniLM-L6-v2 (384-d) vs TF-IDF trên K-Means & LinearSVC"]
    T9 --> T11["Xuất 15 file CSV (3 dữ liệu + 12 báo cáo) & 2 embeddings (.npz) vào data/processed/b_text/"]
    T10 --> T11
```

---

## 4. Cấu trúc Book & Tổ chức Dữ liệu Phân cấp

```text
data-mining/
├── README.md                                  # Tổng quan, thông tin SV, hướng dẫn cài đặt & build
├── requirements.txt                           # Danh sách phiên bản thư viện môi trường
├── book/                                      # Nguồn cuốn Jupyter Book (MyST)
│   ├── myst.yml                               # Cấu hình mục lục & metadata cho Jupyter Book 2
│   ├── index.md                               # Trang mở đầu giới thiệu quy trình & pipeline
│   ├── 03_temporal_preprocessing.ipynb        # Notebook Phần (a): EDA, tiền xử lý chuỗi thời gian NVDA
│   ├── 06_text_preprocessing.ipynb            # Notebook Phần (b): EDA, tiền xử lý & biểu diễn văn bản
│   ├── wordcloud_custom.py                    # Module hỗ trợ vẽ Word Cloud tùy chỉnh cho Phần (b)
│   ├── word2vec_torch.py                      # Module cài đặt Word2Vec Skip-gram bằng PyTorch
│   └── report.md                              # Báo cáo phân tích định lượng & thảo luận cho Phần (a) & (b)
└── data/
    ├── raw/
    │   ├── a_timeseries/
    │   │   └── nvda_raw.csv                   # Dữ liệu thô OHLCV NVDA (6,756 × 5)
    │   └── b_text/
    │       └── financial_tweets_sentiment_raw.csv  # Dữ liệu thô Financial Tweets (38,091 × 3)
    └── processed/
        ├── a_timeseries/                      # 36 file CSV kết quả từng công đoạn Phần (a)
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
        └── b_text/                            # 17 file: 3 CSV dữ liệu, 12 CSV báo cáo & 2 embeddings Phần (b)
            ├── tweets_cleaned_full.csv, tweets_train_processed.csv, tweets_test_processed.csv
            ├── eda_mannwhitney_u.csv, eda_top50_words.csv
            ├── eda_ttr_sttr.csv, eda_zipf.csv
            ├── normalization_pipeline_report.csv, tokenization_comparison.csv
            ├── stopwords_mi_nb_report.csv, word_mutual_information.csv, stemming_lemmatization_cv.csv
            ├── vectorization_feature_space.csv, kmeans_silhouette_comparison.csv
            ├── linear_svm_comparison.csv
            └── word2vec_train_embeddings.npz, minilm_l6_v2_embeddings.npz
```

### Nội dung các phần trong Book
1. **Trang mở đầu (`index.md`):** Trình bày mục tiêu đồ án, đặc tả dữ liệu cho cả Phần (a) và Phần (b), sơ đồ kiến trúc pipeline và sơ đồ tổ chức thư mục dữ liệu.
2. **[Phần (a): Tiền xử lý Chuỗi thời gian (03_temporal_preprocessing.ipynb)](03_temporal_preprocessing.ipynb):** Notebook thực thi sạch toàn bộ pipeline EDA, kiểm định thống kê, mô hình `TimeSeriesAutoEncoder` (PyTorch), `RandomForestRegressor`, `[Nâng cao]` phân tích nhân quả **Granger Causality** và xuất CSV tự động.
3. **[Phần (b): Tiền xử lý Dữ liệu Văn bản (06_text_preprocessing.ipynb)](06_text_preprocessing.ipynb):** Notebook thực thi sạch toàn bộ pipeline Text EDA, chuẩn hóa 6 bước, tokenization, stop words + MI, stemming/lemmatization, vector hóa BoW/TF-IDF/Word2Vec, `all-MiniLM-L6-v2` và xuất dữ liệu tự động.
4. **[Báo cáo Phân tích So sánh & Thảo luận (report.md)](report.md):** Tổng hợp đầy đủ các bảng số liệu thực nghiệm, đối chiếu định lượng và nhận xét phê bình ở từng công đoạn cho cả Phần (a) và Phần (b).
