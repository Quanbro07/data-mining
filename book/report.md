# Báo cáo Tổng hợp — Phân tích So sánh và Thảo luận Kết quả

Báo cáo này tổng hợp số liệu thực nghiệm, kiểm định giả thuyết thống kê và phân tích phê bình cho toàn bộ pipeline tiền xử lý của cả **Phần (a) — Dữ liệu Chuỗi thời gian (`NVDA`)** trong [03_temporal_preprocessing.ipynb](03_temporal_preprocessing.ipynb) và **Phần (b) — Dữ liệu Văn bản (`Financial Tweets Sentiment`)** trong [06_text_preprocessing.ipynb](06_text_preprocessing.ipynb).

---

## Phần (a): Dữ liệu Chuỗi thời gian (NVDA)

Báo cáo này tổng hợp số liệu thực nghiệm, kiểm định giả thuyết thống kê và phân tích phê bình cho toàn bộ pipeline tiền xử lý trên chuỗi giá đóng cửa (`Close`) của cổ phiếu **NVIDIA (`NVDA`)** giai đoạn `2000-01-03` – `2026-11-11` ($N = 6,756$ phiên) trong [03_temporal_preprocessing.ipynb](03_temporal_preprocessing.ipynb).

---

### Chương 1: Phân tích Khám phá Chuỗi thời gian (Time Series EDA)

#### 1.1. Nhận diện trực quan qua Time Plot
- **Xu hướng (*Trend*):** Cả 4 chuỗi giá (`Close`, `High`, `Low`, `Open`) tăng trưởng phi tuyến dạng tiệm cận hàm mũ, từ mức `0.089064` USD (`2000-01-03`) lên vượt `186` USD cuối năm `2026` (`186.34` USD ngày `2026-11-06`, `173.45` USD ngày `2026-11-11`).
- **Tính mùa vụ (*Seasonality*):** Không bộc lộ chu kỳ lặp lại cố định rõ ràng bằng mắt thường; biến động chịu chi phối bởi chu kỳ bán dẫn/AI và điều kiện vĩ mô.
- **Nhiễu (*Noise*):** Dao động hàng ngày khuếch đại mạnh ở vùng thị giá cao sau năm `2020`; riêng chuỗi `Volume` chịu chi phối bởi nhiễu với nhiều đột biến thanh khoản bất thường.

#### 1.2. Cấu trúc tự tương quan (ACF & PACF)
Với $n = 6,756$, ngưỡng trễ tối đa áp dụng công thức:

$$\text{max\_lag} = \left\lfloor \min\left(10 \log_{10} n, \; \frac{n}{5}\right) \right\rfloor = 38$$

Khoảng tin cậy 95% kiểm định nhiễu trắng là $\pm \frac{1.96}{\sqrt{6756}} \approx \pm 0.0238$.
- **ACF:** Suy giảm rất chậm và neo gần mức $1.0$ qua suốt `38` độ trễ, phản ánh ký ức dài hạn và sự hiện diện của xu hướng mạnh.
- **PACF (giải Yule-Walker bằng đệ quy Durbin-Levinson):** Có một đỉnh nhọn duy nhất $\phi_{11} \approx 1.0$ tại $\text{lag} = 1$, sau đó giảm đột ngột về gần $0$ (dù vẫn còn `17/37` lag từ $\text{lag} \ge 2$ vượt nhẹ dải tin cậy $95\%$ do cỡ mẫu lớn và phương sai thay đổi).
- **Kết luận:** Hình thái này khẳng định chuỗi giá `Close` tuân theo quá trình **Random Walk** bậc 1 ($AR(1)$), hàm ý $Y_t$ bị chi phối chủ yếu bởi $Y_{t-1}$ và nhiễu ngẫu nhiên.

#### 1.3. Thống kê trượt đa tỉ lệ (Rolling Mean & Std, $W \in \{7, 30, 90\}$)
- Cửa sổ ngắn $W = 7$ bám sát biến động tức thời; $W = 90$ làm mượt nhiễu tốt nhất nhưng chịu **độ trễ pha** rõ rệt (nằm thấp hơn đường `7D` và `30D` trong pha tăng dài).
- **Rolling Mean** tăng dốc về cuối chuỗi và **Rolling Std** phình to từ gần `0` ở giai đoạn đầu lên biên độ lớn sau `2020`, chứng minh chuỗi gốc vi phạm đồng thời kỳ vọng không đổi và **phương sai đồng nhất (homoscedasticity)**.

---

### Chương 2: Đánh giá Định lượng Kỹ thuật Điền khuyết & Nội suy

#### 2.1. Kết quả sai số trên kịch bản khuyết MCAR (`5%`)
Hàm `fault_injection` (`np.random.seed(42)`, tham số mặc định `missing_rate = 0.05`) che ngẫu nhiên không hoàn lại `4.99%` điểm trên `df_close_series`. Năm phương pháp được đo sai số (`MAE`, `RMSE`) và kiểm định phần dư **Ljung-Box** tại $\text{lag} = 38$ ($\alpha = 0.05$):

| Phương pháp | MAE | RMSE | Ljung-Box Full Series ($Q$ / $p$-value) | Ljung-Box trên `missing_indices` ($Q$ / $p$-value) |
| :--- | :---: | :---: | :---: | :---: |
| **Forward Fill** | `0.4313` | `1.4083` | `293.3367` (`3.52e-41`) | `221.9410` (`7.75e-28`) |
| **Linear Interpolation** ($P_1$) | `0.2835` | `0.9049` | `380.4187` (`4.53e-58`) | `184.0586` (`4.67e-21`) |
| **Quadratic Interpolation** ($P_2$) | `0.3568` | `1.1064` | `339.8011` (`3.97e-50`) | `233.6753` (`5.50e-30`) |
| **Cubic Interpolation** ($P_3$) | `0.3626` | `1.1153` | `343.2727` (`8.39e-51`) | `227.0953` (`8.87e-29`) |
| **Cubic Spline** (từng đoạn bậc 3) | `0.5341` | `1.2416` | `132.6166` (`2.08e-12`) | `120.0836` (`1.91e-10`) |

> [!NOTE]
> **Nhận xét phê bình về phép đo & hành vi nội suy:**
> 1. **Linear Interpolation (`MAE = 0.2835`, `RMSE = 0.9049`) chính xác nhất trên cả hai độ đo:** Nội suy bậc 1 luôn bị chặn trong khoảng giữa hai điểm biên nên ổn định, tránh dao động vọt lố trước nhiễu giật giá.
> 2. **Nghịch lý đa thức bậc cao & Cubic Spline:** $P_2$ (`0.3568`), $P_3$ (`0.3626`) và đặc biệt **Cubic Spline có MAE tệ nhất (`0.5341`)** do việc ép liên tục đạo hàm bậc 1, 2 qua các điểm biến động gắt dễ gây vọt lố (*overshoot* / hiện tượng Runge) trên chuỗi Random Walk.
> 3. **Forward Fill có RMSE tệ nhất (`1.4083`):** Giả định giữ nguyên giá cũ gây sai số lớn cục bộ khi giá đổi xu hướng mạnh.

#### 2.2. Thảo luận phê bình về giới hạn của kiểm định Ljung-Box trong bài toán nội suy
- **Trên toàn bộ chuỗi phần dư (`df_close_series - se_imputed`):** Cả 5 phương pháp đều có $p \ll 0.05$ (bác bỏ $H_0$), trong đó `Cubic Spline` có $Q = 132.62$ nhỏ nhất và `Linear` có $Q = 380.42$. Nguyên nhân là `95%` điểm không khuyết có phần dư bằng `0` (*zero-inflation*) xen kẽ các điểm nội suy tạo ra cấu trúc phụ thuộc giả tạo.
- **Trên tập chỉ mục đã sắp xếp (`missing_indices`):** Dù chỉ xét `5%` điểm khuyết, cả 5 phương pháp vẫn đều bác bỏ $H_0$ với $p < 10^{-9} \ll 0.05$ do tồn tại các cụm khuyết liên tiếp ($\ge 2$ ngày) và sai số mang tính hệ thống theo xu hướng/chu kỳ biến động. Tuy nhiên, vì tập `missing_indices` bị đứt gãy trục thời gian và mất tính cách đều, kiểm định Ljung-Box vi phạm giả định nền tảng và không phù hợp làm tiêu chuẩn đánh giá độc lập cho bài toán nội suy.

---

### Chương 3: Kiểm định Tính dừng (Stationarity Tests) & Biến đổi Dữ liệu

Pipeline kết hợp cặp kiểm định đối lập giả thuyết để tránh kết luận phiến diện:
- **ADF** và **PP (Phillips-Perron):** $H_0$: Có nghiệm đơn vị (*không dừng*); bác bỏ $H_0$ khi $p \le 0.05$.
- **KPSS:** $H_0$: Chuỗi *dừng* quanh mức trung bình; bác bỏ $H_0$ khi $p < 0.05$.

| Chuỗi dữ liệu | ADF Stat ($p$-value) | PP Stat ($p$-value) | KPSS Stat ($p$-value) | Kết luận thống nhất ($\alpha = 0.05$) |
| :--- | :---: | :---: | :---: | :---: |
| **Chuỗi gốc (`Close`)** | `1.5361` (`0.9977`) | `1.2053` (`0.9960`) | `5.1545` (`0.0100`*) | **Không dừng** |
| **Box-Cox** | `-0.9116` (`0.7841`) | `-1.1496` (`0.6949`) | `11.3222` (`0.0100`*) | **Không dừng** |
| **Logarit (`np.log`)** | `0.5368` (`0.9860`) | `0.4107` (`0.9819`) | `10.8874` (`0.0100`*) | **Không dừng** |
| **Box-Cox + Sai phân bậc 1** | `-14.0146` (`3.66e-26`) | `-80.4043` (`0.0`) | `0.0341` (`0.1000`*) | **Đạt tính dừng** |
| **Box-Cox + Sai phân bậc 2** | `-22.6647` (`0.0`) | `-485.8624` (`0.0`) | `0.0154` (`0.1000`*) | **Đạt tính dừng (sai phân thừa)** |
| **Log + Sai phân bậc 1** | `-14.1581` (`2.10e-26`) | `-82.8034` (`0.0`) | `0.2109` (`0.1000`*) | **Đạt tính dừng** |
| **Log + Sai phân bậc 2** | `-22.6956` (`0.0`) | `-509.2579` (`0.0`) | `0.0098` (`0.1000`*) | **Đạt tính dừng (sai phân thừa)** |

*(Ghi chú `*`: `statsmodels.tsa.stattools.kpss` giới hạn bảng tra nội suy $p$-value trong đoạn `[0.01, 0.10]`, nên `0.0100` biểu thị $p \le 0.01$ và `0.1000` biểu thị $p \ge 0.10$.)*

**Phân tích tác động:**
- `Box-Cox` và `Log` đơn lẻ chỉ nén thang đo và **ổn định phương sai**, chưa khử được xu hướng nên cả ADF, PP và KPSS đều khẳng định chưa dừng.
- Kết hợp **Sai phân bậc 1** ($\Delta y_t = y_t - y_{t-1}$) triệt tiêu hoàn toàn nghiệm đơn vị và xu hướng, đưa chuỗi về dao động quanh `0`. `Box-Cox + Diff1` tối ưu hơn về mặt ổn định trung bình dài hạn (KPSS stat `0.0341` nhỏ hơn nhiều so với `0.2109`, $p \ge 0.10$), còn `Log + Diff1` (*log-return*) giữ được ý nghĩa tài chính trực tiếp và làm biến mục tiêu lý tưởng cho dự báo.

---

### Chương 4: Phân rã Chuỗi thời gian & Thảo luận Strict RVR

#### 4.1. Phân rã Cổ điển (`period = 252`) & Đánh giá RVR / Strict RVR
- **Additive ($Y_t = T_t + S_t + R_t$):** Từ năm `2020`, phần dư phình rộng tới `[-40, +20]`, bác bỏ giả định nhiễu có phương sai hằng số.
- **Multiplicative ($Y_t = T_t \times S_t \times R_t$):** Phần dư dàn đều quanh trục `1.0` suốt 26 năm, chứng minh bản chất chuỗi giá tài chính mang cấu trúc **nhân tính** (biên độ tỷ lệ theo mức giá).
- **Cách tính RVR & Strict RVR công bằng cho cả 3 mô hình:**
  - Do `seasonal_decompose` dùng trung bình trượt tâm (`period = 252`), cả Additive và Multiplicative đều mất **252 điểm biên** (`126` đầu + `126` cuối bị `NaN`), nên chỉ tính phương sai trên tập chỉ số hợp lệ (`6,504` phiên).
  - Với **Multiplicative**, phải chuyển sang thang log ($\ln Y_t = \ln T_t + \ln S_t + \ln R_t$) để đưa về cộng tính trước khi tính tỷ lệ phương sai:

$$\text{RVR}_{\text{multi}} = \frac{\text{Var}(\ln R_t)}{\text{Var}(\ln Y_t)}, \qquad \text{Strict RVR}_{\text{multi}} = \frac{\text{Var}(\ln R_t)}{\text{Var}\!\left(\ln(Y_t / T_t)\right)}$$

#### 4.2. STL Decomposition (LOESS, `period = 252`, `seasonal = 9`) & Đối chiếu Strict RVR
- Chỉ số RVR truyền thống trên chuỗi gốc cho kết quả gây hiểu nhầm:

$$\text{RVR} = \frac{\text{Var}(R_t)}{\text{Var}(Y_t)} = 0.7723\% < 5\%$$

Con số này bị méo mó do mẫu số $\text{Var}(Y_t)$ bị thổi phồng cực đại bởi xu hướng tăng `0.089` $\to$ `186`. Để đánh giá đúng tỷ trọng nhiễu sau khi khử xu hướng, sử dụng **Strict RVR**:

$$\text{Strict RVR} = \frac{\text{Var}(R_t)}{\text{Var}(Y_t - T_t)} = \frac{\text{Var}(R_t)}{\text{Var}(S_t + R_t)}$$

| Phương pháp phân rã | RVR | Strict RVR | Số điểm hợp lệ | Nhận xét ngắn |
| :--- | :---: | :---: | :---: | :--- |
| **Additive (`Close` gốc)** | `1.3275%` | `95.8214%` | `6,504` | Cùng "ảo giác Trend", mất 252 điểm biên, nhiễu phình mạnh sau 2020 |
| **Multiplicative (Log-scale)** | `0.6339%` | `97.2076%` | `6,504` | Ổn định biên độ theo tỷ lệ % tốt hơn Additive nhưng vẫn mất 252 điểm biên & mùa vụ cố định |
| **STL (`Close` gốc)** | `0.7723%` | `68.3068%` | `6,756` | Giữ đủ toàn bộ chuỗi; hơn 2/3 biến động phi xu hướng là nhiễu ngẫu nhiên |
| **STL (`Box-Cox`)** | — | `68.3951%` | `6,756` | Cấu trúc tỷ lệ nhiễu tương đương chuỗi gốc |
| **STL (`Log`)** | — | `74.0190%` | `6,756` | Nén biên độ vùng giá cao, chuyển nhân tính thành cộng tính chuẩn |

Cả 3 phương pháp đều cho thấy cùng bản chất: khi loại bỏ Trend, **Strict RVR** tăng vọt chứng tỏ thành phần mùa vụ rất yếu và biến động ngắn hạn của NVDA bị chi phối bởi nhiễu ngẫu nhiên (`White Noise`). Vì giá cổ phiếu mang cấu trúc nhân tính và phân rã cổ điển mất 252 điểm biên, chuyển STL lên thang **Log** (`log_trend`, `log_seasonal`, `log_resid`, `log_detrended`, `log_deseasonalized`) biến mô hình tích thành cộng tuyến tính $\ln Y_t = T_t^{(\log)} + S_t^{(\log)} + R_t^{(\log)}$, làm nền tối ưu cho trích xuất đặc trưng và phát hiện dị thường.

---

### Chương 5: Trích xuất Đặc trưng Thời gian & So sánh 4 Kỹ thuật Phát hiện Dị thường

#### 5.1. Pipeline Trích xuất Đặc trưng trên nền Log-STL
1. **Mã hóa chu kỳ tuần hoàn ($\sin/\cos$):** Ngày trong tuần với $T_{\text{tuần}} = 5$ (đã kiểm chứng `0` phiên giao dịch rơi vào T7/CN) và tháng trong năm với $T_{\text{tháng}} = 12$ nhằm bảo toàn tính liên tục khép kín.
2. **Ngày lễ Hoa Kỳ (`holidays.US()`):** Cờ nhị phân `is_holiday` phát hiện `58` phiên giao dịch gắn với ngày lễ Hoa Kỳ.
3. **Thống kê trượt đa tỉ lệ:** Tính `mean`, `std`, `max`, `min`, `skew` trên các cửa sổ $W \in \{7, 30, 90\}$ cho `log_resid`, `log_detrended`, và `log_deseasonalized`.

#### 5.2. Đối chiếu 4 Phương pháp Phát hiện Dị thường

| Phương pháp | Chuỗi & Thiết lập đầu vào | Số dị thường | Vùng thời gian tập trung | Đặc trưng & Hạn chế |
| :--- | :--- | :---: | :--- | :--- |
| **1. STL $3\sigma$** | `stl_resid` (thang gốc), $\lvert \text{resid} - \mu \rvert > 3\sigma$ | `248` | `2023-10-19` – `2026-11-11` (`208` điểm từ `2024`) | Thiên lệch nặng về vùng giá tuyệt đối cao |
| **2. Z-score** | `deseasonalized` (còn xu hướng), $\lvert Z \rvert > 3$ | `324` | Cụm dày đặc cuối đuôi (`2025-07-24` trở đi, $Z \in [3.07, 3.21]$) | Bỏ sót sụt giảm `2022` và tăng sốc `2024` vì còn `Trend` và $\mu, \sigma$ toàn cục bị 2000–2020 kéo thấp |
| **3. Isolation Forest** | Rolling stats trên `log_detrended` (`contamination=0.01`, `300` cây): đơn (`W=30`) vs đa tỉ lệ (`W={7,30,90}`, `feat_all`) | `68` (`W=30`) / `67` (`All`) | Giai đoạn `2000–2002` (sụp đổ Dot-com) + cú sụt `2004` (`All`) | Đồng thuận `99.21%` (`6,614/6,667` phiên, khác `53`); bắt tốt biến động tương đối (%) của rìa phân phối |
| **4. Autoencoder 1D** | `StandardScaler(log_detrended)`, `sliding_window_view` (`W=30`, `Conv1d` `1->32->16->32->1`, `100` epochs, ngưỡng quantile `0.99`) | `68` điểm (`> q0.99 = 0.2999`) | 4 pha chuyển trạng thái gãy góc: đầu `2000`, chữ V đầu `2001`, gãy `02–03/2002`, hồi phục `2002–2003` | Nhạy với đứt gãy hình thái quỹ đạo nhưng **không đánh dấu đỉnh 2002 (`~0.53`)** |

**Phân tích chuyên sâu sự bổ trợ giữa Isolation Forest và Autoencoder 1D:**
- Tại sao **Isolation Forest** chỉ bắt năm `2000–2002`? Vì trên thang `log_detrended`, độ biến động tương đối (%) thời kỳ vỡ bong bóng Dot-com (rơi >85% từ đỉnh, rung lắc mạnh vùng đáy `0.07–0.12`) lớn hơn nhiều so với biến động % giai đoạn `2025–2026`. Khi nâng từ đơn cửa sổ `30` (bị dải kéo đuôi do 29/30 ngày chồng lấn) lên **đa tỉ lệ `{7, 30, 90}`**, cửa sổ `7` giúp cắt gọn vệt kéo đuôi và bắt chính xác thêm cú đảo chiều chữ V cuối `2000` – đầu `2001` cùng điểm sụt đột ngột năm `2004`, trong khi cửa sổ `90` neo bối cảnh trung hạn.
- Tại sao **Autoencoder 1D** (`L1Loss` hội tụ `0.7912` $\to$ `0.1652`, `torch.manual_seed(42)`) không bắt đỉnh `2002 (~0.53)`? Hai tầng tích chập `stride=2` hoạt động như **bộ lọc thông thấp**: đỉnh 2002 hình thành tương đối từ từ qua nhiều tháng nên cửa sổ 30 ngày có dạng vòm mượt, đồng thời `log_trend` kịp uốn theo làm `log_detrended` ít gãy khúc, giúp mạng tái tạo với sai số thấp. Ngược lại, Autoencoder phát hiện rất sắc các pha **chuyển chế độ đột ngột** (*regime shifts*), bổ trợ hoàn hảo cho Isolation Forest vốn nhạy với **đuôi phân phối thống kê**.

---

### Chương 6: Đánh giá Định lượng trên Mô hình Dự báo & Kiểm chứng Data Leakage

#### 6.1. Thiết kế thực nghiệm dự báo bước `t + 1`
Từ biểu đồ PACF trên chuỗi dừng `log_diff_1` (`n = 6,755`, `max_lag = 38`), các độ trễ vượt ngưỡng tin cậy là `[8, 16, 17, 20, 30, 33]` $\to$ chọn bậc trễ **$p = 8$**. Ma trận đặc trưng `df_full` có kích thước `X: (6665, 32)` (8 trễ `log_ret` + 5 đặc trưng thời gian/lễ + 15 rolling stats trên `log_ret` + 4 đặc trưng STL), biến mục tiêu `y = target_log_ret` ($r_{t+1}$), chia tuần tự theo thời gian **80/20** (`5,332` train / `1,333` test). Giá dự báo khôi phục qua $\hat{P}_{t+1} = \exp(\ln P_t + \hat{r}_{t+1})$.

#### 6.2. Bảng đối chiếu Baseline và Audit Rò rỉ dữ liệu (Data Leakage)

| Mô hình (Random Forest / Baseline) | Cấu hình đặc trưng | MAE | RMSE | Directional Accuracy | Đánh giá tính hợp lệ |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Baseline Raw Price** | `8` lag giá thô chưa làm dừng | `75.0354` | `102.9983` | `46.74%` | Mất hoàn toàn khả năng ngoại suy ngoài dải giá train |
| **2. Baseline Naive** | $\hat{P}_{t+1} = P_t$ | `2.0121` | `3.1877` | `N/A` | Điểm chuẩn của quá trình Random Walk |
| **3. Baseline Return-only** | `1` lag `log_return` | `2.0456` | `3.2369` | `51.91%` | Đã làm dừng cả trung bình lẫn phương sai |
| **4. Full Pipeline + STL (Leak)** | Toàn bộ `32` đặc trưng (gồm 4 cột STL) | `1.9912` | `3.1632` | `54.84%` | **Bị look-ahead bias** do STL lọc hai phía `[-t, +t]` |
| **5. Tiền xử lý chuẩn — No-leak** | **`28` đặc trưng thuần quá khứ** | **`2.0108`** | **`3.1871`** | **`51.91%`** | **Mô hình nhân quả hợp lệ cuối cùng** |

#### 6.3. Phân tích phê bình về Rò rỉ dữ liệu & Hiệu quả thực chất
1. **Vai trò quyết định của làm dừng dữ liệu:** Chuyển mục tiêu sang `log-return` giúp `RandomForestRegressor` (vốn là mô hình cây không có khả năng ngoại suy vượt ngưỡng lịch sử) giảm **97.32% MAE** (từ `75.0354` xuống `2.0108`), xử lý triệt để bài toán bùng nổ thang giá từ `0.089` lên `> 186` USD.
2. **Audit Data Leakage qua Feature Importance:** Khi kiểm tra Top 10 đặc trưng chi phối `rf_reg` (mô hình 4), cả 4 đặc trưng từ STL toàn chuỗi đều lọt nhóm đầu (`log_trend_diff: 0.0663`, `log_detrended: 0.0609`, `log_resid: 0.0470`, `log_seasonal: 0.0428`). Do LOESS của STL dùng cửa sổ hai phía quanh thời điểm $t$, các biến này âm thầm rò rỉ thông tin tương lai $t+1$. Khi loại bỏ 4 cột này ở mô hình **No-leak** (giữ nguyên cùng bộ siêu tham số `rf_params`: `n_estimators=200, max_depth=12, min_samples_leaf=5, random_state=42` để đảm bảo so sánh có kiểm soát), `DirAcc` giảm từ `54.84%` về `51.91%` và MAE tăng từ `1.9912` lên `2.0108` — xác nhận phần lợi ảo đã bị bóc tách.
3. **Giá trị thực chất & nhận xét phê bình:** Dù không còn rò rỉ, mô hình **No-leak (`28` đặc trưng)** vẫn đạt **MAE (`2.0108`) và RMSE (`3.1871`) thấp nhất** trong các mô hình hợp lệ (giảm rõ rệt so với Baseline Return-only `2.0456` / `3.2369` và nhỉnh hơn Naive `2.0121` / `3.1877`), đồng thời giữ **Directional Accuracy ở mức `51.91%`** (ngang bằng Baseline Return-only dùng `log_return`). Khoảng cách hẹp so với mô hình Naive phản ánh đúng giả thuyết thị trường hiệu quả / Random Walk trên dữ liệu đơn biến.

---

### Chương 7: `[Nâng cao]` Phân tích Nhân quả Granger (Granger Causality)

#### 7.1. Xây dựng hệ đa biến & Kiểm định tính dừng (ADF / PP / KPSS)
Từ dữ liệu OHLCV của `NVDA`, xây dựng ma trận đa biến `df_mv` (`6,755 × 4`) gồm `4` đặc trưng tài chính và kiểm định tính dừng chặt chẽ bằng bộ ba **ADF / PP / KPSS** ($\alpha = 0.05$) để tránh nhân quả giả (*spurious causality*):

- **`Log_Return = np.log(Close / Close.shift(1))`:** Đạt tính dừng sẵn (ADF `-14.1581`, $p = 2.10 \times 10^{-26}$; PP `-82.8034`, $p = 0.0$; KPSS `0.2109`, $p \ge 0.10$).
- **`Vol_Change = np.log1p(Volume).diff()`:** Đạt tính dừng sẵn (ADF `-19.5990`, $p = 0.0$; PP `-235.9593`, $p = 0.0$; KPSS `0.0369`, $p \ge 0.10$).
- **`Volatility = np.log(High / Low)`:** Chuỗi gốc mâu thuẫn (ADF `-5.4831`, PP `-65.8261`, nhưng KPSS `4.0680`, $p \le 0.01$) $\to$ lấy sai phân bậc 1 đạt dừng hoàn toàn (ADF `-20.3322`, $p = 0.0$; PP `-317.9544`, $p = 0.0$; KPSS `0.1105`, $p \ge 0.10$).
- **`Close_Pos = (Close - Low) / (High - Low + 1e-9)`:** Chuỗi gốc mâu thuẫn (ADF `-28.6343`, PP `-85.8480`, nhưng KPSS `1.8559`, $p \le 0.01$) $\to$ lấy sai phân bậc 1 đạt dừng hoàn toàn (ADF `-23.0309`, $p = 0.0$; PP `-536.3364`, $p = 0.0$; KPSS `0.0264`, $p \ge 0.10$).

#### 7.2. Chọn bậc trễ VAR & Kết quả kiểm định 12 cặp Granger (`ssr_ftest`)
Mô hình `VAR(df_granger).select_order(maxlags=15)` cho bậc trễ tối ưu theo `BIC = 9` (`-19.55*`) và `AIC = 15` (`-19.77*`). Chọn **`p_opt = 9`** theo BIC để tránh phình tham số, sau đó kiểm định toàn bộ $m = 12$ cặp có hướng ($X \to Y$) với ngưỡng chuẩn $\alpha = 0.05$ và ngưỡng hiệu chỉnh **Bonferroni** $\alpha_{\text{bonf}} = 0.05 / 12 = 0.00417$:

| Hạng | Nguyên nhân ($X$) $\to$ Kết quả ($Y$) | Lag ($p$) | $F$-stat | $p$-value | $p < 0.05$ | Bonferroni ($p < 0.00417$) | Nhóm quan hệ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | **`Log_Return` $\to$ `Close_Pos`** | `9` | `24.2963` | `2.04e-41` | `True` | `True` | **Mạnh** (dẫn dắt áp lực đóng cửa) |
| `1` | **`Log_Return` $\to$ `Volatility`** | `9` | `7.6755` | `2.66e-11` | `True` | `True` | **Mạnh** (*leverage effect & volatility clustering*) |
| `2` | **`Close_Pos` $\to$ `Volatility`** | `9` | `5.5754` | `1.07e-07` | `True` | `True` | **Mạnh** (áp lực đỉnh/đáy dẫn dắt biến động) |
| `3` | **`Vol_Change` $\to$ `Volatility`** | `9` | `4.2225` | `1.81e-05` | `True` | `True` | **Mạnh** (*Volume leads Volatility*) |
| `4` | `Volatility` $\to$ `Close_Pos` | `9` | `2.5499` | `6.37e-03` | `True` | `False` | Yếu (mất ý nghĩa sau Bonferroni) |
| `5` | `Close_Pos` $\to$ `Log_Return` | `9` | `2.4095` | `1.00e-02` | `True` | `False` | Yếu (mất ý nghĩa sau Bonferroni) |
| `6` | `Volatility` $\to$ `Log_Return` | `9` | `2.3030` | `1.40e-02` | `True` | `False` | Yếu (mất ý nghĩa sau Bonferroni) |
| `7` | `Volatility` $\to$ `Vol_Change` | `9` | `1.9699` | `3.86e-02` | `True` | `False` | Yếu (mất ý nghĩa sau Bonferroni) |
| `8` | `Log_Return` $\not\to$ `Vol_Change` | `9` | `1.2056` | `0.2863` | `False` | `False` | Không có quan hệ Granger |
| `9` | `Close_Pos` $\not\to$ `Vol_Change` | `9` | `1.1710` | `0.3088` | `False` | `False` | Không có quan hệ Granger |
| `10` | `Vol_Change` $\not\to$ `Close_Pos` | `9` | `0.7630` | `0.6509` | `False` | `False` | Không có quan hệ Granger |
| `11` | `Vol_Change` $\not\to$ `Log_Return` | `9` | `0.5503` | `0.8384` | `False` | `False` | Không có quan hệ Granger |

#### 7.3. Thảo luận Đồ thị có hướng & Sự đồng quy với mô hình Random Forest
- **Node trung tâm `Volatility`:** Trên đồ thị có hướng, `Volatility` nhận cả `3` mũi tên đỏ (*Log_Return*, *Close_Pos*, *Vol_Change*), chứng tỏ biên độ biến động giá có **tính khả dự báo cao** từ các chỉ báo nội tại.
- **Sự đồng quy với Random Forest:** `Log_Return` (biến mục tiêu ở Chương 6) **không nhận bất kỳ mũi tên đỏ nào** và chỉ nhận tín hiệu yếu từ `Volatility` và `Close_Pos` (mũi tên cam, không qua Bonferroni). Hai kết quả đồng quy về cùng một nhận định: dù dùng đơn biến hay đa biến, `Log_Return` chịu chi phối bởi nhiễu ngẫu nhiên cao, trái ngược hoàn toàn với `Volatility`.
- **Giới hạn diễn giải:** Các mũi tên phản ánh **nhân quả dự báo tuyến tính theo độ trễ** (*predictive causality*), không đồng nhất với nhân quả vật lý.

---

### Chương 8: Tổng kết Pipeline & Hướng Mở rộng

1. **Lựa chọn kỹ thuật tối ưu đã kiểm chứng:**
   - *Nội suy:* **Linear Interpolation** (`MAE = 0.2835`, `RMSE = 0.9049`) vượt trội đa thức bậc cao trên chuỗi tài chính.
   - *Tính dừng:* **Log + Diff1** (hoặc **Box-Cox + Diff1** với KPSS stat `0.0341`, $p \ge 0.10$).
   - *Phân rã:* **Log-STL** kèm đánh giá **Strict RVR**, chỉ dùng làm công cụ **EDA & Anomaly Detection**, **không** đưa STL toàn chuỗi vào bài toán dự báo tương lai.
   - *Dị thường:* Phối hợp **Isolation Forest đa cửa sổ (`7/30/90`)** và **Autoencoder 1D (`Conv1d`)** để bao quát cả bất thường phân phối thống kê lẫn bất thường hình thái chuyển pha.
   - *Nhân quả đa biến (`[Nâng cao]`):* Kiểm định **Granger Causality** (`VAR p = 9` + Bonferroni) xác nhận `Volatility` có tính khả dự báo mạnh từ dòng tiền và lợi suất, trong khi `Log_Return` tiệm cận nhiễu ngẫu nhiên.
2. **Định hướng mở rộng:** Bổ sung biến ngoại sinh sẵn có (`Volume`, độ biến động thực hiện, chỉ báo kỹ thuật đa tài sản) và cài đặt phân rã nhân quả (STL mở rộng theo từng cửa sổ trượt chỉ nhìn quá khứ) để cải thiện thêm biên độ dự báo.

---

## Phần (b): Dữ liệu Văn bản (Financial Tweets Sentiment)

Phần này tổng hợp số liệu thực nghiệm, kiểm định giả thuyết phi tham số, đánh giá định lượng từng công đoạn tiền xử lý và phân tích so sánh các phương pháp biểu diễn văn bản trên tập dữ liệu `TimKoornstra/financial-tweets-sentiment` ($N = 38,091$ tweets) trong [06_text_preprocessing.ipynb](06_text_preprocessing.ipynb).

---

### Chương 1: Tổng quan Dữ liệu & Khám phá Văn bản (Text EDA)

#### 1.1. Phân bố nhãn & Thống kê độ dài văn bản
Tập dữ liệu thô gồm `38,091` dòng × `3` cột (`tweet`, `sentiment`, `url`), dung lượng bộ nhớ `~6.8 MB`, `0` giá trị thiếu tự nhiên. Phân bố nhãn có sự mất cân bằng nhẹ nghiêng về phía tích cực: **Bullish (`1`)** chiếm `17,368` mẫu (`45.60%`), **Neutral (`0`)** chiếm `12,181` mẫu (`31.98%`) và **Bearish (`2`)** chiếm `8,542` mẫu (`22.43%`).

| Độ đo độ dài (Raw) | Bullish (Mean / Med / Std / Min–Max) | Neutral (Mean / Med / Std / Min–Max) | Bearish (Mean / Med / Std / Min–Max) |
| :--- | :---: | :---: | :---: |
| **Text Length** (ký tự gồm khoảng trắng) | `93.88` / `83.0` / `71.93` / `3–3507` | `94.43` / `85.0` / `49.82` / `1–359` | `99.53` / `84.0` / `97.38` / `5–4229` |
| **Character Count** (không khoảng trắng) | `78.54` / `70.0` / — / `2–2864` | `81.04` / `73.0` / — / `0–316` | `83.38` / `71.0` / — / `4–3525` |
| **Word Count** (số từ) | `15.42` / `13.0` / — / `1–636` | `13.83` / `12.0` / — / `0–63` | `16.49` / `13.0` / — / `1–701` |

#### 1.2. Kiểm định Mann-Whitney U, Hiệu chỉnh Bonferroni & Cỡ hiệu ứng
Do phân bố độ dài lệch phải mạnh (đuôi dài lên tới `4,229` ký tự ở nhóm Bearish và `3,507` ở Bullish), kiểm định phi tham số **Mann-Whitney U** hai phía được thực hiện cho 3 cặp nhóm cảm xúc trên 3 độ đo (tổng `9` phép thử), hiệu chỉnh **Bonferroni** ($m = 3$, $\alpha = 0.05$) và đo cỡ hiệu ứng bằng **rank-biserial correlation ($r_{rb}$)**:

- **Ý nghĩa thống kê vs. Ý nghĩa thực tiễn:** `8/9` cặp bác bỏ $H_0$ sau hiệu chỉnh Bonferroni; cặp duy nhất không bác bỏ là `text_length` giữa **Bearish vs Neutral** ($p_{\text{raw}} = 2.99 \times 10^{-2}$, $p_{\text{bonferroni}} = 8.97 \times 10^{-2}$, $r_{rb} = -0.0177$). Tuy nhiên, **cả `9/9` cặp đều có $\lvert r_{rb} \rvert < 0.1$** (lớn nhất chỉ đạt `0.0983` ở `word_count` giữa Bearish vs Neutral). Điều này chứng minh $p$-value cực nhỏ bị chi phối bởi cỡ mẫu lớn ($N = 38,091$), còn sự khác biệt thực tế giữa 3 nhãn về độ dài là **không đáng kể** — không thể dùng độ dài để phân biệt cảm xúc.
- **Hiện tượng đảo dấu giữa `char_count` và `word_count`:** Nhóm **Neutral** có `char_count` nhỉnh hơn Bullish/Bearish ($r_{rb} = -0.0749$ và $-0.0455$) nhưng lại có `word_count` ít hơn ($r_{rb} = +0.0717$ và $+0.0983$). Nguyên nhân là các tweet Neutral chứa nhiều **URL dài** và **tiêu đề tin tức/báo cáo tài chính** có từ ghép dài nhưng ít từ rời rạc.

#### 1.3. Word Cloud, Top-50 Từ khóa & Phát hiện nhiễu
- **Từ khóa đặc trưng theo lớp:**
  - *Bullish:* `up` (`1,711`), `buy` (`1,626`), `not` (`1,030`), `long` (`759`), `good` (`649`), `bullish` (`527`).
  - *Neutral:* `more` (`536`), `not` (`492`), `earnings` (`484`), `call` (`483`), `marketscreener` (`465`), `report` (`452`), `result` (`435`), `dividend` (`334`).
  - *Bearish:* `not` (`891`), `short` (`823`), `down` (`700`), `sell` (`617`), `put` (`404`), `lower` (`258`), `fall` (`244`), `dump` (`238`).
- **Phát hiện nhiễu dữ liệu nguồn:** Từ `aap` xuất hiện trong `889` tweet (`888` mẫu đến từ nguồn Kaggle `yash612/stockmarket-sentiment-dataset`) thực chất là mã cổ phiếu **`AAPL` bị mất chữ `L`** trong quá trình thu thập dữ liệu gốc. Ngoài ra, sự xuất hiện dày đặc của `marketscreener` ở nhóm Neutral phản ánh các bot tổng hợp tin tức tự động.

#### 1.4. Độ đa dạng từ vựng (TTR / STTR) & Định luật Zipf
Đánh giá **TTR** (*Type-Token Ratio*) và **STTR** (*Standardized TTR*, cửa sổ `1,000` token) sau khi loại bỏ stop words và cashtags:

| Nhóm cảm xúc | Tổng token ($N$) | Từ vựng ($V$) | TTR ($V/N$) | STTR (`1,000`-token) |
| :--- | :---: | :---: | :---: | :---: |
| **Bullish** | `121,552` | `11,947` | `0.0983` | `0.6624` |
| **Neutral** | `88,860` | `13,660` | `0.1537` | `0.7360` |
| **Bearish** | `71,234` | `9,263` | `0.1300` | `0.6799` |
| **Toàn bộ Corpus** | `281,646` | `22,144` | `0.0786` | `0.7095` |

- **Neutral có từ vựng phong phú nhất (`V = 13,660`, `STTR = 0.7360`)** dù tổng số token ít hơn Bullish khoảng `32,700` token, do tin tức tài chính bao phủ nhiều tên công ty, ngành nghề và sự kiện kinh tế hơn so với ngôn ngữ giao dịch lặp đi lặp lại (`buy`, `long`, `short`, `put`) của nhà đầu tư cá nhân.
- **Định luật Zipf (hồi quy OLS trên log-binned):**
  - *Có stop words:* $N = 487,596$, $V = 22,326$, độ dốc $\alpha = 1.0371$ (xấp xỉ chuẩn Zipf $\alpha \approx 1$), $R^2 = 0.9716$, từ xuất hiện 1 lần (*hapax legomena*) chiếm `10,831` từ (`48.51%`).
  - *Không stop words:* $N = 281,646$, $V = 22,144$, $\alpha = 0.8349$, $R^2 = 0.9341$, *hapax* `10,831` từ (`48.91%`). Việc mất các từ chức năng tần suất cực cao ở đầu phân phối làm đường log-log phẳng hơn ở vùng hạng thấp.

---

### Chương 2: Pipeline Chuẩn hóa Văn bản 6 Bước

Pipeline chuẩn hóa được thiết kế theo thứ tự bảo toàn ngữ nghĩa tài chính: giải mã thực thể HTML, xóa URL/mention/hashtag, chuẩn hóa ký tự đặc biệt & số, **mở rộng từ viết tắt tiếng Anh** (*contractions*: `don't` $\to$ `do not`) nhưng **giữ lại** `$cashtag`, dấu `%` và ký hiệu quý tài chính (`q1–q4`).

| Bước chuẩn hóa | Vocab Size | Giảm vs bước trước | Giảm vs Raw | Char Mean (Med / Std) | Word Mean (Med / Std) | Tweet rỗng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Raw** | `98,321` | `—` | `0.00%` | `95.32` (`84.0` / `72.69`) | `15.15` (`13.0` / `12.42`) | `1` |
| **1. Lowercase** | `86,537` | `-11.99%` | `-11.99%` | `95.32` (`84.0` / `72.69`) | `15.15` (`13.0` / `12.42`) | `1` |
| **2. Remove HTML** | `86,506` | `-0.04%` | `-12.02%` | `95.21` (`—` / `—`) | `15.15` (`—` / `—`) | `1` |
| **3. Remove URL** | `74,839` | `-13.49%` | `-23.88%` | `88.10` (`76.0` / `—`) | `14.83` (`12.0` / `—`) | `4` |
| **4. Mention & Hashtag** | `66,955` | `-10.53%` | `-31.90%` | `83.23` (`72.0` / `—`) | `14.40` (`—` / `—`) | `8` |
| **5. Special & Numbers** | `30,729` | `-54.10%` | `-68.75%` | `77.49` (`67.0` / `—`) | `13.47` (`11.0` / `—`) | `12` |
| **6. Whitespace** | `30,729` | `0.00%` | `-68.75%` | `73.90` (`64.0` / `65.45`) | `13.47` (`11.0` / `12.05`) | `12` |

- **Nhận xét định lượng:** Tổng thể pipeline thu gọn từ vựng từ `98,321` xuống còn `30,729` (**giảm `68.75%`**). Bước 5 (`Special & Numbers`) đóng góp mức giảm mạnh nhất (`-54.10%` so với bước 4) do gộp các biến thể dấu câu dính liền từ và số liệu nhiễu, trong khi vẫn giữ được tín hiệu miền tài chính (`$aapl`, `%`, `q1–q4`).
- Sau khi loại bỏ `12` tweet rỗng, tập dữ liệu sạch còn **`38,079` tweets**, được chia phân tầng (**Stratified 80/20**) thành `train_df` (`30,463` mẫu) và `test_df` (`7,616` mẫu).

---

### Chương 3: So sánh 5 Phương pháp Tokenization

Năm chiến lược tách từ được huấn luyện/áp dụng trên `train_df` (`30,463`) và đánh giá tỷ lệ từ ngoài từ điển (**Test OOV**) cùng độ dài chuỗi trung bình trên `test_df` (`7,616`):

| Phương pháp Tokenization | Vocab Size | Test OOV Rate | Độ dài chuỗi TB | Đánh giá ứng dụng |
| :--- | :---: | :---: | :---: | :--- |
| **Word-Level (NLTK)** | `26,247` | `2.9596%` | `14.52` | Phù hợp cho BoW/TF-IDF; còn OOV với mã mới/slang |
| **Sentence-level (`tweet_clean`)** | `29,383` | `94.8792%` | `1.00` | Không phù hợp phân tích từ vựng vì mỗi tweet gần như là 1 câu duy nhất |
| **Sentence-level (keep punct)** | `39,701` | `90.2075%` | `1.40` | OOV vẫn >90% do tweet hiếm khi lặp nguyên văn câu |
| **Character-level** | `44` | `0.0000%` | `73.52` | Triệt tiêu OOV nhưng làm chuỗi dài gấp ~5 lần Word-level |
| **Subword BPE (HF, `vocab=8000`, `min_freq=2`)** | `8,000` | `0.0000%` | `16.39` | **Cân bằng tối ưu:** `0%` OOV, vocab nhỏ hơn `3.28×` Word-level, độ dài chỉ tăng `12.9%` |

---

### Chương 4: Loại bỏ Stop Words, Mutual Information & Thực nghiệm Naive Bayes

Để kiểm chứng giả thuyết *"Loại bỏ stop words mặc định có thể làm mất tín hiệu cảm xúc tài chính"*, notebook tính **Mutual Information (MI)** giữa từng token và nhãn cảm xúc (đơn vị *nats*) và huấn luyện **Multinomial Naive Bayes** trên `train_df`/`test_df`:

| Cấu hình Stop Words | Vocab Size | Mean MI (nats) | NB Accuracy | NB Macro-F1 | NB Weighted-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Before (Keep All)** | `27,503` | `0.000083` | `0.7067` | `0.6813` | `0.7021` |
| **After (NLTK Default)** | `27,363` (`-140`, `-0.51%`) | `0.000079` | `0.7073` | `0.6812` | `0.7024` |
| **After (Domain-Aware)** | `27,377` (`-126`, `-0.46%`) | `0.000081` | **`0.7118`** | **`0.6879`** | **`0.7075`** |

- **Phát hiện từ Mutual Information:** `140` stop words của NLTK xuất hiện trong tập dữ liệu có Mean MI đạt **`0.000803 nats`** — **cao gấp ~10 lần** mức trung bình của các từ còn lại (`0.000079 nats`). Các stop words mang thông tin cực cao gồm: `down` (`0.011159`), `up` (`0.006452`), `i` (`0.006314`), `it` (`0.005488`), `not` (`0.003495`), `my` (`0.003154`), `above` (`0.002779`), `below` (`0.002737`).
- **Kết luận:** Xóa mù quáng bộ NLTK Default làm Macro-F1 giảm nhẹ (`0.6813` $\to$ `0.6812`). Khi thiết kế bộ **Domain-Aware** (giữ lại `14` từ phủ định & chỉ hướng giá: `not, no, nor, up, down, above, below, over, under, more, most, out, off, against`), hiệu năng Naive Bayes tăng rõ rệt lên **Accuracy `0.7118`**, **Macro-F1 `0.6879`** (`+0.0066` so với Keep All).

---

### Chương 5: Stemming & Lemmatization (Collision Rate & 5-Fold CV)

Đánh giá 3 kỹ thuật chuẩn hóa hình thái từ trên nền **Domain-Aware Stopwords** bằng **5-fold Stratified Cross-Validation** với `LogisticRegression`:

| Phương pháp | Vocab Size | Collision Rate | CV Accuracy ($\text{Mean} \pm \text{Std}$) | CV Macro-F1 ($\text{Mean} \pm \text{Std}$) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Domain-Aware SW)** | `27,377` | `0.00%` | `0.7312 ± 0.0028` | `0.7088 ± 0.0033` |
| **Porter Stemmer** | `21,265` | `35.22%` | `0.7317 ± 0.0022` | `0.7119 ± 0.0029` |
| **Snowball Stemmer** | `21,339` | `34.50%` | **`0.7323 ± 0.0027`** | **`0.7126 ± 0.0036`** |
| **WordNet Lemmatizer (POS)** | `23,957` | `26.24%` | `0.7305 ± 0.0027` | `0.7103 ± 0.0031` |

- **Snowball Stemmer** đạt hiệu năng cao nhất (**CV Acc `0.7323`**, **CV Macro-F1 `0.7126`**) đồng thời giảm `22.06%` kích thước từ vựng và ít gộp nhầm từ hơn Porter (`Collision Rate 34.50%` vs `35.22%`).
- **WordNet Lemmatizer** có `Collision Rate` thấp nhất (`26.24%`) và giữ nguyên từ gốc đọc được, nhưng kém linh hoạt trước tiếng lóng mạng xã hội tài chính hoặc từ ghép không có trong từ điển WordNet nên không vượt qua được Snowball ở bài toán phân lớp tuyến tính.

---

### Chương 6: Vector hóa & Phân tích Không gian Đặc trưng

Sử dụng chuỗi token sau **Snowball Stemmer** (`snowball_texts`), đánh giá trên ma trận đầy đủ và không gian mẫu phân tầng `3,000` tweets cho các chỉ số hình học (Cosine Similarity & Silhouette):

| Biểu diễn | Số chiều | Độ thưa (Sparsity) | Cos Same | Cos Diff | Cosine Gap | Silhouette (Cos) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BoW (1-gram)** | `10,786` | `99.9193%` | `0.0152` | `0.0096` | `0.0056` | `0.0030` |
| **BoW (1–2 gram)** | `40,706` | `99.9693%` | `0.0108` | `0.0069` | `0.0040` | `0.0022` |
| **BoW (1–3 gram)** | `54,944` | `99.9746%` | `0.0101` | `0.0064` | `0.0036` | `0.0020` |
| **TF-IDF (1-gram)** | `10,786` | `99.9193%` | `0.0089` | `0.0056` | `0.0033` | `0.0019` |
| **TF-IDF (1–2 gram)** | `40,706` | `99.9693%` | `0.0049` | `0.0030` | `0.0018` | `0.0011` |
| **TF-IDF (1–3 gram)** | `54,944` | `99.9746%` | `0.0044` | `0.0028` | `0.0017` | `0.0010` |
| **Word2Vec (Skip-gram, `d=100`)** | `100` | `0.0722%` | **`0.0692`** | `0.0347` | **`0.0345`** | **`0.0035`** |

- **Lời nguyền số chiều cao ở không gian thưa:** Khi mở rộng lên 1–2 gram (`40,706` chiều) và 1–3 gram (`54,944` chiều), độ thưa vượt `99.96%` khiến khoảng cách Cosine giữa hai tweet cùng lớp và khác lớp đều tiệm cận `0`.
- **Word2Vec (`Word2VecTorch`, Skip-gram $d=100$):** Thu gọn chiều xuống `100`, tăng **Cosine Gap lên `0.0345`** (gấp `6×` BoW 1-gram) và gom cụm tốt các mã cổ phiếu cùng hệ sinh thái (`$aapl` gần `$gspc` `0.7152`, `$msft` `0.6115`, `$soxx` `0.5939`). Tuy nhiên, Word2Vec bộc lộ hạn chế cố hữu **Antonym Collapse** (*sụp đổ từ trái nghĩa*): `bullish` và `bearish` có độ tương đồng Cosine tới **`0.5973`** vì cùng xuất hiện trong ngữ cảnh cú pháp giống hệt nhau.

---

### Chương 7: `[Nâng cao]` Sentence Transformer (`all-MiniLM-L6-v2`) vs TF-IDF

So sánh mô hình nhúng câu tiền huấn luyện **`all-MiniLM-L6-v2`** (`384` chiều, tiền xử lý tối giản chỉ xóa HTML/URL và chuẩn hóa khoảng trắng nhằm giữ ngữ cảnh cú pháp) với `TF-IDF (1-gram)` và `TF-IDF (1–2 gram)` trên hai tác vụ:

#### 7.1. Phân cụm không giám sát K-Means ($k = 3$, trên `2,997` tweets hợp lệ)

| Biểu diễn | K-Means Silhouette (Cosine) | K-Means Silhouette (Euclidean) | Ground-Truth Silhouette (Cosine) |
| :--- | :---: | :---: | :---: |
| **TF-IDF (1-gram)** | `0.0085` | `0.0051` | `0.0019` |
| **TF-IDF (1–2 gram)** | `0.0001` | `0.0024` | `0.0011` |
| **all-MiniLM-L6-v2 (`384-d`)** | **`0.0358`** | **`0.0201`** | **`0.0038`** |

`all-MiniLM-L6-v2` tạo cấu trúc cụm tự nhiên tách biệt tốt nhất (`0.0358`), nhưng **Ground-Truth Silhouette vẫn rất thấp (`0.0038`)**. Nguyên nhân là không gian embedding không giám sát gom cụm theo **chủ đề / mã cổ phiếu** (ví dụ: tweet về `$TSLA`, tweet báo cáo lợi nhuận) thay vì theo **cực cảm xúc** (`Bullish` vs `Bearish`).

#### 7.2. Phân lớp có giám sát LinearSVC (trên `test_df`, `7,616` tweets)

| Biểu diễn | Số chiều | Test Accuracy | Macro-F1 | Weighted-F1 | F1 Neutral | F1 Bullish | F1 Bearish |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF (1-gram)** | `10,786` | `0.7281` | `0.7110` | `0.7266` | `0.7170` | `0.7761` | `0.6399` |
| **TF-IDF (1–2 gram)** | `40,706` | **`0.7563`** | **`0.7403`** | **`0.7549`** | **`0.7475`** | **`0.8002`** | **`0.6731`** |
| **all-MiniLM-L6-v2** | `384` | `0.6882` | `0.6634` | `0.6838` | `0.6827` | `0.7433` | `0.5643` |

- **Tại sao TF-IDF (1–2 gram) vượt `all-MiniLM-L6-v2` tới `+7.69%` Macro-F1?**
  1. **Sức mạnh của bigram từ vựng trực tiếp:** Các cụm từ ngắn mang tính quyết định cảm xúc tài chính (`not buy`, `short put`, `going down`, `earnings beat`) được `TF-IDF (1–2 gram)` giữ nguyên dưới dạng đặc trưng tường minh cho siêu phẳng `LinearSVC`.
  2. **Lệch miền & Antonym Collapse trên embedding đóng băng:** `all-MiniLM-L6-v2` là encoder đa miền chưa tinh chỉnh (*fine-tune*) cho tài chính nên nén các câu trái chiều nhưng cùng chủ đề vào gần nhau, làm suy giảm mạnh lớp thiểu số **Bearish** (F1 chỉ đạt `0.5643`, Recall `0.5023`).

---

### Chương 8: Tổng kết & Khuyến nghị Pipeline tối ưu cho Phần (b)

| Mục tiêu ứng dụng | Pipeline Tiền xử lý khuyến nghị | Phương pháp Biểu diễn |
| :--- | :--- | :--- |
| **Phân lớp cảm xúc tốc độ cao (`LinearSVC` / `LogisticRegression`)** | Chuẩn hóa 6 bước (giữ `$cashtag`, `%`, `q1–q4`) $\to$ **Domain-Aware Stopwords** (giữ từ phủ định & hướng giá) $\to$ **Snowball Stemmer** | **TF-IDF (1–2 gram)** (`Acc = 0.7563`, `Macro-F1 = 0.7403`) |
| **Mô hình ngôn ngữ chuyên ngành (VD: FinBERT fine-tuning)** | Làm sạch tối giản (chỉ xóa HTML/URL, chuẩn hóa khoảng trắng; giữ nguyên dấu câu, viết hoa, `$cashtag`) | **Subword BPE / WordPiece** (`0%` OOV) |
| **Tìm kiếm ngữ nghĩa / Phân cụm theo chủ đề** | Làm sạch tối giản giữ cấu trúc câu tự nhiên | **Sentence Transformer (`all-MiniLM-L6-v2`)** |
