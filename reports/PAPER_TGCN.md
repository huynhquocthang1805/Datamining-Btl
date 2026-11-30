# Dự báo tốc độ giao thông bằng GRU, T-GCN và các mô hình không gian–thời gian hiện đại: tái lập, phản biện và cải tiến trên Los-loop và SZ-taxi

*Traffic speed forecasting with GRU, T-GCN and modern spatio-temporal models: a reproduction, a critique and improvements on Los-loop and SZ-taxi*

*Nhóm thực hiện: …………………… · Bài tập lớn môn Khai phá dữ liệu · Mã nguồn, kết quả từng lần chạy và mọi bảng số nằm trong kho mã của đề tài (thư mục results/ và reports/tables/); mọi con số trong bài được sinh tự động từ các tệp đó.*

## Tóm tắt

Bài báo T-GCN [1] đặt phép tích chập đồ thị (GCN) vào trong các cổng của mạng hồi quy GRU để dự báo tốc độ giao thông, và báo cáo rằng mô hình này tốt hơn mọi baseline trên hai bộ dữ liệu Los-loop và SZ-taxi. Chúng tôi cài đặt lại GRU, GCN và T-GCN bằng PyTorch rồi so chúng với 4 baseline cổ điển, 4 kiến trúc không gian–thời gian hiện đại (STID, DCRNN, Graph WaveNet, STAEformer; cấu hình cỡ đầy đủ chạy trên GPU) và một mô hình khai phá dữ liệu (LightGBM với khoảng 50 đặc trưng không gian–thời gian). Mọi mô hình dùng chung một giao thức nghiêm ngặt: chia 70/10/20 theo thời gian, chuẩn hóa chỉ bằng thống kê của tập train, chọn epoch và cấu hình bằng validation, 3 seed, kiểm định cặp Diebold–Mariano với bootstrap khối. Bốn kết quả chính: (i) GRU tái lập đúng bài báo, nhưng T-GCN *không* tốt hơn GRU (Los-loop: RMSE 7.516 so với 7.495, p = 0.76). (ii) Nguyên nhân là phép chuẩn hóa ma trận kề chỉ để lại trung bình 32% trọng số cho tín hiệu của chính nút; chỉ cần tách riêng trọng số "bản thân / láng giềng", T-GCN đã tốt hơn GRU có ý nghĩa. (iii) Cải tiến lớn nhất đến từ cách đặt bài toán (học phần thay đổi so với giá trị cuối, đặc trưng giờ) và từ tri thức miền (hồ sơ tốc độ theo giờ của từng cảm biến), không phải từ mô hình lớn hơn: trên GPU, các cấu hình cỡ đầy đủ không tốt hơn cấu hình gọn. (iv) Mô hình cuối trộn LightGBM, Graph WaveNet và STAEformer theo từng tầm dự báo, với trọng số và cả bộ thành viên được chọn trên validation. Nó giảm RMSE/MAE 17.9% / 20.8% so với T-GCN gốc trên Los-loop (6.174 / 3.459) và 7.0% / 8.1% trên SZ-taxi (mục tiêu ≠ 0). Trên Los-loop, nó còn tốt hơn con số T-GCN trong Bảng 1 của bài báo gốc ở cả 16/16 ô. Chúng tôi cũng định lượng các yếu tố làm kết quả của bài báo trở nên lạc quan: chọn epoch theo tập test, gộp sai số các tầm, thiếu baseline persistence.

**Abstract.** We re-implement GRU, GCN and T-GCN [1] and compare them, under one strict protocol (chronological 70/10/20 split, train-only normalisation, validation-based model selection, three seeds, Diebold–Mariano tests with block bootstrap), with classical baselines, four modern spatio-temporal architectures (STID, DCRNN, Graph WaveNet, STAEformer, the large ones trained on a GPU) and a gradient-boosting model with hand-crafted spatio-temporal features. GRU reproduces the published numbers, but T-GCN does not beat GRU; the cause is the adjacency normalisation, which leaves only about a third of the weight to a node's own signal. Larger models do not help on these small datasets, whereas re-framing the target (residual), time features and per-sensor time-of-day profiles do. A horizon-wise blend fitted on validation reduces RMSE/MAE by 17.9%/20.8% against T-GCN on Los-loop and by 7.0%/8.1% on SZ-taxi, and beats every Los-loop number reported for T-GCN in the original paper.

**Từ khóa:** dự báo giao thông; mạng nơ-ron đồ thị; T-GCN; GRU; Graph WaveNet; STAEformer; LightGBM; tái lập kết quả; kiểm định Diebold–Mariano.

## 1. Giới thiệu

Dự báo tốc độ giao thông vài phút đến một giờ tới là bài toán nền của hệ thống giao thông thông minh: điều khiển đèn, dẫn đường, cảnh báo ùn tắc. Dữ liệu có hai loại phụ thuộc. Phụ thuộc *thời gian*: tốc độ hiện tại và chu kỳ ngày–tuần quyết định tốc độ sắp tới. Phụ thuộc *không gian*: ùn tắc lan dọc theo mạng đường. T-GCN [1] mô hình hóa đồng thời hai phụ thuộc này bằng cách thay phép nhân ma trận trong các cổng của GRU [2] bằng một phép tích chập đồ thị [3]. Trên Los-loop và SZ-taxi, bài báo báo cáo T-GCN tốt hơn HA, ARIMA, SVR, GCN và GRU "trên mọi chỉ số".

Đề tài của chúng tôi gồm ba giai đoạn: (1) dựng GRU, kiểm tra dữ liệu, vẽ chuỗi thời gian; (2) chạy T-GCN trên cùng dữ liệu, cùng cách chia; (3) so sánh sai số, phân tích giờ cao điểm và thử cải thiện (cửa sổ đầu vào, số hidden units, đặc trưng thời gian). Bài này mở rộng ba giai đoạn đó thành năm câu hỏi nghiên cứu:

- **Q1 — Tái lập:** có đạt lại được con số của bài báo không, và dưới giao thức nào?
- **Q2 — Đồ thị:** T-GCN có thực sự tốt hơn GRU không? Nếu không thì vì sao?
- **Q3 — Cải tiến:** thay đổi nào cải thiện dự báo, và mỗi thay đổi đóng góp bao nhiêu?
- **Q4 — Kiến trúc hiện đại và sức tính:** mô hình lớn hơn (kể cả chạy trên GPU) có giúp không?
- **Q5 — Độ tin cậy:** các khác biệt có ý nghĩa thống kê không? Mô hình đáng tin đến đâu khi kẹt xe, khi dữ liệu xấu?

**Đóng góp.** (1) Một cài đặt độc lập, kiểm thử được, tái lập đúng phép chuẩn hóa đồ thị trong mã gốc, cùng một giao thức đánh giá chặt hơn bài báo (mục 5). (2) Bằng chứng định lượng rằng T-GCN gốc không tốt hơn GRU, kèm chẩn đoán cơ chế "loãng tín hiệu của chính nút" và một sửa đổi tối thiểu làm đồ thị có ích (mục 6.2). (3) So sánh có kiểm soát giữa 25 cấu hình mô hình × 3 seed trên cùng các cửa sổ test, gồm 42 lần chạy GPU đã được kiểm tra toàn vẹn (mục 5.5, 6.4). (4) Một mô hình cuối chọn hoàn toàn bằng validation, tốt hơn baseline gốc với ý nghĩa thống kê trên cả hai bộ dữ liệu (mục 6.6–6.7). (5) Các phân tích bài báo gốc không làm: giờ cao điểm, độ bền khi cảm biến hỏng, khoảng dự báo conformal, và độ lạc quan đo được của việc chọn epoch theo tập test (mục 6.8–6.10).

## 2. Công trình liên quan

**Mạng hồi quy và đồ thị cho giao thông.** GRU [2] là mạng hồi quy có cổng, ít tham số hơn LSTM. GCN [3] lan truyền đặc trưng qua ma trận kề chuẩn hóa D^(−1/2)(A + I)D^(−1/2). T-GCN [1] ghép hai thành phần này: mỗi cổng của GRU là một lớp GCN. DCRNN [4] dùng phép tích chập khuếch tán hai chiều trong GRU và giữ một số hạng riêng cho chính nút (bậc khuếch tán k = 0). Graph WaveNet [5] thay mạng hồi quy bằng tích chập thời gian giãn nở có cổng, cộng với tích chập đồ thị và một ma trận kề thích nghi học từ dữ liệu.

**Mô hình gọn và Transformer.** STID [6] chỉ dùng MLP với các embedding "danh tính" của nút, khung giờ và thứ trong tuần, và vẫn cạnh tranh được với các mạng đồ thị phức tạp. STAEformer [7] dùng Transformer theo thời gian và theo nút, cộng một embedding thích nghi không gian–thời gian. Hai bài này đều chỉ ra rằng phần lớn lợi ích nằm ở việc mô hình biết *nút nào* và *lúc nào*.

**Khai phá dữ liệu cổ điển.** Cây tăng cường gradient (LightGBM [8]) trên đặc trưng thiết kế tay (độ trễ, thống kê trượt, lịch) vẫn là baseline mạnh trong nhiều cuộc thi dự báo chuỗi thời gian. Trong giao thông, hồ sơ theo giờ của từng cảm biến chính là một "lịch sử trung bình" (HA) có điều kiện.

**Đánh giá.** Kiểm định Diebold–Mariano [9] so hai chuỗi sai số dự báo có tự tương quan. Bootstrap khối [10] cho khoảng tin cậy khi các mẫu liên tiếp phụ thuộc nhau. Dự báo conformal [11] cho khoảng dự báo có độ phủ đảm bảo dưới giả định hoán đổi được. Chọn mô hình hay epoch bằng tập test làm kết quả lạc quan một cách có hệ thống — chúng tôi đo trực tiếp hiệu ứng này ở mục 6.10.

## 3. Dữ liệu và bài toán

### 3.1 Phát biểu bài toán

Mạng đường là đồ thị G = (V, E, A) với N = |V| nút (cảm biến hoặc tuyến đường) và ma trận kề A ∈ ℝ^(N×N). Gọi xₜ ∈ ℝ^N là tốc độ tại mọi nút ở bước t. Cho L = 12 bước gần nhất (xₜ₋ₗ₊₁, …, xₜ), cần dự báo H bước tới (ŷₜ₊₁, …, ŷₜ₊H): H = 12 (5…60 phút) cho Los-loop và H = 4 (15…60 phút) cho SZ-taxi.

### 3.2 Hai bộ dữ liệu

*Bảng 1. Hai bộ dữ liệu (cùng tệp với mã của tác giả [1]). Tập test là 20% cuối theo thời gian.*

| Bộ dữ liệu | Nút | Bước | Thời gian | Tốc độ TB ± SD | Giá trị 0 | Cạnh / bậc TB | Cửa sổ train / val / test | Tầm dự báo H |
|---|---|---|---|---|---|---|---|---|
| Los-loop | 207 | 5 phút | 2012-03-01 → 2012-03-07 (2016 mốc) | 58.9 ± 12.5 | 0.0% | 2626 / 12.7 | 1388 / 190 / 393 | 12 bước (5…60 phút) |
| SZ-taxi | 156 | 15 phút | 2015-01-01 → 2015-01-31 (2976 mốc) | 12.2 ± 12.7 | 24.8% | 532 / 3.4 | 2068 / 294 / 593 | 4 bước (15…60 phút) |

**Los-loop** gồm 207 cảm biến vòng từ trên cao tốc Los Angeles, đo tốc độ (dặm/giờ, mph) mỗi 5 phút trong 7 ngày. Đồ thị đối xứng, trọng số theo khoảng cách. **SZ-taxi** gồm 156 tuyến đường ở Thâm Quyến, tốc độ ước lượng từ GPS taxi, bước 15 phút, trong 31 ngày. Đồ thị có hướng và nhị phân.

![Hình 1. Los-loop: tốc độ theo (cảm biến × thời gian). Các "sóng" kẹt xe xuất hiện đồng thời ở nhiều cảm biến vào giờ cao điểm ngày thường; hai ngày cuối tuần gần như không có.](figures/eda_heatmap_losloop.png)

Phân tích khám phá cho ba nhận xét định hướng thiết kế mô hình:

1. **Phụ thuộc thời gian mạnh nhưng ngắn.** Tự tương quan trung bình của Los-loop là 0.82 ở độ trễ 5 phút, 0.74 ở 15 phút, 0.50 ở 60 phút và 0.29 ở 120 phút. Cửa sổ 60 phút chứa phần lớn thông tin hữu ích. SZ-taxi chỉ đạt 0.41 ở 15 phút: chuỗi rất nhiễu, nên trung bình trượt sẽ là một baseline mạnh.
2. **Phụ thuộc không gian chủ yếu ở "mức", không ở "biến động".** Tương quan mức tốc độ giữa hai cảm biến Los-loop giảm từ 0.41 (kề trực tiếp) xuống 0.11 (cách ≥ 10 bước). Nhưng tương quan của *thay đổi* 5 phút giữa hai nút kề chỉ còn 0.066. Láng giềng cho biết tình trạng chung của khu vực, nhưng ít báo trước cú sốc kế tiếp, nên lợi ích kỳ vọng của đồ thị ở tầm ngắn là nhỏ.
3. **Chất lượng dữ liệu.** Los-loop chỉ có 5 ngày train (2 ngày là cuối tuần), nên mỗi khung giờ cao điểm ngày thường chỉ được thấy khoảng 3 lần, và mọi mô hình học "theo giờ" đều dễ quá khớp. 3.5% điểm nằm trên các đoạn nội suy tuyến tính, gồm một sự cố mất dữ liệu toàn mạng kéo dài 85 phút. Trên SZ-taxi, 24.8% giá trị bằng 0 nghĩa là "không có taxi đi qua", tức là dữ liệu thiếu, không phải kẹt xe (tỉ lệ 0 cao nhất lúc 5–7 giờ sáng). Vì vậy chúng tôi báo cáo SZ-taxi theo hai cách: trên mọi mục tiêu (như bài báo) và chỉ trên mục tiêu ≠ 0 (có ý nghĩa thực tế, là tiêu chí chính).

![Hình 2. Hồ sơ tốc độ trung bình theo giờ: Los-loop có hai đáy lúc 7–9h và 16–19h ngày thường. Điều này xác nhận mốc thời gian dựng lại và cho thấy đặc trưng giờ/thứ có ý nghĩa.](figures/eda_daily_profile.png)

![Hình 3. SZ-taxi: tốc độ thực tế (đen) và dự báo trước 15 phút của Graph WaveNet chạy GPU (xanh) ở 12 tuyến đầu tiên trên toàn tập test. Chuỗi nhiễu và nhiều giá trị 0 (ví dụ tuyến 90225) giải thích vì sao mọi mô hình chỉ hơn trung bình trượt vài phần trăm.](figures/sztaxi_gwnet_seed_2026_all_sensors/sensors_01.png)

## 4. Phương pháp

Hình 4 tóm tắt toàn bộ quy trình. Mọi mô hình nhận cùng các cửa sổ đầu vào (đã chuẩn hóa z-score theo từng cảm biến bằng thống kê của tập train), được chọn epoch bằng validation, và được chấm trên cùng các cửa sổ test.

![Hình 4. Quy trình thực nghiệm: từ dữ liệu, tiền xử lý, các họ mô hình, trộn theo tầm đến đánh giá. Mọi lựa chọn (epoch, cấu hình, trọng số và thành viên của bản trộn) chỉ dùng validation.](figures/paper_pipeline.png)

### 4.1 Baseline cổ điển

*Persistence* dự báo ŷₜ₊ₖ = xₜ — baseline tự nhiên nhất mà bài báo không đưa vào. *HA (TB cửa sổ)* dự báo bằng trung bình 12 bước đầu vào, đúng định nghĩa HA trong mã của tác giả. *HA theo giờ* lấy trung bình tốc độ của cùng khung giờ và cùng loại ngày trong tập train. *Hồi quy tuyến tính* (ridge) học từ 12 giá trị trễ của chính nút; nó thay cho SVR của bài báo.

### 4.2 GRU, GCN và T-GCN

Ma trận kề được chuẩn hóa **đúng như hàm `calculate_laplacian` trong mã gốc**:

$$ \hat{A} = \tilde{D}^{-1/2}\,(A + I)^{\top}\,\tilde{D}^{-1/2},\qquad \tilde{D}_{ii} = \sum_j (A + I)_{ij} \qquad (1) $$

Tệp `los_adj.csv` vốn đã có 1 trên đường chéo, nên trọng số self-loop thực tế là 2. Đồ thị có hướng của SZ-taxi được giữ nguyên, không đối xứng hóa. Ô T-GCN thay mỗi phép biến đổi tuyến tính của GRU bằng một phép tích chập đồ thị trên [xₜ, hₜ₋₁]:

$$ u_t = \sigma\left(\hat{A}\,[x_t,\, h_{t-1}]\,W_u + b_u\right),\qquad r_t = \sigma\left(\hat{A}\,[x_t,\, h_{t-1}]\,W_r + b_r\right) \qquad (2) $$

$$ c_t = \tanh\left(\hat{A}\,[x_t,\, r_t \odot h_{t-1}]\,W_c + b_c\right),\qquad h_t = u_t \odot h_{t-1} + (1 - u_t) \odot c_t \qquad (3) $$

Trạng thái ẩn cuối cùng đi qua một lớp tuyến tính để cho cả H bước dự báo. **GRU** là cùng ô đó với Â = I: một bộ trọng số dùng chung cho mọi nút, không dùng đồ thị. **GCN** gồm 2 lớp tích chập đồ thị trên cửa sổ đầu vào, không có hồi quy. Hidden = 64, L = 12, như bài báo.

![Hình 5. Trái: ô T-GCN — tích chập đồ thị Â[·]W nằm trong mỗi cổng. Phải: tỉ trọng giá trị của chính nút trong Âx trên 207 nút Los-loop. Với Â của tác giả, trung bình chỉ 32% (trung vị 26%); bản cài đặt đầu với self-loop = 1 chỉ 20%. Biến thể tách self/láng giềng giữ 100%.](figures/paper_tgcn_cell.png)

### 4.3 Các cải tiến trên GRU/T-GCN

- **Residual (R):** mô hình học phần thay đổi Δₖ và dự báo ŷₜ₊ₖ = xₜ + Δₖ. Persistence trở thành điểm xuất phát thay vì là thứ mô hình phải tự học lại.
- **Đặc trưng thời gian (T):** sin/cos của giờ trong ngày và của thứ trong tuần, ghép vào đầu vào ở mỗi bước. Ký hiệu GRU-RT, T-GCN-RT = residual + thời gian.
- **Tách self/láng giềng (S):** thay Â[x, h] bằng [x, h, Â[x, h]]W, tức một trọng số riêng cho chính nút, giống số hạng k = 0 của DCRNN. Ký hiệu T-GCN-RTS.
- **Hồ sơ theo giờ (P):** với mỗi cảm biến, tốc độ trung bình theo khung giờ và loại ngày, tính chỉ từ tập train. Mô hình nhận độ lệch hiện tại so với hồ sơ ở đầu vào, và "thay đổi hồ sơ dự kiến tới t + k" ở đầu ra. Ký hiệu GRU-RTP, T-GCN-RTSP.
- Các biến thể khác: đồ thị thích nghi, Huber loss, loss theo đơn vị gốc, self-loop = 1, Â = I. Chúng được thử một-thành-phần-một-lần ở mục 6.3.

### 4.4 Kiến trúc không gian–thời gian hiện đại

Chúng tôi cài đặt gọn nhưng trung thành bốn kiến trúc: **STID** [6], **DCRNN-lite** [4] (khuếch tán hai chiều K = 2), **Graph WaveNet** [5] (TCN giãn nở có cổng, khuếch tán theo P_f và P_b, đồ thị thích nghi, skip connection) và **STAEformer** [7]. Mỗi kiến trúc có cỡ *gọn* (vừa với CPU 4 nhân) và cỡ *đầy đủ* theo bài gốc. Graph WaveNet và STAEformer ở cả hai cỡ, có và không residual, được chạy trên GPU (7 cấu hình × 3 seed × 2 bộ dữ liệu = 42 run). Bảng 2 liệt kê các mô hình.

*Bảng 2. Các họ mô hình và số tham số trên Los-loop (gọn / đầy đủ).*

| Mô hình | Nguồn | Tham số (Los-loop) | Chạy trên | Ý chính |
|---|---|---|---|---|
| Persistence, HA, HA theo giờ, hồi quy | baseline cổ điển | — | CPU | không học / bình phương tối thiểu |
| GRU | bài báo (Cho 2014) | 13,644 | CPU | một bộ trọng số chung cho mọi nút |
| GCN | bài báo (Kipf 2017) | — | CPU | 2 lớp, chỉ không gian |
| T-GCN | bài báo (Zhao 2019) — baseline gốc | 13,452 | CPU | GC trong cổng GRU |
| GRU-RT, T-GCN-RT | cải tiến (mục 3.3) | 14,412 / 14,220 | CPU | residual + giờ/thứ |
| T-GCN tách self | cải tiến (mục 3.3) | 25,932 | CPU | [x, Âx]W |
| GRU-RTP, T-GCN-RTSP | cải tiến (mục 3.3) | 14,748 / 27,996 | CPU | + hồ sơ theo giờ |
| STID | Shao 2022 | 117,100 | CPU | MLP + embedding nút/giờ/thứ |
| DCRNN-lite | Li 2018 | 67,212 | CPU | GRU khuếch tán 2 chiều, K = 2 |
| Graph WaveNet (gọn / đầy đủ) | Wu 2019 | 165,624 / 301,048 | CPU + GPU | TCN giãn nở + GCN + đồ thị thích nghi |
| STAEformer (gọn / đầy đủ) | Liu 2023 | 283,484 / 1,258,932 | GPU | Transformer thời gian + không gian |
| LightGBM | Ke 2017 | — | CPU | ~50 đặc trưng, 1 mô hình / tầm |

### 4.5 LightGBM với đặc trưng không gian–thời gian

Mỗi tầm k có một mô hình cây tăng cường riêng, học Δₖ = yₜ₊ₖ − xₜ (residual) trên dữ liệu chuẩn hóa. Khoảng 50 đặc trưng chia sáu nhóm: (a) lịch sử của chính nút: độ trễ, hiệu, thống kê trượt; (b) láng giềng: Âx, độ lệch so với láng giềng; (c) trạng thái toàn mạng; (d) lịch: giờ, thứ, cuối tuần; (e) hồ sơ theo giờ của cảm biến: giá trị hồ sơ, độ lệch hiện tại, thay đổi hồ sơ dự kiến tới t + k; (f) đặc tính tĩnh của cảm biến. Số cây được dừng sớm theo validation riêng cho từng tầm. Phiên bản v2 thêm các đặc trưng bất thường của láng giềng và của toàn mạng; số lá (31/63/127) và tốc độ học được chọn theo validation.

### 4.6 Trộn theo tầm dự báo

Với M mô hình thành viên (mỗi thành viên là trung bình dự báo của các seed của nó), dự báo trộn ở tầm k là:

$$ \hat{y}_{t+k} = \sum_{m=1}^{M} w_{mk}\,\hat{y}^{(m)}_{t+k},\qquad w_{mk} \geq 0,\quad \sum_{m} w_{mk} = 1 \qquad (4) $$

Trọng số wₘₖ được tìm trên lưới đơn hình bước 0.05 sao cho MSE trên **validation** nhỏ nhất. Bài toán có lời giải đóng qua ma trận Gram G = PPᵀ/n, nên duyệt được cả 53 130 tổ hợp khi M = 6. *Bộ thành viên* cũng là một lựa chọn mô hình, nên chúng tôi chọn nó bằng kiểm định chéo hai nửa trên validation: học trọng số trên nửa đầu, chấm trên nửa sau, rồi đảo lại. Tập test không tham gia bất kỳ lựa chọn nào.

## 5. Thiết kế thực nghiệm

### 5.1 Hai giao thức

*Bảng 3. Giao thức của tác giả và giao thức nghiêm ngặt của chúng tôi.*

| | Giao thức của tác giả (`--protocol paper`) | Giao thức nghiêm ngặt (dùng cho mọi so sánh) |
|---|---|---|
| Chia dữ liệu | 80% train / 20% test, không có validation | 70 / 10 / 20 theo thời gian |
| Chuẩn hóa | chia cho max của *toàn bộ* chuỗi (lộ thông tin test) | z-score từng cảm biến, chỉ dùng thống kê train |
| Chọn epoch | epoch có RMSE **test** nhỏ nhất | epoch có MSE **validation** nhỏ nhất, dừng sớm (patience 20) |
| Huấn luyện | Adam, lr 10⁻³ cố định, 3000 epoch | Adam, lr 2·10⁻³, cosine, ≤ 120 epoch, weight decay 10⁻⁴ |
| Báo cáo "15/30/45/60 phút" | sai số **gộp** các bước 1…k | sai số **tại đúng** bước k; kèm bản gộp để so với bài báo |
| Số lần chạy | 1 | 3 seed (42, 123, 2026), báo cáo TB ± độ lệch chuẩn |


### 5.2 Chỉ số đánh giá

Với S cửa sổ test và N nút, sai số tại tầm k là:

$$ \mathrm{RMSE}_k = \sqrt{\frac{1}{SN}\sum_{s,i}\left(y_{s,k,i} - \hat{y}_{s,k,i}\right)^2},\qquad \mathrm{MAE}_k = \frac{1}{SN}\sum_{s,i}\left|y_{s,k,i} - \hat{y}_{s,k,i}\right| \qquad (5) $$

"TB 12 tầm" là RMSE/MAE gộp mọi bước. Để so với Bảng 1 của bài báo, chúng tôi cũng tính các chỉ số *kiểu bài báo* trên ma trận Y₁..ₖ gồm các bước 1…k:

$$ \mathrm{Accuracy} = 1 - \frac{\Vert Y - \hat{Y}\Vert_F}{\Vert Y\Vert_F},\qquad R^2 = 1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2} \qquad (6) $$

Accuracy và R² phụ thuộc vào chính tập test (qua ‖Y‖ và phương sai), nên chúng chỉ so được chặt chẽ khi dùng cùng tập test. Trên SZ-taxi, tiêu chí chính tính trên mục tiêu ≠ 0.

### 5.3 Kiểm định thống kê

Hai mô hình được so trên *cùng* các cửa sổ test. Chuỗi chênh lệch sai số bình phương theo từng cửa sổ dₛ = e²_A,ₛ − e²_B,ₛ được kiểm định Diebold–Mariano [9], với phương sai dài hạn Newey–West có độ trễ bằng một khối (1 giờ). Khoảng tin cậy 95% của ΔRMSE lấy từ bootstrap khối di động [10] với 4 000 lần lặp. Khi so với baseline (mục 6.7), mỗi mô hình được biểu diễn bằng *dự báo trung bình 3 seed*. Ở các bảng độ ổn định, chúng tôi báo cáo trung bình ± độ lệch chuẩn của *từng seed*.

### 5.4 Cài đặt

Cài đặt bằng PyTorch; LightGBM 4.x. Các run cỡ gọn chạy trên CPU 4 nhân. 42 run Graph WaveNet/STAEformer chạy trên GPU (CUDA) bằng đúng mã và đúng giao thức, qua `python run_suite.py --groups modern_gpu`. Batch 32, MSE trên dữ liệu chuẩn hóa, gradient clipping 5. Ngoài những gì nêu ở Bảng 3, mọi siêu tham số giữ như bài báo (L = 12, hidden 64), trừ phần tinh chỉnh ở mục 6.3.

### 5.5 Kiểm tra toàn vẹn các run GPU

Các run GPU được chạy trên một máy khác, nên trước khi dùng chúng tôi kiểm tra từng run (`analysis/verify_gpu_runs.py`). Năm điều được kiểm tra: (1) giao thức trong `config.json` giống hệt các mô hình khác; (2) các cửa sổ test (giá trị thật và chỉ số thời gian) trùng với của baseline persistence; (3) chỉ số tính lại từ tệp dự báo khớp với `metrics.json` và với bảng số đã gửi trước đó; (4) epoch được lưu đúng là cực tiểu của loss validation, và việc dừng sớm diễn ra đúng `patience` epoch sau đó; (5) checkpoint nạp lại trên CPU cho lại đúng dự báo đã lưu.

*Bảng 4. Kết quả kiểm tra 42 run GPU: mọi điều kiện đều đạt. Sai khác còn lại là sai số làm tròn của phép tính dấu phẩy động giữa GPU và CPU.*

| Bộ dữ liệu | Run | Giao thức giống mọi mô hình khác | Cùng cửa sổ test | Chỉ số tính lại − metrics.json | metrics.json − bảng đã gửi | Dừng sớm đúng quy tắc | Checkpoint chạy lại trên CPU − dự báo đã lưu |
|---|---|---|---|---|---|---|---|
| Los-loop | 21 | 21/21 | 21/21 | 0 | ≤ 9e-16 | 21/21 | ≤ 1e-04 mph |
| SZ-taxi | 21 | 21/21 | 21/21 | 0 | 0 | 21/21 | ≤ 4e-05 mph |

## 6. Kết quả

### 6.1 Tái lập bài báo (Q1)

Bảng 5 so các mô hình theo đúng cách tính của bài báo. Mỗi ô ghi RMSE / MAE / Accuracy / R², và mọi số tốt hơn T-GCN của bài báo được in đậm.

*Bảng 5. Los-loop theo cách tính của bài báo. Hàng "bài báo" chép từ Bảng 1 của [1] (chọn epoch theo test); hàng "chúng tôi" dùng giao thức nghiêm ngặt.*

| Mô hình | nguồn | 15 phút | 30 phút | 45 phút | 60 phút |
|---|---|---|---|---|---|
| HA (TB cửa sổ) | bài báo | 7.443 / 4.014 / 0.873 / 0.712 | 7.443 / 4.014 / 0.873 / 0.712 | 7.443 / **4.014** / 0.873 / 0.712 | 7.443 / **4.014** / 0.873 / 0.712 |
| HA (TB cửa sổ) | chúng tôi | 7.494 / 3.974 / 0.872 / 0.708 | 8.308 / 4.367 / 0.858 / 0.641 | 9.040 / 4.738 / 0.846 / 0.574 | 9.713 / 5.095 / 0.835 / 0.508 |
| Hồi quy tuyến tính (SVR) | bài báo | 6.008 / 3.728 / 0.898 / 0.812 | 6.959 / **3.725** / 0.881 / 0.749 | 7.750 / 4.129 / 0.868 / 0.690 | 8.439 / **4.504** / 0.856 / 0.634 |
| Hồi quy tuyến tính | chúng tôi | 5.489 / **3.176** / 0.906 / 0.843 | 6.520 / **3.704** / 0.889 / 0.779 | 7.301 / 4.138 / 0.876 / 0.722 | 7.944 / **4.514** / 0.865 / 0.671 |
| GCN | bài báo | 7.792 / 5.353 / 0.867 / 0.684 | 8.335 / 5.612 / 0.858 / 0.640 | 8.804 / 5.953 / 0.850 / 0.600 | 9.266 / 6.289 / 0.842 / 0.558 |
| GCN | chúng tôi | 7.633 / 4.743 / 0.870 / 0.697 | 7.959 / 4.949 / 0.864 / 0.670 | 8.286 / 5.152 / 0.859 / 0.642 | 8.606 / 5.345 / 0.853 / 0.614 |
| GRU | bài báo | 5.218 / **3.060** / 0.911 / 0.858 | 6.280 / **3.651** / 0.893 / 0.796 | 7.034 / **4.091** / 0.880 / 0.745 | 7.662 / **4.519** / 0.869 / 0.698 |
| GRU | chúng tôi | 5.217 / **2.965** / 0.911 / 0.858 | 6.181 / **3.443** / 0.895 / 0.801 | 6.899 / **3.833** / 0.883 / 0.752 | 7.495 / **4.175** / 0.872 / 0.707 |
| T-GCN — *baseline* | bài báo | 5.126 / 3.180 / 0.913 / 0.863 | 6.060 / 3.747 / 0.897 / 0.810 | 6.707 / 4.116 / 0.886 / 0.768 | 7.268 / 4.602 / 0.876 / 0.728 |
| T-GCN | chúng tôi | 5.552 / 3.361 / 0.905 / 0.840 | 6.363 / 3.749 / 0.892 / 0.789 | 6.996 / **4.082** / 0.881 / 0.745 | 7.516 / **4.371** / 0.872 / 0.706 |
| Naive (giữ giá trị cuối) | chúng tôi | 5.558 / **3.149** / 0.905 / 0.839 | 6.710 / **3.628** / 0.886 / 0.766 | 7.621 / **4.033** / 0.870 / 0.698 | 8.418 / **4.408** / 0.857 / 0.631 |
| GRU-RT (GRU + residual + thời gian) | chúng tôi | 5.135 / **3.052** / 0.913 / 0.863 | **5.958** / **3.472** / **0.899** / **0.815** | **6.529** / **3.791** / **0.889** / **0.778** | **6.981** / **4.065** / **0.881** / **0.746** |
| Ensemble GRU-RT (3 seed) | chúng tôi | **5.090** / **3.008** / 0.913 / **0.865** | **5.905** / **3.425** / **0.899** / **0.819** | **6.466** / **3.740** / **0.890** / **0.782** | **6.911** / **4.012** / **0.882** / **0.751** |

*Số in đậm = tốt hơn T-GCN trong Bảng 1 của bài báo (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; RMSE, MAE thấp hơn và Accuracy, R² cao hơn là tốt hơn.*

- **GRU tái lập đúng bài báo:** RMSE "15 phút" 5.217 so với 5.218, và MAE của chúng tôi còn thấp hơn.
- **T-GCN thì không:** 5.552 so với 5.126 ở "15 phút". Để tách ảnh hưởng của giao thức, chúng tôi chạy lại GRU và T-GCN *đúng giao thức của tác giả* (Bảng 6, Hình 6). Dưới giao thức này, T-GCN vẫn đang hội tụ ở epoch 300 (6.01 → 5.52 → 5.36 qua các epoch 100/200/300), nên phần lớn khoảng cách đến từ ngân sách huấn luyện (3000 epoch) và từ việc chọn epoch theo test. Ở cùng ngân sách, T-GCN chưa vượt GRU.
- **Hai dòng tự nó là phản biện:** chính GRU của bài báo, và persistence (không học gì), đều có MAE thấp hơn T-GCN của bài báo ở cả 4 tầm.

*Bảng 6. Tái lập đúng giao thức của tác giả ("15 phút", 300 epoch cho Los-loop, 150 cho SZ-taxi).*

| Bộ dữ liệu | Mô hình | epoch train | Chúng tôi (RMSE / MAE) | Bài báo (RMSE / MAE) | Accuracy / R² — chúng tôi | Accuracy / R² — bài báo |
|---|---|---|---|---|---|---|
| losloop | Naive (giữ giá trị cuối) | — | 5.543 / **3.156** | — (không báo cáo) | — | — |
| losloop | HA (TB cửa sổ) | — | 7.475 / 3.972 | 7.443 / 4.014 | — | — |
| losloop | GRU | 300 (tốt nhất: 297) | 5.233 / **2.974** | 5.218 / **3.060** | 0.911 / 0.857 | 0.911 / 0.858 |
| losloop | T-GCN | 300 (tốt nhất: 297) | 5.356 / 3.247 | 5.126 / 3.180 *(baseline)* | 0.909 / 0.851 | 0.913 / 0.863 *(baseline)* |
| sztaxi | Naive (giữ giá trị cuối) | — | 5.260 / 3.317 | — (không báo cáo) | — | — |
| sztaxi | HA (TB cửa sổ) | — | 4.174 / 2.739 | 7.920 / 5.497 | — | — |
| sztaxi | GRU | 150 (tốt nhất: 150) | 4.104 / 2.741 | 4.048 / **2.681** | 0.714 / 0.846 | 0.718 / 0.850 |
| sztaxi | T-GCN | 150 (tốt nhất: 150) | 4.404 / 3.074 | 3.916 / 2.706 *(baseline)* | 0.693 / 0.822 | 0.731 / 0.854 *(baseline)* |

*Số in đậm = tốt hơn T-GCN trong bài báo, cùng bộ dữ liệu, "15 phút" (ô đánh dấu baseline) ở cùng cột, so ở đúng số chữ số hiển thị; RMSE, MAE thấp hơn và Accuracy, R² cao hơn là tốt hơn.*

![Hình 6. RMSE test theo epoch dưới giao thức của tác giả. Đường chấm: con số trong bài báo; đường gạch: persistence trên đúng các cửa sổ test đó.](figures/paper_protocol_curves.png)

### 6.2 T-GCN có tốt hơn GRU không? (Q2)

*Bảng 7. Giai đoạn 2: T-GCN trên cùng dữ liệu, cùng cách chia (Los-loop, 3 seed). Số in đậm tốt hơn T-GCN gốc.*

| Mô hình | seed | RMSE TB 12 tầm | MAE TB 12 tầm | 5 phút | 15 phút | 30 phút | 60 phút |
|---|---|---|---|---|---|---|---|
| Persistence (giữ giá trị cuối) | 1 | 8.418 | 4.408 | **4.45** / **2.69** | 6.45 / **3.56** | 8.22 / 4.37 | 10.85 / 5.77 |
| GCN | 3 | 8.606 ± 0.009 | 5.345 ± 0.009 | 7.42 / 4.60 | 7.85 / 4.89 | 8.48 / 5.30 | 9.69 / 6.04 |
| GRU | 3 | **7.495** ± 0.006 | **4.175** ± 0.023 | **4.24** / **2.53** | **6.00** / **3.36** | **7.44** / **4.18** | 9.32 / **5.38** |
| T-GCN gốc — *baseline* | 3 | 7.516 ± 0.031 | 4.371 ± 0.037 | 4.86 / 3.04 | 6.16 / 3.67 | 7.47 / 4.36 | 9.13 / 5.39 |

*(ô "5 phút … 60 phút" = RMSE / MAE tại đúng bước đó)*

*Số in đậm = tốt hơn T-GCN gốc (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

**Không.** Chênh lệch RMSE TB 12 tầm giữa T-GCN và GRU là +0.02 (KTC 95% [−0.12; +0.15], p = 0.76), và MAE của GRU thấp hơn rõ (4.18 so với 4.37). Có một điểm giao nhau theo tầm: ở 5 phút T-GCN kém cả persistence (4.86 so với 4.45), còn ở 45–60 phút T-GCN nhỉnh hơn GRU (60 phút: 9.13 so với 9.32).

**Cơ chế.** Theo (1), giá trị mà nút i "thấy" là Σⱼ Âᵢⱼxⱼ. Với chuẩn hóa của tác giả, phần dành cho chính nút trung bình chỉ 32% (Hình 5). Muốn dự báo yₜ₊₁ ≈ xₜ, mạng phải tự "gỡ trộn" 68% còn lại, điều mà một phép biến đổi dùng chung cho mọi nút không làm chính xác được. Bốn bằng chứng độc lập ủng hộ giả thuyết này:

1. **Liều–đáp ứng** (cùng seed 42): tăng self-loop từ 1 lên 2 (tỉ trọng 20% → 32%) đưa RMSE 5 phút của T-GCN từ 5.96 xuống 4.84. Tách hẳn self (tỉ trọng 100%) đưa xuống 4.23, bằng GRU.
2. **Permutation importance** (Hình 7): T-GCN dùng lịch sử của chính nút ít hơn hẳn các mô hình khác (ΔRMSE 3.6 so với 6.6 của GRU), và là mô hình duy nhất dựa nhiều vào láng giềng.
3. **Chữ ký theo tầm:** kém ở tầm ngắn (cần giá trị hiện tại chính xác), tốt hơn ở tầm xa (cần xu hướng khu vực). Đó đúng là hành vi của một bộ lọc thông thấp không gian.
4. **Sửa đúng chỗ thì hết lỗi:** chỉ thay Âx bằng [x, Âx]W, T-GCN đạt 7.295 ± 0.060, tốt hơn GRU có ý nghĩa (p = 0.010) và tốt hơn T-GCN gốc (p < 0.001). Thông tin láng giềng có giá trị thật; vấn đề nằm ở *cách trộn*.

![Hình 7. Permutation importance trên tập test Los-loop. Trái: từng độ trễ. Phải: từng nguồn thông tin. T-GCN gốc (cam) dùng lịch sử chính nút ít nhất và láng giềng nhiều nhất.](figures/fi_importance_losloop.png)

### 6.3 Cải tiến và nghiên cứu cắt bỏ (Q3)

Bảng 8 thêm hoặc bỏ từng thành phần trên T-GCN, cùng seed 42.

*Bảng 8. Ablation trên Los-loop (seed 42). Số in đậm tốt hơn T-GCN gốc.*

| Cấu hình (seed 42) | RMSE TB | MAE TB | 15 phút | 60 phút | ΔRMSE vs T-GCN | ΔMAE vs T-GCN | epoch chọn |
|---|---|---|---|---|---|---|---|
| GRU (không đồ thị) | 7.488 | **4.169** | **5.99** / **3.35** | 9.31 / 5.38 | +0.1% | -3.9% | 101 |
| T-GCN (gốc) — *baseline* | 7.482 | 4.336 | 6.15 / 3.65 | 9.07 / 5.35 | — | — | 65 |
| T-GCN, self-loop = 1 (bản cài đặt đầu) | 7.932 | 4.740 | 6.82 / 4.16 | 9.29 / 5.58 | +6.0% | +9.3% | 85 |
| + thời gian | **7.229** | 4.472 | 6.21 / 3.86 | **8.53** / **5.33** | -3.4% | +3.1% | 25 |
| + residual | **7.475** | **4.307** | **6.02** / **3.55** | 9.23 / 5.44 | -0.1% | -0.7% | 65 |
| + tách self/láng giềng | **7.364** | **4.145** | **5.88** / **3.36** | 9.07 / **5.27** | -1.6% | -4.4% | 64 |
| + residual + thời gian (T-GCN-RT) | **7.350** | **4.324** | **6.13** / **3.61** | **8.83** / 5.35 | -1.8% | -0.3% | 33 |
| T-GCN-RT bỏ đồ thị (Â = I) | **7.090** | **4.192** | **5.87** / **3.47** | **8.58** / **5.25** | -5.2% | -3.3% | 23 |
| GRU + residual + thời gian | **7.045** | **4.080** | **5.88** / **3.44** | **8.49** / **5.09** | -5.8% | -5.9% | 33 |
| T-GCN-RT + tách self/láng giềng | **7.172** | **4.127** | **5.89** / **3.47** | **8.72** / **5.12** | -4.1% | -4.8% | 18 |
| T-GCN-RT + đồ thị thích nghi (T-GCN+) | **7.369** | **4.308** | **6.07** / **3.63** | **8.88** / **5.31** | -1.5% | -0.6% | 44 |
| T-GCN-RT + Huber loss | **7.390** | **4.141** | **6.07** / **3.50** | **8.99** / **5.06** | -1.2% | -4.5% | 41 |
| T-GCN-RT + loss đơn vị gốc | **7.398** | 4.338 | **6.11** / **3.56** | **8.94** / 5.47 | -1.1% | +0.0% | 18 |
| GRU-RT + loss đơn vị gốc | **6.938** | **4.032** | **5.78** / **3.37** | **8.36** / **5.01** | -7.3% | -7.0% | 35 |

*Số in đậm = tốt hơn T-GCN gốc cùng seed 42 (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

- **Residual sửa tầm ngắn, đặc trưng thời gian sửa tầm dài.** Residual đưa RMSE 5 phút từ 4.84 xuống 4.33. Đặc trưng thời gian đưa RMSE 60 phút từ 9.07 xuống 8.53. Kết hợp cả hai (RT) lấy được lợi ích ở cả hai đầu.
- **Đồ thị gây hại khi đã có RT, trừ khi tách self:** T-GCN-RT bỏ đồ thị (Â = I) tốt hơn có đồ thị (7.09 so với 7.35). T-GCN-RT tách self thì lấy lại lợi thế (7.17).
- **Một seed không đủ để kết luận:** loss theo đơn vị gốc cải thiện GRU-RT ở seed 42 nhưng không lặp lại qua 3 seed (7.14 ± 0.24 so với 6.98 ± 0.06).
- **Siêu tham số không phải đòn bẩy chính** (Bảng 9): cửa sổ L ∈ {6, 12, 24} và hidden ∈ {32, 64, 100} chỉ thay đổi RMSE ≤ 1.3%, so với −7% của GRU-RT so với GRU.

*Bảng 9. Cửa sổ đầu vào và số hidden units (seed 42).*

| Cấu hình (seed 42) | tham số | RMSE TB | MAE TB | 15 phút | 60 phút | epoch chọn | thời gian train (phút) |
|---|---|---|---|---|---|---|---|
| T-GCN, L = 12, hidden = 64 (mặc định) — *baseline* | 13,452 | 7.482 | 4.336 | 6.15 / 3.65 | 9.07 / 5.35 | 65 | 20 |
| T-GCN, L = 6 (30 phút) | 13,452 | 7.578 | 4.451 | **6.14** / 3.68 | 9.29 / 5.56 | 105 | 25 |
| T-GCN, L = 24 (120 phút) | 13,452 | 7.483 | 4.404 | 6.17 / 3.72 | **9.02** / 5.38 | 47 | 35 |
| T-GCN, hidden = 32 | 3,660 | **7.466** | 4.370 | **6.14** / 3.67 | 9.08 / 5.38 | 117 | 15 |
| T-GCN, hidden = 100 | 31,812 | 7.533 | 4.431 | 6.16 / 3.68 | 9.17 / 5.53 | 56 | 35 |
| T-GCN-RT, L = 12 | 14,220 | **7.350** | **4.324** | **6.13** / **3.61** | **8.83** / 5.35 | 33 | 13 |
| T-GCN-RT, L = 6 | 14,220 | **7.272** | 4.382 | **6.03** / **3.63** | **8.80** / 5.48 | 55 | 10 |
| T-GCN-RT, L = 24 | 14,220 | 7.526 | 4.384 | 6.15 / **3.62** | 9.12 / 5.44 | 35 | 27 |

*Số in đậm = tốt hơn T-GCN gốc mặc định cùng seed 42 (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

![Hình 8. Đóng góp của từng thành phần: thay đổi % RMSE/MAE so với T-GCN gốc (TB 12 tầm, seed 42).](figures/ablation_losloop.png)

### 6.4 Kiến trúc hiện đại, trên CPU và GPU (Q4)

Bảng 10 và 11 tổng hợp 7 cấu hình chạy trên GPU, so với T-GCN gốc. Bảng đầy đủ mọi mô hình nằm ở Phụ lục C.

*Bảng 10. Los-loop: các cấu hình chạy trên GPU (3 seed mỗi cấu hình).*

| Cấu hình | tham số | epoch chọn | RMSE | MAE | 15 phút | 60 phút | Δ RMSE |
|---|---|---|---|---|---|---|---|
| T-GCN gốc (tái lập, CPU) — *baseline* | 13,452 | — | 7.516 ± 0.031 | 4.371 ± 0.037 | 6.16 / 3.67 | 9.13 / 5.39 | — |
| Graph WaveNet (gọn) | 165,624 | 9–13 | **6.693** ± 0.061 | **3.904** ± 0.051 | **5.65** / **3.35** | **8.03** / **4.71** | -11.0% |
| Graph WaveNet + res (gọn) | 165,624 | 7–10 | **6.565** ± 0.052 | **3.741** ± 0.041 | **5.58** / **3.23** | **7.78** / **4.49** | -12.7% |
| Graph WaveNet (đầy đủ) | 301,048 | 9–15 | **6.752** ± 0.165 | **3.894** ± 0.138 | **5.68** / **3.36** | **8.02** / **4.64** | -10.2% |
| Graph WaveNet + res (đầy đủ) | 301,048 | 11–21 | **6.685** ± 0.129 | **3.736** ± 0.062 | **5.63** / **3.22** | **7.93** / **4.46** | -11.1% |
| STAEformer (gọn) | 283,484 | 5–14 | 7.628 ± 0.533 | **4.261** ± 0.365 | 6.44 / 3.73 | **8.95** / **4.91** | +1.5% |
| STAEformer (đầy đủ) | 1,258,932 | 7–12 | **7.220** ± 0.431 | **4.051** ± 0.173 | 6.20 / **3.55** | **8.45** / **4.74** | -3.9% |
| STAEformer + res (đầy đủ) | 1,258,932 | 2–15 | **7.418** ± 0.654 | **4.190** ± 0.297 | **6.10** / **3.53** | **8.89** / **5.12** | -1.3% |

*RMSE, MAE: trung bình 12 tầm ± độ lệch chuẩn 3 seed; "15 phút", "60 phút" = RMSE / MAE tại đúng bước đó.*

*Số in đậm = tốt hơn T-GCN gốc tái lập, TB 3 seed (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

*Bảng 11. SZ-taxi: các cấu hình chạy trên GPU.*

| Cấu hình | tham số | epoch chọn | RMSE ≠0 | MAE ≠0 | RMSE | MAE | 15 phút | 60 phút | Δ RMSE |
|---|---|---|---|---|---|---|---|---|---|
| T-GCN gốc (tái lập, CPU) — *baseline* | 12,932 | — | 4.694 ± 0.004 | 3.346 ± 0.004 | 4.225 ± 0.005 | 2.825 ± 0.005 | 4.16 / 2.78 | 4.29 / 2.86 | — |
| Graph WaveNet (gọn) | 162,548 | 33–47 | **4.428** ± 0.011 | **3.131** ± 0.008 | **4.019** ± 0.006 | **2.680** ± 0.007 | **3.97** / **2.64** | **4.05** / **2.70** | -5.7% |
| Graph WaveNet + res (gọn) | 162,548 | 44–71 | **4.464** ± 0.015 | **3.146** ± 0.011 | **4.034** ± 0.017 | **2.669** ± 0.013 | **3.98** / **2.63** | **4.08** / **2.70** | -4.9% |
| Graph WaveNet (đầy đủ) | 295,924 | 26–31 | **4.436** ± 0.013 | **3.133** ± 0.007 | **4.022** ± 0.010 | **2.677** ± 0.003 | **3.97** / **2.64** | **4.06** / **2.71** | -5.5% |
| Graph WaveNet + res (đầy đủ) | 295,924 | 27–35 | **4.460** ± 0.003 | **3.143** ± 0.002 | **4.024** ± 0.009 | **2.650** ± 0.018 | **3.97** / **2.61** | **4.07** / **2.69** | -5.0% |
| STAEformer (gọn) | 253,140 | 19–25 | **4.443** ± 0.016 | **3.139** ± 0.009 | **4.029** ± 0.018 | **2.689** ± 0.030 | **3.98** / **2.66** | **4.07** / **2.72** | -5.3% |
| STAEformer (đầy đủ) | 1,190,764 | 18–25 | **4.445** ± 0.012 | **3.141** ± 0.005 | **4.031** ± 0.008 | **2.691** ± 0.021 | **3.99** / **2.66** | **4.07** / **2.71** | -5.3% |
| STAEformer + res (đầy đủ) | 1,190,764 | 11–20 | **4.460** ± 0.011 | **3.152** ± 0.007 | **4.034** ± 0.009 | **2.686** ± 0.008 | **3.98** / **2.65** | **4.08** / **2.72** | -5.0% |

*RMSE, MAE: trung bình 4 tầm (cột "≠0": chỉ mục tiêu khác 0, tiêu chí chính của SZ-taxi; hai cột kế: mọi mục tiêu); "15 phút", "60 phút" = RMSE / MAE tại đúng bước đó, mọi mục tiêu; Δ RMSE trên mục tiêu ≠ 0.*

*Số in đậm = tốt hơn T-GCN gốc tái lập, TB 3 seed (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

Các kiểm định cặp trả lời từng câu hỏi cụ thể:

*Bảng 12. Los-loop: kiểm định cặp cho các câu hỏi về phần cứng, kích thước và residual.*

| Câu hỏi | A | B | RMSE A / B | ΔRMSE (A−B) | KTC 95% | DM | Kết luận |
|---|---|---|---|---|---|---|---|
| Cùng mô hình, khác máy (GPU so với CPU) | Graph WaveNet + res (GPU) | Graph WaveNet + res (CPU) | 6.466 / 6.462 | +0.003 | [−0.099; +0.091] | 0.948 | không khác biệt |
| Residual trên Graph WaveNet (GPU) | Graph WaveNet + res (GPU) | Graph WaveNet (GPU) | 6.466 / 6.527 | −0.061 | [−0.142; +0.023] | 0.166 | không khác biệt |
| Cỡ đầy đủ so với cỡ gọn (Graph WaveNet + res) | Graph WaveNet đầy đủ + res (GPU) | Graph WaveNet + res (GPU) | 6.490 / 6.466 | +0.024 | [−0.068; +0.122] | 0.622 | không khác biệt |
| Cỡ đầy đủ so với cỡ gọn (STAEformer) | STAEformer đầy đủ (GPU) | STAEformer (GPU) | 6.662 / 7.025 | **−0.363** | [−0.558; −0.187] | < 0.001 | A tốt hơn |
| STAEformer cỡ đầy đủ so với baseline gốc | STAEformer đầy đủ (GPU) | T-GCN gốc | 6.662 / 7.484 | **−0.822** | [−1.231; −0.475] | < 0.001 | A tốt hơn |
| Graph WaveNet + res (GPU) so với baseline gốc | Graph WaveNet + res (GPU) | T-GCN gốc | 6.466 / 7.484 | **−1.018** | [−1.452; −0.656] | < 0.001 | A tốt hơn |
| Graph WaveNet + res (GPU) so với LightGBM | Graph WaveNet + res (GPU) | LightGBM | 6.466 / 6.438 | +0.028 | [−0.177; +0.288] | 0.823 | không khác biệt |
| Trộn mới (có thành viên GPU) so với trộn cũ | Trộn mới | Trộn cũ | 6.174 / 6.190 | −0.016 | [−0.037; +0.003] | 0.096 | không khác biệt |
| Mô hình cuối so với baseline gốc | Mô hình cuối | T-GCN gốc | 6.174 / 7.484 | **−1.310** | [−1.817; −0.911] | < 0.001 | A tốt hơn |

*Dự báo của mỗi mô hình = trung bình 3 seed; RMSE trên mọi mục tiêu; KTC: bootstrap khối 1 giờ; in đậm: A tốt hơn B có ý nghĩa (p < 0.05).*

*Bảng 13. SZ-taxi: kiểm định cặp.*

| Câu hỏi | A | B | RMSE A / B | ΔRMSE (A−B) | KTC 95% | DM | Kết luận |
|---|---|---|---|---|---|---|---|
| Graph WaveNet (GPU) so với STID | Graph WaveNet (GPU) | STID | 4.421 / 4.426 | −0.006 | [−0.019; +0.008] | 0.413 | không khác biệt |
| STAEformer (GPU) so với STID | STAEformer (GPU) | STID | 4.412 / 4.426 | **−0.015** | [−0.024; −0.005] | 0.003 | A tốt hơn |
| Residual trên Graph WaveNet (GPU) | Graph WaveNet + res (GPU) | Graph WaveNet (GPU) | 4.451 / 4.421 | +0.030 | [+0.021; +0.040] | < 0.001 | B tốt hơn |
| Cỡ đầy đủ so với cỡ gọn (Graph WaveNet) | Graph WaveNet đầy đủ (GPU) | Graph WaveNet (GPU) | 4.428 / 4.421 | +0.007 | [+0.001; +0.013] | 0.022 | B tốt hơn |
| Graph WaveNet (GPU) so với LightGBM | Graph WaveNet (GPU) | LightGBM | 4.421 / 4.501 | **−0.080** | [−0.095; −0.064] | < 0.001 | A tốt hơn |
| Graph WaveNet (GPU) so với baseline gốc | Graph WaveNet (GPU) | T-GCN gốc | 4.421 / 4.706 | **−0.285** | [−0.304; −0.267] | < 0.001 | A tốt hơn |
| Trộn mới (có thành viên GPU) so với trộn cũ | Trộn mới | Trộn cũ | 4.382 / 4.420 | **−0.038** | [−0.044; −0.032] | < 0.001 | A tốt hơn |
| Mô hình cuối so với baseline gốc | Mô hình cuối | T-GCN gốc | 4.382 / 4.706 | **−0.324** | [−0.345; −0.304] | < 0.001 | A tốt hơn |

*Dự báo của mỗi mô hình = trung bình 3 seed; RMSE trên mục tiêu ≠ 0; KTC: bootstrap khối 1 giờ; in đậm: A tốt hơn B có ý nghĩa (p < 0.05).*

Năm kết luận rút ra:

1. **Kết quả tái lập được giữa hai máy.** Graph WaveNet + residual cho 6.565 ± 0.052 trên GPU và 6.589 ± 0.117 trên CPU. Hai dự báo trung bình seed không khác nhau (p = 0.948). Cùng một seed không cho cùng một quỹ đạo huấn luyện trên phần cứng khác, nên 3 seed là cần thiết.
2. **Cỡ đầy đủ không tốt hơn cỡ gọn** cho Graph WaveNet: Los-loop +0.024 (p = 0.622); SZ-taxi còn kém hơn một chút (+0.007, p = 0.022). Với STAEformer, cỡ gọn quá yếu và không ổn định trên Los-loop (7.628 ± 0.533, kém cả T-GCN gốc). Cỡ đầy đủ tốt hơn cỡ gọn (p < 0.001) nhưng vẫn kém Graph WaveNet gọn.
3. **Mô hình lớn quá khớp sớm** (Hình 9, 10). Trên Los-loop, STAEformer cỡ đầy đủ có 1.26 triệu tham số cho khoảng 1 400 cửa sổ train. Nó đạt tốt nhất ở epoch 7–12, và độ lệch giữa các seed (0.43) lớn gấp hơn 70 lần GRU (0.006). GRU và T-GCN, với 13–14 nghìn tham số, hội tụ đều sau 65–101 epoch.
4. **Residual phụ thuộc dữ liệu:** trên Los-loop, residual giúp Graph WaveNet (cỡ gọn 6.693 → 6.565), dù chênh lệch của dự báo trung bình seed chưa có ý nghĩa (p = 0.166). Trên SZ-taxi, residual làm tệ đi có ý nghĩa (+0.030, p < 0.001): trên chuỗi nhiễu, neo dự báo vào giá trị cuối là neo vào nhiễu.
5. **Trên SZ-taxi, các mô hình tự học hồ sơ theo giờ dẫn đầu.** Graph WaveNet GPU (4.428), STAEformer GPU (4.443) và STID (4.445) gần như ngang nhau. Graph WaveNet không khác STID (p = 0.413), còn dự báo trung bình seed của STAEformer tốt hơn STID có ý nghĩa (p = 0.003).

![Hình 9. Số tham số (thang log) và RMSE test, mỗi điểm là trung bình 3 seed (vạch: ± độ lệch chuẩn). Trên Los-loop (5 ngày train), thêm tham số không giúp mà còn tăng độ biến thiên; trên SZ-taxi (22 ngày), mọi kiến trúc hiện đại hội tụ về cùng một mức.](figures/paper_params.png)

![Hình 10. RMSE validation theo epoch (seed 42). Trên Los-loop, Graph WaveNet và STAEformer tốt nhất ở epoch 10–14 rồi dao động hoặc xấu đi; T-GCN gốc hội tụ chậm và đều (epoch 65 trên Los-loop, 116 trên SZ-taxi).](figures/paper_learning.png)

![Hình 11. Bảy cấu hình chạy trên GPU (trung bình ± độ lệch chuẩn 3 seed); đường đứng là các mốc chạy trên CPU.](figures/modern_gpu_configs.png)

### 6.5 LightGBM dựa vào thông tin gì? (ảnh hưởng của thuộc tính)

LightGBM v2 (127 lá, chọn theo validation) là mô hình đơn tốt nhất trên Los-loop: 6.467 / 3.595. Nó cũng cực kỳ ổn định giữa các seed (độ lệch chuẩn < 0.001). Tỉ trọng gain theo nhóm thông tin (Bảng 14, Hình 12) cho thấy:

*Bảng 14. Los-loop: tỉ trọng gain của từng nhóm đặc trưng theo tầm dự báo (TB 3 seed).*

| Tầm | lịch sử chính nút | láng giềng (đồ thị) | trạng thái toàn mạng | lịch (giờ, thứ) | hồ sơ theo giờ của cảm biến | đặc tính cảm biến |
|---|---|---|---|---|---|---|
| 5 phút | 24.3% | 11.3% | 2.0% | 4.6% | 48.5% | 9.3% |
| 15 phút | 21.2% | 20.3% | 2.6% | 3.4% | 48.4% | 4.0% |
| 30 phút | 14.5% | 17.4% | 4.5% | 4.8% | 55.0% | 3.8% |
| 45 phút | 11.8% | 14.5% | 4.8% | 5.8% | 59.6% | 3.5% |
| 60 phút | 11.5% | 10.8% | 4.1% | 5.7% | 65.4% | 2.4% |

- **Hồ sơ theo giờ của chính cảm biến là nguồn thông tin số một**, chiếm khoảng 50% gain ở 5 phút và 65% ở 60 phút. Hai đặc trưng chính là độ lệch hiện tại so với hồ sơ ("đang chậm bất thường bao nhiêu") và thay đổi hồ sơ dự kiến tới t + k ("sắp vào hay ra giờ cao điểm"). Đây chính là thông tin mà các mạng học sâu ở mục 6.2 thiếu: sin/cos của giờ cho biết *bây giờ là mấy giờ*, nhưng không cho biết *cảm biến này thường kẹt lúc mấy giờ*.
- **Láng giềng đóng góp khoảng 11–21%**, đạt đỉnh ở tầm 15–25 phút. Điều này khớp với kết luận rằng đồ thị có ích nhất ở tầm trung và xa.
- Trên SZ-taxi, lịch sử của chính nút chiếm 27–33% gain (Bảng 15). Đó là trung bình hóa để lọc nhiễu, khớp với việc trung bình trượt là baseline mạnh ở đây.

*Bảng 15. SZ-taxi: tỉ trọng gain theo nhóm đặc trưng.*

| Tầm | lịch sử chính nút | láng giềng (đồ thị) | trạng thái toàn mạng | lịch (giờ, thứ) | hồ sơ theo giờ của cảm biến | đặc tính cảm biến |
|---|---|---|---|---|---|---|
| 15 phút | 30.6% | 10.8% | 5.6% | 1.9% | 48.8% | 2.4% |
| 30 phút | 27.0% | 9.7% | 6.3% | 1.6% | 53.3% | 2.1% |
| 45 phút | 30.7% | 10.7% | 5.9% | 1.9% | 48.8% | 2.1% |
| 60 phút | 33.1% | 11.3% | 6.2% | 2.2% | 44.9% | 2.4% |

![Hình 12. LightGBM trên Los-loop: 15 đặc trưng quan trọng nhất (trái) và tỉ trọng từng nhóm thông tin theo tầm (phải).](figures/lgbm_importance_losloop.png)

### 6.6 Trộn theo tầm và chọn mô hình cuối

Hai bản trộn được so: bản cũ (chỉ thành viên CPU) và bản có thêm thành viên GPU. Thành viên GPU là cấu hình tốt nhất trên validation của mỗi kiến trúc: Graph WaveNet đầy đủ + res và STAEformer đầy đủ cho Los-loop; Graph WaveNet và STAEformer gọn cho SZ-taxi. Bản trộn được chọn chỉ bằng RMSE validation kiểm định chéo hai nửa (Bảng 16).

*Bảng 16. Chọn bản trộn trên validation.*

| Bộ dữ liệu | Bản trộn | Thành viên (trọng số TB các tầm) | RMSE val (fit) | RMSE val (CV 2 nửa) ↓ tiêu chí chọn | RMSE test | MAE test |
|---|---|---|---|---|---|---|
| Los-loop | cũ (chỉ CPU) | GWNet-res 0.52, LightGBM 0.41, GRU-RT 0.06, T-GCN-RTSP 0.01 | 5.0290 | 5.0696 | 6.190 | 3.494 |
| Los-loop | có thành viên GPU — **được chọn** | LightGBM 0.38, GWNet đầy đủ-res (GPU) 0.25, GWNet-res 0.24, STAEformer đầy đủ (GPU) 0.13, GRU-RT 0.00, T-GCN-RTSP 0.00 | 4.9864 | **5.0403** | 6.174 | 3.459 |
| SZ-taxi | cũ (chỉ CPU) | STID-res 0.79, LightGBM 0.16, GRU-RTP 0.03, GRU 0.03 | 4.1609 | 4.1617 | 4.402 | 3.106 |
| SZ-taxi | có thành viên GPU — **được chọn** | STAEformer (GPU) 0.40, STID-res 0.35, GWNet (GPU) 0.24, LightGBM 0.01, GRU-RTP 0.00, GRU 0.00 | 4.1294 | **4.1303** | 4.364 | 3.075 |

*SZ-taxi: mọi RMSE/MAE trên mục tiêu ≠ 0. Bản trộn được chọn chỉ bằng cột validation; cột test chỉ để báo cáo.*

Trên cả hai bộ dữ liệu, bản có thành viên GPU có RMSE validation thấp hơn nên được chọn. Trên test, nó tốt hơn bản cũ −0.016 trên Los-loop (chưa có ý nghĩa, p = 0.096) và −0.038 trên SZ-taxi (p < 0.001). Trọng số (Hình 13, 14; Bảng 17, 18) cho thấy vì sao trộn có ích:

- **Los-loop:** LightGBM giữ khoảng 0.35–0.45 trọng số ở mọi tầm. Graph WaveNet-res (CPU) chiếm phần còn lại ở tầm ngắn, rồi Graph WaveNet cỡ đầy đủ (GPU) thay chỗ ở tầm 30–60 phút. STAEformer nhận 0.05–0.20. GRU-RT và T-GCN-RTSP gần như bằng 0, vì chúng dùng cùng thông tin với LightGBM nên sai số trùng nhau. Ensemble cần thành viên *đa dạng*, không nhất thiết là những thành viên mạnh nhất.
- **SZ-taxi:** STAEformer (0.35–0.45), STID-res (0.30–0.40) và Graph WaveNet (0.20–0.25) chia nhau trọng số. Ba mô hình mạnh ngang nhau nhưng khác kiến trúc nên sai số ít tương quan, và trộn giảm thêm khoảng 1–1.5% RMSE so với mô hình đơn tốt nhất.

*Bảng 17. Los-loop: trọng số của mô hình cuối theo tầm.*

| Tầm | LightGBM | Graph WaveNet + res | GRU-RT | T-GCN-RTSP | Graph WaveNet đầy đủ + res (GPU) | STAEformer đầy đủ (GPU) |
|---|---|---|---|---|---|---|
| 5 phút | 0.45 | 0.45 | 0.05 | 0.0 | 0.0 | 0.05 |
| 15 phút | 0.35 | 0.5 | 0.0 | 0.0 | 0.0 | 0.15 |
| 30 phút | 0.35 | 0.25 | 0.0 | 0.0 | 0.25 | 0.15 |
| 45 phút | 0.35 | 0.05 | 0.0 | 0.0 | 0.45 | 0.15 |
| 60 phút | 0.45 | 0.0 | 0.0 | 0.0 | 0.5 | 0.05 |

*Bảng 18. SZ-taxi: trọng số của mô hình cuối theo tầm.*

| Tầm | LightGBM | STID + res | GRU-RTP | GRU | Graph WaveNet (GPU) | STAEformer (GPU) |
|---|---|---|---|---|---|---|
| 15 phút | 0.0 | 0.35 | 0.0 | 0.0 | 0.25 | 0.4 |
| 30 phút | 0.0 | 0.3 | 0.0 | 0.0 | 0.25 | 0.45 |
| 45 phút | 0.0 | 0.4 | 0.0 | 0.0 | 0.25 | 0.35 |
| 60 phút | 0.05 | 0.35 | 0.0 | 0.0 | 0.2 | 0.4 |

![Hình 13. Los-loop: trọng số trộn theo tầm dự báo (học trên validation).](figures/blend_gpu_weights_losloop.png)

![Hình 14. SZ-taxi: trọng số trộn theo tầm dự báo.](figures/blend_gpu_weights_sztaxi.png)

### 6.7 So sánh tổng hợp với baseline gốc

Phần này tổng hợp mọi mô hình so với hai mốc. Mốc thứ nhất là T-GCN *trong Bảng 1 của bài báo* (cách tính của bài báo; Bảng 19, 21). Mốc thứ hai là T-GCN *gốc do chúng tôi tái lập* (giao thức nghiêm ngặt; Bảng 20, 22). Dòng baseline được đánh dấu, và mọi số tốt hơn baseline được in đậm.

*Bảng 19. Los-loop, cách tính của bài báo.*

| Mô hình | nguồn | "15 phút" | "30 phút" | "45 phút" | "60 phút" | Δ "60 phút" RMSE / MAE |
|---|---|---|---|---|---|---|
| T-GCN — số trong bài báo — *baseline* | Bảng 1 bài báo | 5.126 / 3.180 / 0.913 / 0.863 | 6.060 / 3.747 / 0.897 / 0.810 | 6.707 / 4.116 / 0.886 / 0.768 | 7.268 / 4.602 / 0.876 / 0.728 | — |
| GRU — số trong bài báo | Bảng 1 bài báo | 5.218 / **3.060** / 0.911 / 0.858 | 6.280 / **3.651** / 0.893 / 0.796 | 7.034 / **4.091** / 0.880 / 0.745 | 7.662 / **4.519** / 0.869 / 0.698 | +5.4% / -1.8% |
| Persistence (giữ giá trị cuối) | chạy lại (CPU) | 5.558 / **3.149** / 0.905 / 0.839 | 6.710 / **3.628** / 0.886 / 0.766 | 7.621 / **4.033** / 0.870 / 0.698 | 8.418 / **4.408** / 0.857 / 0.631 | +15.8% / -4.2% |
| GRU | chạy lại (CPU) | 5.217 / **2.965** / 0.911 / 0.858 | 6.181 / **3.443** / 0.895 / 0.801 | 6.899 / **3.833** / 0.883 / 0.752 | 7.495 / **4.175** / 0.872 / 0.707 | +3.1% / -9.3% |
| T-GCN gốc (tái lập) | chạy lại (CPU) | 5.552 / 3.361 / 0.905 / 0.840 | 6.363 / 3.749 / 0.892 / 0.789 | 6.996 / **4.082** / 0.881 / 0.745 | 7.516 / **4.371** / 0.872 / 0.706 | +3.4% / -5.0% |
| T-GCN tách self/láng giềng | chạy lại (CPU) | **5.103** / **2.983** / 0.913 / **0.865** | **6.034** / **3.437** / 0.897 / 0.810 | 6.733 / **3.805** / 0.885 / 0.764 | 7.295 / **4.124** / 0.876 / 0.723 | +0.4% / -10.4% |
| GRU-RT (residual + giờ) | chạy lại (CPU) | 5.135 / **3.052** / 0.913 / 0.863 | **5.958** / **3.472** / **0.899** / **0.815** | **6.529** / **3.791** / **0.889** / **0.778** | **6.981** / **4.065** / **0.881** / **0.746** | -3.9% / -11.7% |
| Ensemble GRU-RT (3 seed) | chạy lại (CPU) | **5.090** / **3.008** / 0.913 / **0.865** | **5.905** / **3.425** / **0.899** / **0.819** | **6.466** / **3.740** / **0.890** / **0.782** | **6.911** / **4.012** / **0.882** / **0.751** | -4.9% / -12.8% |
| STID | chạy lại (CPU) | 5.416 / 3.203 / 0.908 / 0.847 | 6.314 / **3.611** / 0.892 / 0.792 | 6.944 / **3.919** / 0.882 / 0.749 | 7.427 / **4.156** / 0.874 / 0.712 | +2.2% / -9.7% |
| DCRNN-lite + residual (1 seed) | chạy lại (CPU) | 5.368 / 3.251 / 0.909 / 0.850 | 6.301 / **3.691** / 0.893 / 0.793 | 7.011 / **4.065** / 0.881 / 0.744 | 7.560 / **4.387** / 0.871 / 0.702 | +4.0% / -4.7% |
| Graph WaveNet + residual (CPU) | chạy lại (CPU) | **4.910** / **2.860** / **0.916** / **0.875** | **5.699** / **3.221** / **0.903** / **0.831** | **6.212** / **3.475** / **0.894** / **0.799** | **6.589** / **3.674** / **0.888** / **0.774** | -9.3% / -20.2% |
| Graph WaveNet + residual (GPU) | chạy lại (GPU của bạn) | **4.916** / **2.911** / **0.916** / **0.874** | **5.675** / **3.270** / **0.903** / **0.832** | **6.178** / **3.529** / **0.895** / **0.801** | **6.565** / **3.741** / **0.888** / **0.775** | -9.7% / -18.7% |
| Graph WaveNet + residual, cỡ đầy đủ (GPU) | chạy lại (GPU của bạn) | **4.938** / **2.883** / **0.916** / **0.873** | **5.745** / **3.258** / **0.902** / **0.828** | **6.282** / **3.525** / **0.893** / **0.794** | **6.685** / **3.736** / **0.886** / **0.767** | -8.0% / -18.8% |
| STAEformer cỡ đầy đủ (GPU) | chạy lại (GPU của bạn) | 5.712 / 3.363 / 0.903 / 0.830 | 6.358 / **3.638** / 0.892 / 0.789 | 6.829 / **3.857** / 0.884 / 0.757 | **7.220** / **4.051** / **0.877** / 0.728 | -0.7% / -12.0% |
| LightGBM v2 (đặc trưng KG–TG) | chạy lại (CPU) | **4.912** / **2.815** / **0.916** / **0.875** | **5.676** / **3.172** / **0.903** / **0.832** | **6.132** / **3.410** / **0.896** / **0.804** | **6.467** / **3.595** / **0.890** / **0.782** | -11.0% / -21.9% |
| Mô hình cuối: trộn theo tầm (có thành viên GPU) | chạy lại (CPU) | **4.726** / **2.722** / **0.919** / **0.884** | **5.411** / **3.047** / **0.908** / **0.848** | **5.842** / **3.274** / **0.901** / **0.822** | **6.174** / **3.459** / **0.895** / **0.801** | -15.1% / -24.8% |

*Mỗi ô: RMSE / MAE / Accuracy / R², tính như bài báo (sai số gộp các bước 1…k; tầm k = 3, 6, 9, 12 bước 5 phút). Δ = thay đổi so với baseline (âm là tốt hơn).*

*Số in đậm = tốt hơn T-GCN trong Bảng 1 của bài báo (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; RMSE, MAE thấp hơn và Accuracy, R² cao hơn là tốt hơn.*

*Bảng 20. Los-loop, giao thức nghiêm ngặt.*

| Mô hình | chạy trên | seed | RMSE TB 12 tầm | MAE TB 12 tầm | 5 phút | 15 phút | 30 phút | 60 phút | Δ RMSE / MAE |
|---|---|---|---|---|---|---|---|---|---|
| Persistence (giữ giá trị cuối) | CPU | 1 | 8.418 | 4.408 | **4.45** / **2.69** | 6.45 / **3.56** | 8.22 / 4.37 | 10.85 / 5.77 | +12.0% / +0.9% |
| GRU | CPU | 3 | **7.495** ± 0.006 | **4.175** ± 0.023 | **4.24** / **2.53** | **6.00** / **3.36** | **7.44** / **4.18** | 9.32 / **5.38** | -0.3% / -4.5% |
| T-GCN gốc (tái lập) — *baseline* | CPU | 3 | 7.516 ± 0.031 | 4.371 ± 0.037 | 4.86 / 3.04 | 6.16 / 3.67 | 7.47 / 4.36 | 9.13 / 5.39 | — |
| T-GCN tách self/láng giềng | CPU | 3 | **7.295** ± 0.060 | **4.124** ± 0.019 | **4.20** / **2.59** | **5.83** / **3.35** | **7.26** / **4.14** | **9.00** / **5.24** | -2.9% / -5.7% |
| GRU-RT (residual + giờ) | CPU | 3 | **6.981** ± 0.063 | **4.065** ± 0.063 | **4.23** / **2.63** | **5.84** / **3.43** | **7.02** / **4.10** | **8.39** / **5.04** | -7.1% / -7.0% |
| Ensemble GRU-RT (3 seed) | CPU | gộp 3 seed | **6.911** | **4.012** | **4.19** / **2.59** | **5.80** / **3.38** | **6.95** / **4.05** | **8.29** / **4.97** | -8.1% / -8.2% |
| STID | CPU | 3 | **7.427** ± 0.205 | **4.156** ± 0.126 | **4.51** / **2.79** | **6.15** / **3.51** | 7.50 / **4.21** | **8.81** / **5.01** | -1.2% / -4.9% |
| DCRNN-lite + residual (1 seed) | CPU | 1 | 7.560 | 4.387 | **4.45** / **2.85** | **6.12** / **3.63** | 7.53 / **4.35** | 9.19 / 5.44 | +0.6% / +0.4% |
| Graph WaveNet + residual (CPU) | CPU | 3 | **6.589** ± 0.117 | **3.674** ± 0.035 | **4.03** / **2.47** | **5.60** / **3.20** | **6.69** / **3.75** | **7.75** / **4.35** | -12.3% / -15.9% |
| Graph WaveNet + residual (GPU) | GPU của bạn | 3 | **6.565** ± 0.052 | **3.741** ± 0.041 | **4.08** / **2.55** | **5.58** / **3.23** | **6.64** / **3.79** | **7.78** / **4.49** | -12.7% / -14.4% |
| Graph WaveNet + residual, cỡ đầy đủ (GPU) | GPU của bạn | 3 | **6.685** ± 0.129 | **3.736** ± 0.062 | **4.07** / **2.50** | **5.63** / **3.22** | **6.77** / **3.81** | **7.93** / **4.46** | -11.1% / -14.5% |
| STAEformer cỡ đầy đủ (GPU) | GPU của bạn | 3 | **7.220** ± 0.431 | **4.051** ± 0.173 | 5.11 / 3.15 | 6.20 / **3.55** | **7.24** / **4.06** | **8.45** / **4.74** | -3.9% / -7.3% |
| LightGBM v2 (đặc trưng KG–TG) | CPU | 3 | **6.467** ± <0.001 | **3.595** ± 0.005 | **3.97** / **2.41** | **5.66** / **3.19** | **6.60** / **3.68** | **7.48** / **4.22** | -14.0% / -17.7% |
| Mô hình cuối: trộn theo tầm (có thành viên GPU) | CPU | gộp 3 seed | **6.174** | **3.459** | **3.91** / **2.37** | **5.36** / **3.03** | **6.27** / **3.52** | **7.20** / **4.10** | -17.9% / -20.8% |

*"5 phút … 60 phút" = RMSE / MAE tại đúng bước đó; ± = độ lệch chuẩn giữa các seed. Δ so với T-GCN gốc (âm là tốt hơn).*

*Số in đậm = tốt hơn T-GCN gốc tái lập, TB 3 seed (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

*Bảng 21. SZ-taxi, cách tính của bài báo (mọi mục tiêu).*

| Mô hình | nguồn | "15 phút" | "30 phút" | "45 phút" | "60 phút" | Δ "60 phút" RMSE / MAE |
|---|---|---|---|---|---|---|
| T-GCN — số trong bài báo — *baseline* | Bảng 1 bài báo | 3.916 / 2.706 / 0.731 / 0.854 | 3.962 / 2.745 / 0.728 / 0.852 | 3.995 / 2.767 / 0.725 / 0.851 | 4.014 / 2.789 / 0.724 / 0.850 | — |
| GRU — số trong bài báo | Bảng 1 bài báo | 4.048 / **2.681** / 0.718 / 0.850 | 4.077 / **2.701** / 0.716 / 0.848 | 4.100 / **2.721** / 0.714 / 0.846 | 4.124 / **2.743** / 0.713 / 0.844 | +2.7% / -1.6% |
| Persistence (giữ giá trị cuối) | chạy lại (CPU) | 5.246 / 3.310 / 0.635 / 0.747 | 5.314 / 3.352 / 0.630 / 0.741 | 5.351 / 3.384 / 0.627 / 0.737 | 5.391 / 3.412 / 0.624 / 0.733 | +34.3% / +22.3% |
| HA (TB 12 bước đầu vào) | chạy lại (CPU) | 4.163 / 2.731 / 0.710 / 0.841 | 4.191 / 2.751 / 0.708 / 0.839 | 4.216 / 2.769 / 0.706 / 0.837 | 4.240 / **2.786** / 0.705 / 0.835 | +5.6% / -0.1% |
| GRU | chạy lại (CPU) | 4.089 / 2.715 / 0.715 / 0.846 | 4.126 / **2.740** / 0.713 / 0.844 | 4.152 / **2.757** / 0.711 / 0.842 | 4.179 / **2.775** / 0.709 / 0.840 | +4.1% / -0.5% |
| T-GCN gốc (tái lập) | chạy lại (CPU) | 4.156 / 2.782 / 0.710 / 0.841 | 4.182 / 2.798 / 0.709 / 0.839 | 4.204 / 2.812 / 0.707 / 0.838 | 4.225 / 2.825 / 0.706 / 0.836 | +5.2% / +1.3% |
| STID (CPU) | chạy lại (CPU) | 3.989 / **2.673** / 0.722 / 0.854 | 4.016 / **2.699** / 0.720 / 0.852 | 4.036 / **2.719** / 0.719 / 0.850 | 4.052 / **2.734** / 0.718 / 0.849 | +0.9% / -2.0% |
| Graph WaveNet (GPU) | chạy lại (GPU của bạn) | 3.971 / **2.640** / 0.723 / **0.855** | 3.994 / **2.662** / 0.722 / **0.854** | 4.008 / **2.673** / 0.721 / **0.853** | 4.019 / **2.680** / 0.720 / **0.852** | +0.1% / -3.9% |
| Graph WaveNet cỡ đầy đủ (GPU) | chạy lại (GPU của bạn) | 3.970 / **2.636** / 0.723 / **0.855** | 3.993 / **2.655** / 0.722 / **0.854** | 4.009 / **2.667** / 0.721 / **0.852** | 4.022 / **2.677** / 0.720 / **0.852** | +0.2% / -4.0% |
| STAEformer (GPU) | chạy lại (GPU của bạn) | 3.980 / **2.659** / 0.723 / **0.855** | 4.001 / **2.675** / 0.721 / **0.853** | 4.016 / **2.680** / 0.720 / **0.852** | 4.029 / **2.689** / 0.719 / **0.851** | +0.4% / -3.6% |
| LightGBM v2 (đặc trưng KG–TG) | chạy lại (CPU) | 4.007 / **2.663** / 0.721 / 0.853 | 4.027 / **2.679** / 0.719 / 0.851 | 4.042 / **2.692** / 0.718 / 0.850 | 4.053 / **2.702** / 0.718 / 0.849 | +1.0% / -3.1% |
| Mô hình cuối: trộn theo tầm (có thành viên GPU) | chạy lại (CPU) | 3.924 / **2.617** / 0.727 / **0.859** | **3.944** / **2.634** / 0.725 / **0.857** | **3.956** / **2.642** / 0.724 / **0.856** | **3.966** / **2.649** / 0.724 / **0.856** | -1.2% / -5.0% |

*Mỗi ô: RMSE / MAE / Accuracy / R², tính như bài báo (sai số gộp các bước 1…k; mọi mục tiêu kể cả số 0, như bài báo). Δ = thay đổi so với baseline (âm là tốt hơn).*

*Số in đậm = tốt hơn T-GCN trong Bảng 1 của bài báo (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; RMSE, MAE thấp hơn và Accuracy, R² cao hơn là tốt hơn.*

*Bảng 22. SZ-taxi, giao thức nghiêm ngặt.*

| Mô hình | chạy trên | seed | RMSE ≠0 | MAE ≠0 | RMSE (mọi mục tiêu) | MAE (mọi mục tiêu) | 15 phút (mọi mục tiêu) | 60 phút (mọi mục tiêu) | Δ RMSE / MAE (≠0) |
|---|---|---|---|---|---|---|---|---|---|
| Persistence (giữ giá trị cuối) | CPU | 1 | 6.012 | 4.262 | 5.391 | 3.412 | 5.25 / 3.31 | 5.51 / 3.49 | +28.1% / +27.4% |
| HA (TB 12 bước đầu vào) | CPU | 1 | 4.743 | 3.372 | 4.240 | **2.786** | 4.16 / **2.73** | 4.31 / **2.84** | +1.0% / +0.8% |
| GRU | CPU | 3 | **4.619** ± 0.001 | **3.269** ± 0.002 | **4.179** | **2.775** | **4.09** / **2.72** | **4.26** / **2.83** | -1.6% / -2.3% |
| T-GCN gốc (tái lập) — *baseline* | CPU | 3 | 4.694 ± 0.004 | 3.346 ± 0.004 | 4.225 | 2.825 | 4.16 / 2.78 | 4.29 / 2.86 | — |
| STID (CPU) | CPU | 3 | **4.445** ± 0.009 | **3.140** ± 0.005 | **4.052** | **2.734** | **3.99** / **2.67** | **4.10** / **2.78** | -5.3% / -6.1% |
| Graph WaveNet (GPU) | GPU của bạn | 3 | **4.428** ± 0.011 | **3.131** ± 0.008 | **4.019** | **2.680** | **3.97** / **2.64** | **4.05** / **2.70** | -5.7% / -6.4% |
| Graph WaveNet cỡ đầy đủ (GPU) | GPU của bạn | 3 | **4.436** ± 0.013 | **3.133** ± 0.007 | **4.022** | **2.677** | **3.97** / **2.64** | **4.06** / **2.71** | -5.5% / -6.4% |
| STAEformer (GPU) | GPU của bạn | 3 | **4.443** ± 0.016 | **3.139** ± 0.009 | **4.029** | **2.689** | **3.98** / **2.66** | **4.07** / **2.72** | -5.3% / -6.2% |
| LightGBM v2 (đặc trưng KG–TG) | CPU | 3 | **4.494** ± 0.002 | **3.170** ± 0.001 | **4.053** | **2.702** | **4.01** / **2.66** | **4.09** / **2.73** | -4.3% / -5.2% |
| Mô hình cuối: trộn theo tầm (có thành viên GPU) | CPU | gộp 3 seed | **4.364** | **3.075** | **3.966** | **2.649** | **3.92** / **2.62** | **4.00** / **2.67** | -7.0% / -8.1% |

*"15 phút", "60 phút" = RMSE / MAE tại đúng bước đó, trên mọi mục tiêu (lần chạy GPU không xuất sai số từng bước trên mục tiêu ≠ 0). Δ so với T-GCN gốc, trên mục tiêu ≠ 0.*

*Số in đậm = tốt hơn T-GCN gốc tái lập, TB 3 seed (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

- **Los-loop, so với con số của bài báo:** mô hình cuối đạt "15 phút" 4.726 / 2.722 / 0.919 / 0.884 và "60 phút" 6.174 / 3.459 / 0.895 / 0.801. T-GCN của bài báo đạt 5.126 / 3.180 / 0.913 / 0.863 và 7.268 / 4.602 / 0.876 / 0.728. Như vậy mô hình cuối tốt hơn ở cả 16/16 ô (RMSE "60 phút" −15.1%, MAE −24.8%), dù dùng giao thức chặt hơn và ít dữ liệu train hơn.
- **Los-loop, giao thức nghiêm ngặt:** 6.174 / 3.459 so với 7.516 / 4.371 của T-GCN gốc (−17.9% RMSE, −20.8% MAE). Mọi cải tiến chính đều tốt hơn baseline có ý nghĩa (Hình 15). Chỉ DCRNN-lite (p = 0.647) và GRU (p = 0.988) không khác T-GCN gốc.
- **SZ-taxi:** mô hình cuối đạt RMSE/MAE trên mục tiêu ≠ 0 là 4.364 / 3.075, so với 4.694 / 3.346 (−7.0% / −8.1%). So với con số của bài báo (mọi mục tiêu), nó tốt hơn ở 11/16 ô: RMSE từ "30 phút" trở đi ("60 phút" 3.966 so với 4.014), cùng MAE và R² ở cả 4 tầm. RMSE "15 phút" vẫn cao hơn một chút (3.924 so với 3.916), và Accuracy không vượt ở tầm nào. Bảng 21 cho thấy Accuracy và R² có thể cho kết luận ngược nhau khi tập test khác nhau.

*Bảng 23. Los-loop: sai số tại từng bước (RMSE / MAE) của mô hình cuối.*

| Mô hình | 5 phút | 15 phút | 30 phút | 60 phút |
|---|---|---|---|---|
| T-GCN gốc — *baseline* | 4.856 / 3.045 | 6.162 / 3.669 | 7.474 / 4.358 | 9.129 / 5.394 |
| GRU | **4.236** / **2.532** | **5.997** / **3.359** | **7.435** / **4.178** | 9.319 / **5.379** |
| Mô hình cuối | **3.909** / **2.371** | **5.357** / **3.033** | **6.270** / **3.525** | **7.201** / **4.103** |

*Số in đậm = tốt hơn T-GCN gốc (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

*Bảng 24. SZ-taxi: sai số tại từng bước trên mục tiêu ≠ 0.*

| Mô hình | 15 phút | 30 phút | 45 phút | 60 phút |
|---|---|---|---|---|
| T-GCN gốc — *baseline* | 4.618 / 3.287 | 4.677 / 3.331 | 4.717 / 3.365 | 4.762 / 3.400 |
| GRU | **4.522** / **3.191** | **4.602** / **3.254** | **4.646** / **3.293** | **4.703** / **3.337** |
| Mô hình cuối | **4.320** / **3.040** | **4.356** / **3.068** | **4.382** / **3.087** | **4.398** / **3.103** |

*Số in đậm = tốt hơn T-GCN gốc (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

![Hình 15. ΔRMSE (%) của từng mô hình so với T-GCN gốc, kèm khoảng tin cậy 95% (bootstrap khối) và p-value Diebold–Mariano. Dự báo trung bình các seed, cùng tập test.](figures/paper_forest.png)

![Hình 16. RMSE và MAE của mọi mô hình. Góc dưới–trái của đường chữ thập là vùng tốt hơn T-GCN gốc ở cả hai chỉ số.](figures/paper_scatter.png)

![Hình 17. Sai số tại từng tầm dự báo của các mô hình chính (TB 3 seed).](figures/paper_horizon.png)

### 6.8 Giờ cao điểm và trạng thái giao thông (Q5)

Giờ cao điểm ngày thường (7–9h, 16–19h) chỉ chiếm 24% mục tiêu test của Los-loop, nhưng MAE ở đó cao gấp 1.4–2 lần ngoài cao điểm. Bảng 25 tách tập test theo trạng thái giao thông.

*Bảng 25. Los-loop: MAE theo trạng thái giao thông (dự báo trung bình 3 seed). "Kẹt xe": tốc độ thực < 40 mph; "biến động mạnh": |yₜ₊ₖ − xₜ| > 10.*

**MAE – dự báo trước 15 phút**

| Mô hình | tất cả | cao điểm | ngoài cao điểm | kẹt xe (v<40) | biến động mạnh (Δ>10) |
|---|---|---|---|---|---|
| Persistence | **3.562** | **4.203** | 3.355 | **6.950** | 18.621 |
| T-GCN gốc (dự báo TB 3 seed) — *baseline* | 3.650 | 5.213 | 3.144 | 8.749 | 14.112 |
| GRU-RT (dự báo TB 3 seed) | **3.383** | **4.504** | **3.021** | **7.551** | 14.511 |
| GRU-RTP (dự báo TB 3 seed) | **3.551** | **4.751** | 3.163 | **8.222** | **13.148** |
| Graph WaveNet + res (dự báo TB 3 seed) | **3.155** | **4.177** | **2.825** | **7.128** | **13.482** |
| LightGBM (dự báo TB 3 seed) | **3.168** | **4.153** | **2.850** | **6.811** | **13.175** |
| Mô hình cuối (trộn theo tầm) | **3.033** | **3.989** | **2.723** | **6.726** | **13.280** |

**MAE – dự báo trước 60 phút**

| Mô hình | tất cả | cao điểm | ngoài cao điểm | kẹt xe (v<40) | biến động mạnh (Δ>10) |
|---|---|---|---|---|---|
| Persistence | 5.765 | **7.441** | 5.223 | **13.580** | 24.286 |
| T-GCN gốc (dự báo TB 3 seed) — *baseline* | 5.377 | 8.590 | 4.339 | 16.202 | 16.512 |
| GRU-RT (dự báo TB 3 seed) | **4.972** | **8.018** | **3.987** | **13.259** | **14.896** |
| GRU-RTP (dự báo TB 3 seed) | **4.812** | **7.237** | **4.029** | **13.168** | **12.959** |
| Graph WaveNet + res (dự báo TB 3 seed) | **4.259** | **6.167** | **3.643** | **11.711** | **12.820** |
| LightGBM (dự báo TB 3 seed) | **4.209** | **5.994** | **3.632** | **10.420** | **12.832** |
| Mô hình cuối (trộn theo tầm) | **4.103** | **5.885** | **3.526** | **10.913** | **12.451** |

*Số in đậm = tốt hơn T-GCN gốc (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

- **Trước cải tiến, giờ cao điểm là điểm yếu chung.** Persistence có MAE thấp nhất trong cao điểm, còn T-GCN gốc kém nhất ở 15 phút (5.21 so với 4.20 của persistence).
- **Mô hình cuối khắc phục được điểm yếu này:** trong cao điểm, MAE 15 phút giảm xuống 3.99, thấp hơn cả persistence. MAE 60 phút giảm từ 8.59 (T-GCN gốc) xuống 5.89 (−31%). Khi kẹt xe, MAE 60 phút giảm từ 16.2 xuống 10.9. Hình 18 và 19 cho thấy nguyên nhân: mô hình biết cảm biến *đang ở khung giờ thường kẹt* (hồ sơ theo giờ), nên đón trước được đợt kẹt lúc 7h, thay vì trễ một tầm dự báo như T-GCN.

![Hình 18. MAE theo giờ trong ngày, dự báo trước 60 phút (vùng xám: giờ cao điểm ngày thường).](figures/paper_hourly.png)

![Hình 19. Los-loop, cảm biến 767542 trên toàn tập test. T-GCN gốc (cam) "hồi phục" quá sớm và trễ một nhịp khi kẹt xe bắt đầu; mô hình cuối (tím) bám sát đợt kẹt sáng 07/03 ở cả 15 và 60 phút.](figures/paper_example.png)

Trên SZ-taxi không có giờ cao điểm rõ rệt (Hình 18 phải; Bảng 26). Đồ thị lại có ích khi tốc độ biến động mạnh: trong tập con này, các mô hình có thông tin láng giềng (T-GCN, Graph WaveNet, LightGBM, mô hình cuối) đều tốt hơn GRU-RT không dùng đồ thị.

*Bảng 26. SZ-taxi: MAE theo trạng thái giao thông (mục tiêu ≠ 0).*

**MAE – dự báo trước 15 phút**

| Mô hình | tất cả | cao điểm | ngoài cao điểm | kẹt xe (v<10) | biến động mạnh (Δ>10) |
|---|---|---|---|---|---|
| Persistence | 4.137 | 4.104 | 4.144 | 3.578 | 14.317 |
| T-GCN gốc (dự báo TB 3 seed) — *baseline* | 3.283 | 3.265 | 3.286 | 2.864 | 8.492 |
| GRU-RT (dự báo TB 3 seed) | **3.191** | **3.175** | **3.195** | **2.771** | 9.006 |
| GRU-RTP (dự báo TB 3 seed) | **3.177** | **3.144** | **3.184** | **2.828** | **8.481** |
| Graph WaveNet GPU (dự báo TB 3 seed) | **3.072** | **3.048** | **3.077** | **2.724** | **8.210** |
| LightGBM (dự báo TB 3 seed) | **3.120** | **3.079** | **3.128** | **2.688** | 8.518 |
| Mô hình cuối (trộn theo tầm) | **3.040** | **3.018** | **3.044** | **2.679** | **8.174** |

**MAE – dự báo trước 60 phút**

| Mô hình | tất cả | cao điểm | ngoài cao điểm | kẹt xe (v<10) | biến động mạnh (Δ>10) |
|---|---|---|---|---|---|
| Persistence | 4.364 | 4.407 | 4.356 | 3.752 | 14.462 |
| T-GCN gốc (dự báo TB 3 seed) — *baseline* | 3.396 | 3.418 | 3.392 | 2.973 | 8.375 |
| GRU-RT (dự báo TB 3 seed) | **3.328** | **3.344** | **3.325** | **2.939** | 8.733 |
| GRU-RTP (dự báo TB 3 seed) | **3.310** | **3.295** | **3.313** | 3.012 | 8.382 |
| Graph WaveNet GPU (dự báo TB 3 seed) | **3.139** | **3.121** | **3.143** | **2.782** | **7.840** |
| LightGBM (dự báo TB 3 seed) | **3.195** | **3.168** | **3.200** | **2.774** | **8.094** |
| Mô hình cuối (trộn theo tầm) | **3.103** | **3.092** | **3.105** | **2.739** | **7.792** |

*Số in đậm = tốt hơn T-GCN gốc (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

### 6.9 SZ-taxi: một bộ dữ liệu khác hẳn

Kết luận Q2 lặp lại trên SZ-taxi: T-GCN gốc kém GRU có ý nghĩa (4.694 so với 4.619 trên mục tiêu ≠ 0). Ngoài ra có ba điểm khác với Los-loop, và chính sự khác biệt đó là minh chứng cho cơ chế:

1. **Residual không giúp, thậm chí phá T-GCN** (T-GCN-RT: 5.28). Với chuỗi nhiễu, mô hình phải học *triệt tiêu* phần xₜ được cộng vào, điều đòi hỏi biết chính xác xₜ. GRU làm được, còn T-GCN chỉ thấy khoảng 26% giá trị của chính nút sau Â.
2. **STID và các mô hình có embedding nút/giờ thắng ở đây nhưng thua ở Los-loop.** Embedding "danh tính cảm biến × khung giờ" thực chất tự học hồ sơ theo giờ. Trên SZ-taxi, mỗi khung giờ được thấy khoảng 22 lần trong train, đủ để học; trên Los-loop chỉ khoảng 5 lần, nên các mô hình này quá khớp. Cùng một ý tưởng cho hai kết luận ngược nhau, tùy vào lượng dữ liệu.
3. **Baseline HA của bài báo cho SZ-taxi yếu bất thường:** 7.92, gần gấp đôi một trung bình trượt đúng nghĩa (4.17 trên cùng các cửa sổ, Bảng 6). Gần như toàn bộ "kỹ năng" mà bài báo báo cáo trên SZ-taxi đạt được bằng một trung bình trượt.

### 6.10 Độ tin cậy

**Ổn định theo seed** (Bảng 27). Các cấu hình chính có hệ số biến thiên của RMSE ≤ 1%. Ngoại lệ là các mô hình dễ quá khớp: loss đơn vị gốc 3.4%, STAEformer 6–9%.

*Bảng 27. Los-loop: trung bình ± độ lệch chuẩn qua 3 seed. Số in đậm tốt hơn T-GCN gốc.*

| Mô hình | seed | RMSE | CV RMSE | MAE | epoch chọn |
|---|---|---|---|---|---|
| GRU-RT (GRU + residual + thời gian) | 3 | **6.981** ± 0.063 | 0.91% | **4.065** ± 0.063 | [37, 19, 33] |
| GRU-RT, loss đơn vị gốc | 3 | **7.143** ± 0.244 | 3.41% | **4.087** ± 0.068 | [13, 53, 35] |
| T-GCN-RT tách self/láng giềng (T-GCN-RTS) | 3 | **7.219** ± 0.054 | 0.75% | **4.156** ± 0.052 | [26, 21, 18] |
| T-GCN tách self/láng giềng | 3 | **7.295** ± 0.060 | 0.83% | **4.124** ± 0.019 | [35, 42, 64] |
| T-GCN-RT (residual + thời gian) | 3 | **7.375** ± 0.043 | 0.58% | **4.325** ± 0.029 | [29, 31, 33] |
| GRU | 3 | **7.495** ± 0.006 | 0.08% | **4.175** ± 0.023 | [87, 93, 101] |
| T-GCN gốc — *baseline* | 3 | 7.516 ± 0.031 | 0.41% | 4.371 ± 0.037 | [78, 96, 65] |
| GCN | 3 | 8.606 ± 0.009 | 0.10% | 5.345 ± 0.009 | [108, 103, 105] |

*Số in đậm = tốt hơn T-GCN gốc (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.* *(Chỉ so cột RMSE và MAE.)*

**Độ lạc quan của việc chọn epoch theo test** (Bảng 28). Mọi run đều ghi lại RMSE test ở mỗi epoch (chỉ để đo, không dùng để chọn). Trên 76 run Los-loop, chọn epoch theo test làm RMSE đẹp hơn trung bình 1.54%, tối đa 11.7%. Hiệu ứng lớn nhất ở các mô hình dễ quá khớp: DCRNN-lite 11.7%, STAEformer cỡ đầy đủ + residual 7.5%. Con số nghe nhỏ, nhưng nó cùng cỡ với toàn bộ lợi thế 1.8% mà bài báo báo cáo cho T-GCN so với GRU ("15 phút" 5.13 so với 5.22). Trên SZ-taxi, chuỗi nhiễu làm đường test phẳng, nên hiệu ứng chỉ 0.22% (41 run).

*Bảng 28. Los-loop: RMSE test khi chọn epoch theo validation và theo test.*

| Mô hình | run | RMSE test – chọn theo val | RMSE test – chọn theo test | độ lạc quan TB | tối đa | epoch (val / test) |
|---|---|---|---|---|---|---|
| T-GCN + thời gian | 1 | 7.229 | 7.229 | 0.00% | 0.00% | 25 / 25 |
| Graph WaveNet + res (GPU) | 3 | 6.565 | 6.550 | 0.23% | 0.68% | 9 / 11 |
| GCN | 3 | 8.606 | 8.579 | 0.32% | 0.37% | 105 / 73 |
| GRU | 3 | 7.495 | 7.466 | 0.38% | 0.41% | 94 / 74 |
| T-GCN | 3 | 7.516 | 7.476 | 0.54% | 0.77% | 80 / 57 |
| T-GCN (self-loop = 1) | 1 | 7.932 | 7.889 | 0.54% | 0.54% | 85 / 59 |
| Graph WaveNet + res | 3 | 6.589 | 6.550 | 0.59% | 1.53% | 14 / 12 |
| T-GCN-RTSP (+ hồ sơ giờ) | 3 | 6.685 | 6.643 | 0.63% | 1.01% | 8 / 9 |
| GRU-RT (GRU + residual + thời gian) | 3 | 6.981 | 6.936 | 0.64% | 1.72% | 30 / 20 |
| T-GCN + residual | 1 | 7.475 | 7.422 | 0.71% | 0.71% | 65 / 35 |
| T-GCN-RT (residual + thời gian) | 3 | 7.375 | 7.319 | 0.76% | 1.22% | 31 / 36 |
| STAEformer (GPU) | 3 | 7.628 | 7.566 | 0.77% | 2.32% | 11 / 16 |
| T-GCN-RT bỏ đồ thị (Â = I) | 1 | 7.090 | 7.028 | 0.86% | 0.86% | 23 / 9 |
| STAEformer đầy đủ (GPU) | 3 | 7.220 | 7.151 | 0.93% | 2.13% | 9 / 11 |
| Graph WaveNet (GPU) | 3 | 6.693 | 6.629 | 0.94% | 2.26% | 11 / 10 |
| T-GCN tách self/láng giềng | 3 | 7.295 | 7.188 | 1.46% | 2.44% | 47 / 28 |
| T-GCN-RT, loss đơn vị gốc | 1 | 7.398 | 7.280 | 1.60% | 1.60% | 18 / 38 |
| Graph WaveNet đầy đủ + res (GPU) | 3 | 6.685 | 6.567 | 1.75% | 2.34% | 15 / 11 |
| T-GCN+ (RT + đồ thị thích nghi) | 1 | 7.369 | 7.226 | 1.93% | 1.93% | 44 / 38 |
| T-GCN-RT + Huber | 1 | 7.390 | 7.240 | 2.03% | 2.03% | 41 / 29 |
| Graph WaveNet đầy đủ (GPU) | 3 | 6.752 | 6.607 | 2.12% | 4.46% | 12 / 9 |
| GRU-RTP (+ hồ sơ giờ) | 3 | 6.829 | 6.683 | 2.13% | 2.65% | 9 / 16 |
| GRU-RT, loss đơn vị gốc | 3 | 7.143 | 6.983 | 2.18% | 5.56% | 34 / 24 |
| STID + res | 3 | 7.477 | 7.285 | 2.54% | 5.32% | 8 / 4 |
| Graph WaveNet | 1 | 6.860 | 6.678 | 2.66% | 2.66% | 10 / 12 |
| STID | 3 | 7.427 | 7.208 | 2.92% | 5.13% | 7 / 4 |
| STAEformer đầy đủ + res (GPU) | 3 | 7.418 | 7.175 | 3.09% | 7.53% | 9 / 14 |
| T-GCN-RT tách self/láng giềng (T-GCN-RTS) | 3 | 7.219 | 6.974 | 3.39% | 3.91% | 22 / 9 |
| DCRNN-lite + res | 1 | 7.560 | 7.037 | 6.92% | 6.92% | 25 / 5 |
| DCRNN-lite | 1 | 7.863 | 6.942 | 11.71% | 11.71% | 27 / 6 |

**Độ bền khi dữ liệu đầu vào xấu** (Hình 20). Nhiễu Gauss nhỏ ảnh hưởng không đáng kể. Nhưng khi 5% đầu vào bị mất (đặt = 0), RMSE tăng 12–64%, nặng nhất ở các mô hình residual, vì chúng neo dự báo vào giá trị cuối. Khi triển khai, cần kiểm tra và điền giá trị thiếu trước khi dự báo, và cắt dự báo về miền vật lý [0, v_max] (đã cài trong `predict.py`).

![Hình 20. RMSE khi thêm nhiễu Gauss (trái) và khi một tỉ lệ đầu vào bị mất và đặt = 0 (phải).](figures/rel_robustness_losloop.png)

**Khoảng dự báo** (Bảng 29). Khoảng conformal 90% đạt độ phủ tổng 84–87%, nhưng chỉ 68–80% trong giờ cao điểm. Khoảng đúng cho cả ngày nhưng quá hẹp đúng lúc cần nhất, nên cần conformal có điều kiện theo giờ.

*Bảng 29. Los-loop: độ phủ của khoảng dự báo conformal 90%.*

| Mô hình | tầm | độ phủ tổng (%) | cao điểm (%) | ngoài cao điểm (%) | độ rộng TB (mph) |
|---|---|---|---|---|---|
| GRU | 15 phút | 87.0 | 78.9 | 89.6 | 13.0 |
| GRU | 30 phút | 85.6 | 73.7 | 89.4 | 14.7 |
| GRU | 60 phút | 84.5 | 68.5 | 89.7 | 18.1 |
| T-GCN | 15 phút | 86.6 | 75.4 | 90.2 | 14.3 |
| T-GCN | 30 phút | 85.6 | 72.8 | 89.7 | 15.8 |
| T-GCN | 60 phút | 85.0 | 70.0 | 89.9 | 19.0 |
| GRU-RT (GRU + residual + thời gian) | 15 phút | 87.0 | 80.5 | 89.2 | 12.6 |
| GRU-RT (GRU + residual + thời gian) | 30 phút | 87.0 | 78.3 | 89.8 | 14.6 |
| GRU-RT (GRU + residual + thời gian) | 60 phút | 87.1 | 73.8 | 91.4 | 18.6 |
| T-GCN-RT (residual + thời gian) | 15 phút | 86.6 | 78.5 | 89.2 | 13.7 |
| T-GCN-RT (residual + thời gian) | 30 phút | 86.0 | 75.7 | 89.3 | 15.5 |
| T-GCN-RT (residual + thời gian) | 60 phút | 86.2 | 73.3 | 90.3 | 19.2 |

## 7. Thảo luận

**Vì sao đồ thị (theo cách của T-GCN) không giúp nhiều?** Có ba lý do cộng lại. (a) Với chuẩn hóa (1), mỗi nút chỉ giữ khoảng một phần ba tín hiệu của chính nó. (b) Tương quan của *biến động* giữa các nút kề rất thấp (0.066), nên láng giềng ít báo trước cú sốc kế tiếp. (c) Phần thông tin "khu vực" mà láng giềng mang lại phần lớn đã nằm trong hồ sơ theo giờ của chính cảm biến. Cả ba đều là tính chất của dữ liệu và của phép chuẩn hóa, không phải giới hạn của ý tưởng đồ thị. Khi giữ trọng số riêng cho chính nút (tách self, DCRNN, Graph WaveNet), đồ thị có ích trở lại.

**Vì sao mô hình lớn không giúp?** Los-loop chỉ có khoảng 1 400 cửa sổ train. Các bằng chứng đều chỉ về quá khớp do thiếu dữ liệu, không phải thiếu sức tính: epoch tốt nhất rất sớm, độ lệch giữa seed lớn, cỡ đầy đủ không tốt hơn cỡ gọn, và GPU nhanh hơn CPU tới 16 lần (Graph WaveNet + res: 2.3 so với 36 phút mỗi run) mà sai số vẫn như nhau. Trên SZ-taxi (22 ngày) mọi kiến trúc hội tụ về cùng một mức, cho thấy bộ dữ liệu có một "trần" khoảng 4.4 với thông tin đầu vào hiện có. Kết luận đúng là "chưa kiểm chứng được trên dữ liệu đủ lớn", không phải "kiến trúc hiện đại kém": trên METR-LA (4 tháng), các bài gốc báo cáo lợi ích rõ rệt [5, 7].

**Tri thức miền quan trọng hơn kiến trúc.** Cùng một tri thức (cảm biến nào thường kẹt lúc nào) có thể được đưa vào bằng tay (LightGBM với hồ sơ theo giờ) khi dữ liệu ít, hoặc được học tự động (embedding của STID/STAEformer, đồ thị thích nghi của Graph WaveNet) khi đủ dữ liệu. Trộn hai cách có sai số ít tương quan với nhau cho kết quả tốt nhất trên cả hai bộ dữ liệu.

**Phản biện bài báo gốc.** (P1) Epoch được chọn theo tập test; chúng tôi đo được độ lạc quan cùng cỡ với lợi thế mà bài báo báo cáo. (P2) "15/30/45/60 phút" là sai số gộp các bước, không phải sai số tại tầm đó, nên làm sai số tầm xa có vẻ nhỏ hơn. (P3) Không có baseline persistence, trong khi persistence có MAE "15 phút" (3.15) thấp hơn T-GCN (3.18). (P4) Không báo cáo độ biến thiên hay kiểm định thống kê. (P5) Kết luận "tốt nhất trên mọi chỉ số" mâu thuẫn với chính Bảng 1, nơi MAE của GRU thấp hơn T-GCN ở cả 8 ô. (P6) Chuẩn hóa max trên toàn chuỗi để lộ thông tin của tập test. (P7) Baseline HA của SZ-taxi yếu bất thường.

**Hạn chế và mối đe dọa đến tính hợp lệ.** Tập test của Los-loop chỉ có khoảng 1.4 ngày, nên các kết luận về giờ cao điểm dựa trên 3 đợt cao điểm. Chỉ có một cách chia theo thời gian. Tập validation nhỏ (1 ngày) làm việc chọn cấu hình có nhiễu: Graph WaveNet đầy đủ + res tốt nhất trên validation nhưng không trên test. Ngân sách tinh chỉnh của các kiến trúc hiện đại có hạn. Kết quả GPU tái lập được về thống kê nhưng không tái lập từng bit.

## 8. Kết luận

Chúng tôi đã tái lập và kiểm chứng T-GCN trên Los-loop và SZ-taxi dưới một giao thức nghiêm ngặt. **GRU tái lập đúng bài báo; T-GCN gốc không vượt được GRU**, vì phép chuẩn hóa đồ thị làm loãng tín hiệu của chính nút. Sửa đúng chỗ đó (tách self/láng giềng) làm đồ thị có ích. Cải tiến hiệu quả nhất là cách đặt bài toán (residual, đặc trưng giờ) và tri thức miền (hồ sơ theo giờ của từng cảm biến). Mô hình lớn hơn chạy trên GPU không giúp khi dữ liệu chỉ có vài ngày. Mô hình cuối, chọn hoàn toàn bằng validation, là trộn theo tầm của LightGBM, Graph WaveNet và STAEformer. Nó đạt 6.174 / 3.459 trên Los-loop (−17.9% / −20.8% so với T-GCN gốc, tốt hơn mọi con số của bài báo) và 4.364 / 3.075 trên SZ-taxi (−7.0% / −8.1%), với ý nghĩa thống kê (p < 0.001 trên cả hai). Mô hình này cũng khắc phục được điểm yếu ở giờ cao điểm.

**Hướng phát triển:** (1) chạy lại toàn bộ trên METR-LA/PEMS-BAY (4–6 tháng; công cụ đã có trong `tools/prepare_large_dataset.py`); (2) conformal có điều kiện theo giờ để khoảng dự báo đủ độ phủ trong cao điểm; (3) điền giá trị thiếu ở đầu vào cho SZ-taxi (hiện số 0 vẫn đi vào mô hình); (4) dữ liệu sự kiện, tai nạn và thời tiết, vốn là nguồn chính của sai số lớn còn lại.

## Tài liệu tham khảo

1. L. Zhao, Y. Song, C. Zhang, Y. Liu, P. Wang, T. Lin, M. Deng, H. Li. *T-GCN: A Temporal Graph Convolutional Network for Traffic Prediction.* IEEE Transactions on Intelligent Transportation Systems, 21(9), 2020 (arXiv:1811.05320, 2019). Mã và dữ liệu: github.com/lehaifeng/T-GCN.
2. K. Cho et al. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP, 2014.
3. T. N. Kipf, M. Welling. *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR, 2017.
4. Y. Li, R. Yu, C. Shahabi, Y. Liu. *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting.* ICLR, 2018.
5. Z. Wu, S. Pan, G. Long, J. Jiang, C. Zhang. *Graph WaveNet for Deep Spatial-Temporal Graph Modeling.* IJCAI, 2019.
6. Z. Shao, Z. Zhang, F. Wang, W. Wei, Y. Xu. *Spatial-Temporal Identity: A Simple yet Effective Baseline for Multivariate Time Series Forecasting.* CIKM, 2022.
7. H. Liu, Z. Dong, R. Jiang, J. Deng, J. Deng, Q. Chen, X. Song. *STAEformer: Spatio-Temporal Adaptive Embedding Makes Vanilla Transformer SOTA for Traffic Forecasting.* CIKM, 2023.
8. G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS, 2017.
9. F. X. Diebold, R. S. Mariano. *Comparing Predictive Accuracy.* Journal of Business & Economic Statistics, 13(3), 1995.
10. H. R. Künsch. *The Jackknife and the Bootstrap for General Stationary Observations.* Annals of Statistics, 17(3), 1989.
11. J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, L. Wasserman. *Distribution-Free Predictive Inference for Regression.* Journal of the American Statistical Association, 113(523), 2018.

## Phụ lục A. Tái lập toàn bộ kết quả

```bash
pip install -r requirements.txt && python download_data.py          # dữ liệu Los-loop, SZ-taxi của tác giả
python run_suite.py --spec losloop:baselines,main,improve,variants,tuning,modern --jobs 4
python run_suite.py --spec sztaxi:baselines,main,improve,modern --jobs 4
python run_suite.py --spec losloop:modern_gpu sztaxi:modern_gpu --jobs 1 --device cuda   # 42 run GPU
python gbdt.py --dataset losloop --features 2 --num-leaves 127 --tag lgbm_best --seeds 42 123 2026
python analysis/verify_gpu_runs.py && python analysis/gpu_results.py
python analysis/blend.py --dataset losloop --members lgbm_best gwnet_res gru_res_time tgcn_rtsp gpu_gwnet_full_res gpu_staeformer_full --tag blend_gpu
python analysis/blend.py --dataset sztaxi --members lgbm_best stid_res gru_rtp gru gpu_gwnet gpu_staeformer --tag blend_gpu
python analysis/compare_models.py --dataset losloop && python analysis/modern_models.py --dataset losloop
python analysis/paper_tests.py && python analysis/baseline_compare.py && python analysis/paper_figures.py
python tools/build_paper.py                                          # bài báo này (md, docx, pdf)
```

## Phụ lục B. Mô hình huấn luyện được và cách đọc lên để dự báo

Mỗi mô hình học sâu là một tệp `.pt` tự chứa: trọng số, cấu hình kiến trúc, ma trận kề chuẩn hóa và thống kê chuẩn hóa của tập train. Mô hình LightGBM là một thư mục gồm 12 tệp cây (`h01.txt … h12.txt`, một tệp cho mỗi tầm) và `stats.npz` (thống kê train, Â, hồ sơ theo giờ). `predict.py` nạp được cả hai loại, lấy trung bình nhiều checkpoint (ensemble), dựng lại đặc trưng từ 12 mốc gần nhất của tệp CSV và cắt dự báo về ≥ 0:

```bash
python predict.py --checkpoint models/losloop_lgbm --input data/losloop/speed.csv --end-time "2012-03-07 07:30" --compare --sensors 4
```

```
LightGBM (12 boosters, one per horizon, features v2) | input ends 2012-03-07 07:30:00
                    forecast                          actual                                 
                      773869 767541 767542 717447     773869     767541     767542     717447
target_time                                                                                  
2012-03-07 07:35:00     67.6   64.9   23.9   51.9  67.625000  65.750000  18.125000  51.875000
2012-03-07 07:40:00     67.6   64.7   25.3   52.4  67.444444  66.111111  20.000000  48.333333
2012-03-07 07:45:00     67.6   65.5   22.2   53.2  68.000000  67.250000  18.125000  46.500000
2012-03-07 07:50:00     67.5   65.3   23.1   53.3  68.333333  63.888889  20.000000  50.222222
2012-03-07 07:55:00     67.2   66.1   22.8   53.1  67.875000  67.750000  24.750000  50.000000
2012-03-07 08:00:00     67.2   65.8   24.5   53.7  68.777778  60.666667  26.666667  51.555556
2012-03-07 08:05:00     66.9   65.5   24.3   53.8  66.500000  65.750000  20.500000  51.875000
2012-03-07 08:10:00     66.7   65.7   23.9   54.0  68.500000  65.000000  18.375000  45.625000
2012-03-07 08:15:00     66.7   65.6   23.2   54.3  66.555556  66.222222  21.777778  51.333333
2012-03-07 08:20:00     66.4   65.1   27.3   54.2  68.000000  64.875000  21.500000  54.625000
2012-03-07 08:25:00     66.4   65.0   26.2   54.0  67.333333  66.333333  21.833333  53.500000
2012-03-07 08:30:00     66.3   65.1   26.7   54.0  67.222222  67.000000  22.555556  53.111111
```

Bản trộn không cần mã riêng: lấy dự báo của các thành viên rồi cộng có trọng số theo Bảng 17/18. Trọng số được lưu trong `results/<dataset>/ensemble/blend_gpu/metrics.json`.

## Phụ lục C. Bảng đầy đủ mọi mô hình

*Bảng C1. Los-loop: mọi mô hình trên cùng tập test. Thời gian train: phút/run trên 1 nhân CPU, hoặc trên GPU với các dòng "(GPU)".*

| Mô hình | seed | tham số | RMSE val | RMSE test | MAE test | 15 phút | 60 phút | phút/run |
|---|---|---|---|---|---|---|---|---|
| Trộn theo tầm (có thành viên GPU): LightGBM + Graph WaveNet đầy đủ-res (GPU) + Graph WaveNet-res + STAEformer đầy đủ (GPU) — mô hình cuối | 3 | — | — | **6.174** | **3.459** | **5.36** / **3.03** | **7.20** / **4.10** | — |
| Trộn theo tầm (cũ): Graph WaveNet-res + LightGBM + GRU-RT + T-GCN-RTSP | 3 | — | — | **6.190** | **3.494** | **5.37** / **3.08** | **7.20** / **4.11** | — |
| Ensemble LightGBM v2, 127 lá (chọn theo val) (3 seed) | 3 | — | — | **6.438** | **3.578** | **5.63** / **3.17** | **7.46** / **4.21** | — |
| Ensemble LightGBM + GRU-RTP (+ hồ sơ giờ) | 3 | — | — | **6.452** | **3.726** | **5.65** / **3.30** | **7.49** / **4.41** | — |
| LightGBM v2, 127 lá (chọn theo val) | 3 | — | **5.339** | **6.467** ± <0.001 | **3.595** ± 0.005 | **5.66** / **3.19** | **7.48** / **4.22** | 5 |
| LightGBM (đặc trưng KG-TG) | 3 | — | **5.353** | **6.477** ± 0.020 | **3.618** ± 0.015 | **5.66** / **3.20** | **7.49** / **4.24** | 4 |
| LightGBM v2 (+ bất thường láng giềng/toàn mạng) | 1 | — | **5.348** | **6.481** | **3.613** | **5.67** / **3.20** | **7.54** / **4.27** | 6 |
| Graph WaveNet + residual (GPU) | 3 | 165,624 | **5.466** | **6.565** ± 0.052 | **3.741** ± 0.041 | **5.58** / **3.23** | **7.78** / **4.49** | 2 |
| Graph WaveNet + residual | 3 | 165,624 | **5.370** | **6.589** ± 0.117 | **3.674** ± 0.035 | **5.60** / **3.20** | **7.75** / **4.35** | 36 |
| T-GCN-RTSP (+ hồ sơ giờ) | 3 | 27,996 | **5.664** | **6.685** ± 0.026 | **4.100** ± 0.091 | **5.81** / **3.54** | **7.82** / **4.96** | 20 |
| Graph WaveNet cỡ đầy đủ + residual (GPU) | 3 | 301,048 | **5.369** | **6.685** ± 0.129 | **3.736** ± 0.062 | **5.63** / **3.22** | **7.93** / **4.46** | 3 |
| Graph WaveNet (GPU) | 3 | 165,624 | **5.458** | **6.693** ± 0.061 | **3.904** ± 0.051 | **5.65** / **3.35** | **8.03** / **4.71** | 2 |
| Graph WaveNet cỡ đầy đủ (GPU) | 3 | 301,048 | **5.427** | **6.752** ± 0.165 | **3.894** ± 0.138 | **5.68** / **3.36** | **8.02** / **4.64** | 3 |
| Ensemble GRU-RTP (+ hồ sơ giờ) (3 seed) | 3 | — | — | **6.809** | **4.034** | **5.97** / **3.55** | **7.93** / **4.81** | — |
| GRU-RTP (+ hồ sơ giờ) | 3 | 14,748 | **5.652** | **6.829** ± 0.006 | **4.054** ± 0.054 | **5.99** / **3.57** | **7.95** / **4.83** | 18 |
| Graph WaveNet | 1 | 165,624 | **5.592** | **6.860** | **4.164** | **5.85** / 3.68 | **8.06** / **4.87** | 42 |
| Ensemble GRU-RT (3 seed) | 3 | — | — | **6.911** | **4.012** | **5.80** / **3.38** | **8.29** / **4.97** | — |
| GRU-RT | 3 | 14,412 | **5.906** | **6.981** ± 0.063 | **4.065** ± 0.063 | **5.84** / **3.43** | **8.39** / **5.04** | 13 |
| T-GCN-RTS | 3 | 27,468 | **5.937** | **7.219** ± 0.054 | **4.156** ± 0.052 | **5.93** / **3.50** | **8.75** / **5.11** | 13 |
| STAEformer cỡ đầy đủ (GPU) | 3 | 1,258,932 | **5.940** | **7.220** ± 0.431 | **4.051** ± 0.173 | 6.20 / **3.55** | **8.45** / **4.74** | 111 |
| T-GCN tách self | 3 | 25,932 | **6.091** | **7.295** ± 0.060 | **4.124** ± 0.019 | **5.83** / **3.35** | **9.00** / **5.24** | 27 |
| T-GCN-RT | 3 | 14,220 | **6.158** | **7.375** ± 0.043 | **4.325** ± 0.029 | **6.10** / **3.60** | **8.89** / **5.37** | 12 |
| STAEformer cỡ đầy đủ + residual (GPU) | 3 | 1,258,932 | **6.113** | **7.418** ± 0.654 | **4.190** ± 0.297 | **6.10** / **3.53** | **8.89** / **5.12** | 82 |
| STID | 3 | 117,100 | **5.852** | **7.427** ± 0.205 | **4.156** ± 0.126 | **6.15** / **3.51** | **8.81** / **5.01** | 3 |
| STID + residual | 3 | 117,100 | **5.797** | **7.477** ± 0.220 | **4.169** ± 0.090 | 6.32 / **3.56** | **8.79** / **5.08** | 4 |
| GRU | 3 | 13,644 | **6.194** | **7.495** ± 0.006 | **4.175** ± 0.023 | **6.00** / **3.36** | 9.32 / **5.38** | 30 |
| T-GCN gốc — *baseline* | 3 | 13,452 | 6.284 | 7.516 ± 0.031 | 4.371 ± 0.037 | 6.16 / 3.67 | 9.13 / 5.39 | 24 |
| DCRNN-lite + residual | 1 | 67,212 | **5.982** | 7.560 | 4.387 | **6.12** / **3.63** | 9.19 / 5.44 | 50 |
| STAEformer (GPU) | 3 | 283,484 | 6.337 | 7.628 ± 0.533 | **4.261** ± 0.365 | 6.44 / 3.73 | **8.95** / **4.91** | 6 |
| DCRNN-lite | 1 | 67,212 | **5.864** | 7.863 | 4.562 | 6.19 / 3.81 | 9.64 / 5.58 | 51 |
| Hồi quy tuyến tính | 1 | — | — | 7.944 | 4.514 | 6.30 / **3.61** | 9.90 / 5.84 | — |
| Persistence | 1 | — | — | 8.418 | 4.408 | 6.45 / **3.56** | 10.85 / 5.77 | — |

*RMSE / MAE trung bình 12 tầm; "15 phút", "60 phút" = RMSE / MAE tại đúng bước đó; thời gian train trên 1 nhân CPU, có tranh chấp. Dòng "(GPU)": chạy trên GPU máy của bạn, 3 seed (42, 123, 2026), cùng giao thức; tệp kết quả không có RMSE validation và thời gian.*

*Số in đậm = tốt hơn T-GCN gốc (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*

*Bảng C2. SZ-taxi: mọi mô hình (mục tiêu ≠ 0).*

| Mô hình | seed | tham số | RMSE val | RMSE test | MAE test | 15 phút | 60 phút | phút/run |
|---|---|---|---|---|---|---|---|---|
| Trộn theo tầm (có thành viên GPU): STAEformer (GPU) + STID-res + Graph WaveNet (GPU) + LightGBM — mô hình cuối | 3 | — | — | **4.364** | **3.075** | **4.32** / **3.04** | **4.40** / **3.10** | — |
| Trộn theo tầm (cũ): STID-res + LightGBM + GRU-RTP + GRU | 3 | — | — | **4.402** | **3.106** | **4.35** / **3.06** | **4.44** / **3.14** | — |
| Graph WaveNet (GPU) | 3 | 162,548 | **3.802** | **4.428** ± 0.011 | **3.131** ± 0.008 | **4.38** / **3.09** | **4.47** / **3.16** | 9 |
| Graph WaveNet cỡ đầy đủ (GPU) | 3 | 295,924 | **3.801** | **4.436** ± 0.013 | **3.133** ± 0.007 | **4.38** / **3.09** | **4.48** / **3.17** | 5 |
| STAEformer (GPU) | 3 | 253,140 | **3.795** | **4.443** ± 0.016 | **3.139** ± 0.009 | **4.39** / **3.10** | **4.49** / **3.17** | 215 |
| STID | 3 | 108,292 | **3.829** | **4.445** ± 0.009 | **3.140** ± 0.005 | **4.39** / **3.09** | **4.49** / **3.18** | 4 |
| STAEformer cỡ đầy đủ (GPU) | 3 | 1,190,764 | **3.797** | **4.445** ± 0.012 | **3.141** ± 0.005 | **4.40** / **3.10** | **4.49** / **3.18** | 276 |
| STID + residual | 3 | 108,292 | **3.829** | **4.449** ± 0.007 | **3.143** ± 0.009 | **4.38** / **3.09** | **4.50** / **3.18** | 4 |
| STAEformer cỡ đầy đủ + residual (GPU) | 3 | 1,190,764 | **3.817** | **4.460** ± 0.011 | **3.152** ± 0.007 | **4.40** / **3.11** | **4.50** / **3.19** | 49 |
| Graph WaveNet cỡ đầy đủ + residual (GPU) | 3 | 295,924 | **3.813** | **4.460** ± 0.003 | **3.143** ± 0.002 | **4.40** / **3.10** | **4.51** / **3.18** | 5 |
| Graph WaveNet + residual (GPU) | 3 | 162,548 | **3.808** | **4.464** ± 0.015 | **3.146** ± 0.011 | **4.40** / **3.10** | **4.51** / **3.19** | 11 |
| Ensemble LightGBM v2, 127 lá (chọn theo val) (3 seed) | 3 | — | — | **4.484** | **3.163** | **4.44** / **3.12** | **4.51** / **3.19** | — |
| Ensemble LightGBM + GRU-RTP (+ hồ sơ giờ) | 3 | — | — | **4.486** | **3.174** | **4.44** / **3.13** | **4.52** / **3.21** | — |
| LightGBM v2, 127 lá (chọn theo val) | 3 | — | **3.853** | **4.494** ± 0.002 | **3.170** ± 0.001 | **4.45** / **3.13** | **4.53** / **3.20** | 3 |
| LightGBM (đặc trưng KG-TG) | 3 | — | **3.899** | **4.523** ± 0.002 | **3.199** ± 0.001 | **4.46** / **3.14** | **4.57** / **3.24** | 4 |
| Ensemble GRU-RTP (+ hồ sơ giờ) (3 seed) | 3 | — | — | **4.567** | **3.250** | **4.49** / **3.18** | **4.63** / **3.31** | — |
| GRU-RTP (+ hồ sơ giờ) | 3 | 14,100 | **3.979** | **4.584** ± 0.018 | **3.265** ± 0.016 | **4.50** / **3.19** | **4.64** / **3.32** | 6 |
| GRU-RT | 1 | 13,892 | **3.977** | **4.615** | **3.265** | **4.53** / **3.19** | **4.69** / **3.33** | 17 |
| GRU | 3 | 13,124 | **3.970** | **4.619** ± 0.001 | **3.269** ± 0.002 | **4.52** / **3.19** | **4.70** / **3.34** | 10 |
| Hồi quy tuyến tính | 1 | — | — | **4.661** | 3.348 | **4.55** / **3.25** | 4.76 / 3.43 | — |
| T-GCN gốc — *baseline* | 3 | 12,932 | 4.019 | 4.694 ± 0.004 | 3.346 ± 0.004 | 4.62 / 3.29 | 4.76 / 3.40 | 30 |
| T-GCN-RT | 1 | 13,700 | 4.583 | 5.280 | 3.780 | 5.16 / 3.68 | 5.37 / 3.85 | 29 |
| Persistence | 1 | — | — | 6.012 | 4.262 | 5.84 / 4.14 | 6.15 / 4.36 | — |

*Mọi sai số tính trên mục tiêu ≠ 0; RMSE / MAE trung bình 4 tầm; "15 phút", "60 phút" = tại đúng bước đó. Dòng "(GPU)": chạy trên GPU máy của bạn, 3 seed (42, 123, 2026), cùng giao thức; tệp kết quả không có RMSE validation và thời gian, cũng không có sai số từng bước trên mục tiêu ≠ 0 (—).*

*Số in đậm = tốt hơn T-GCN gốc (dòng baseline) ở cùng cột, so ở đúng số chữ số hiển thị; sai số thấp hơn là tốt hơn.*
