# Dự báo tốc độ giao thông bằng GRU, T-GCN và các mô hình không gian–thời gian hiện đại: tái lập, phản biện và cải tiến trên Los-loop và SZ-taxi

*Traffic speed forecasting with GRU, T-GCN and modern spatio-temporal models: a reproduction, a critique and improvements on Los-loop and SZ-taxi*

*Nhóm thực hiện: …………………… · Bài tập lớn môn Khai phá dữ liệu · Mã nguồn, kết quả từng lần chạy và mọi bảng số nằm trong kho mã của đề tài (thư mục results/ và reports/tables/); mọi con số trong bài được sinh tự động từ các tệp đó.*

## Tóm tắt

Bài báo T-GCN [1] đặt phép tích chập đồ thị (GCN) vào trong các cổng của mạng hồi quy GRU để dự báo tốc độ giao thông, và báo cáo rằng mô hình này tốt hơn mọi baseline trên hai bộ dữ liệu Los-loop và SZ-taxi. Chúng tôi cài đặt lại GRU, GCN và T-GCN bằng PyTorch rồi so chúng với 4 baseline cổ điển, 4 kiến trúc không gian–thời gian hiện đại (STID, DCRNN, Graph WaveNet, STAEformer; cấu hình cỡ đầy đủ chạy trên GPU) và một mô hình khai phá dữ liệu (LightGBM với khoảng 50 đặc trưng không gian–thời gian). Mọi mô hình dùng chung một giao thức nghiêm ngặt: chia 70/10/20 theo thời gian, chuẩn hóa chỉ bằng thống kê của tập train, chọn epoch và cấu hình bằng validation, 3 seed, kiểm định cặp Diebold–Mariano với bootstrap khối. Bốn kết quả chính: (i) GRU tái lập đúng bài báo, nhưng T-GCN *không* tốt hơn GRU (Los-loop: RMSE {{LL.tgcn.RMSE}} so với {{LL.gru.RMSE}}, p = 0.76). (ii) Nguyên nhân là phép chuẩn hóa ma trận kề chỉ để lại trung bình 32% trọng số cho tín hiệu của chính nút; chỉ cần tách riêng trọng số "bản thân / láng giềng", T-GCN đã tốt hơn GRU có ý nghĩa. (iii) Cải tiến lớn nhất đến từ cách đặt bài toán (học phần thay đổi so với giá trị cuối, đặc trưng giờ) và từ tri thức miền (hồ sơ tốc độ theo giờ của từng cảm biến), không phải từ mô hình lớn hơn: trên GPU, các cấu hình cỡ đầy đủ không tốt hơn cấu hình gọn. (iv) Mô hình cuối trộn LightGBM, Graph WaveNet và STAEformer theo từng tầm dự báo, với trọng số và cả bộ thành viên được chọn trên validation. Nó giảm RMSE/MAE {{LL.final.d_RMSE_%:absp}} / {{LL.final.d_MAE_%:absp}} so với T-GCN gốc trên Los-loop ({{LL.final.RMSE}} / {{LL.final.MAE}}) và {{SZ.final.d_RMSE_nz_%:absp}} / {{SZ.final.d_MAE_nz_%:absp}} trên SZ-taxi (mục tiêu ≠ 0). Trên Los-loop, nó còn tốt hơn con số T-GCN trong Bảng 1 của bài báo gốc ở cả 16/16 ô. Chúng tôi cũng định lượng các yếu tố làm kết quả của bài báo trở nên lạc quan: chọn epoch theo tập test, gộp sai số các tầm, thiếu baseline persistence.

**Abstract.** We re-implement GRU, GCN and T-GCN [1] and compare them, under one strict protocol (chronological 70/10/20 split, train-only normalisation, validation-based model selection, three seeds, Diebold–Mariano tests with block bootstrap), with classical baselines, four modern spatio-temporal architectures (STID, DCRNN, Graph WaveNet, STAEformer, the large ones trained on a GPU) and a gradient-boosting model with hand-crafted spatio-temporal features. GRU reproduces the published numbers, but T-GCN does not beat GRU; the cause is the adjacency normalisation, which leaves only about a third of the weight to a node's own signal. Larger models do not help on these small datasets, whereas re-framing the target (residual), time features and per-sensor time-of-day profiles do. A horizon-wise blend fitted on validation reduces RMSE/MAE by {{LL.final.d_RMSE_%:absp}}/{{LL.final.d_MAE_%:absp}} against T-GCN on Los-loop and by {{SZ.final.d_RMSE_nz_%:absp}}/{{SZ.final.d_MAE_nz_%:absp}} on SZ-taxi, and beats every Los-loop number reported for T-GCN in the original paper.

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

P_DATA_TABLE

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

P_MODELS_TABLE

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

*Bảng 4. Kết quả kiểm tra {{ver.n:int}} run GPU: mọi điều kiện đều đạt. Sai khác còn lại là sai số làm tròn của phép tính dấu phẩy động giữa GPU và CPU.*

P_VERIFY_TABLE

## 6. Kết quả

### 6.1 Tái lập bài báo (Q1)

Bảng 5 so các mô hình theo đúng cách tính của bài báo. Mỗi ô ghi RMSE / MAE / Accuracy / R², và mọi số tốt hơn T-GCN của bài báo được in đậm.

*Bảng 5. Los-loop theo cách tính của bài báo. Hàng "bài báo" chép từ Bảng 1 của [1] (chọn epoch theo test); hàng "chúng tôi" dùng giao thức nghiêm ngặt.*

PAPER_TABLE

- **GRU tái lập đúng bài báo:** RMSE "15 phút" 5.217 so với 5.218, và MAE của chúng tôi còn thấp hơn.
- **T-GCN thì không:** 5.552 so với 5.126 ở "15 phút". Để tách ảnh hưởng của giao thức, chúng tôi chạy lại GRU và T-GCN *đúng giao thức của tác giả* (Bảng 6, Hình 6). Dưới giao thức này, T-GCN vẫn đang hội tụ ở epoch 300 (6.01 → 5.52 → 5.36 qua các epoch 100/200/300), nên phần lớn khoảng cách đến từ ngân sách huấn luyện (3000 epoch) và từ việc chọn epoch theo test. Ở cùng ngân sách, T-GCN chưa vượt GRU.
- **Hai dòng tự nó là phản biện:** chính GRU của bài báo, và persistence (không học gì), đều có MAE thấp hơn T-GCN của bài báo ở cả 4 tầm.

*Bảng 6. Tái lập đúng giao thức của tác giả ("15 phút", 300 epoch cho Los-loop, 150 cho SZ-taxi).*

PAPER_PROTOCOL_TABLE

![Hình 6. RMSE test theo epoch dưới giao thức của tác giả. Đường chấm: con số trong bài báo; đường gạch: persistence trên đúng các cửa sổ test đó.](figures/paper_protocol_curves.png)

### 6.2 T-GCN có tốt hơn GRU không? (Q2)

*Bảng 7. Giai đoạn 2: T-GCN trên cùng dữ liệu, cùng cách chia (Los-loop, 3 seed). Số in đậm tốt hơn T-GCN gốc.*

PHASE2_TABLE

**Không.** Chênh lệch RMSE TB 12 tầm giữa T-GCN và GRU là +0.02 (KTC 95% [−0.12; +0.15], p = 0.76), và MAE của GRU thấp hơn rõ (4.18 so với 4.37). Có một điểm giao nhau theo tầm: ở 5 phút T-GCN kém cả persistence (4.86 so với 4.45), còn ở 45–60 phút T-GCN nhỉnh hơn GRU (60 phút: 9.13 so với 9.32).

**Cơ chế.** Theo (1), giá trị mà nút i "thấy" là Σⱼ Âᵢⱼxⱼ. Với chuẩn hóa của tác giả, phần dành cho chính nút trung bình chỉ 32% (Hình 5). Muốn dự báo yₜ₊₁ ≈ xₜ, mạng phải tự "gỡ trộn" 68% còn lại, điều mà một phép biến đổi dùng chung cho mọi nút không làm chính xác được. Bốn bằng chứng độc lập ủng hộ giả thuyết này:

1. **Liều–đáp ứng** (cùng seed 42): tăng self-loop từ 1 lên 2 (tỉ trọng 20% → 32%) đưa RMSE 5 phút của T-GCN từ 5.96 xuống 4.84. Tách hẳn self (tỉ trọng 100%) đưa xuống 4.23, bằng GRU.
2. **Permutation importance** (Hình 7): T-GCN dùng lịch sử của chính nút ít hơn hẳn các mô hình khác (ΔRMSE 3.6 so với 6.6 của GRU), và là mô hình duy nhất dựa nhiều vào láng giềng.
3. **Chữ ký theo tầm:** kém ở tầm ngắn (cần giá trị hiện tại chính xác), tốt hơn ở tầm xa (cần xu hướng khu vực). Đó đúng là hành vi của một bộ lọc thông thấp không gian.
4. **Sửa đúng chỗ thì hết lỗi:** chỉ thay Âx bằng [x, Âx]W, T-GCN đạt {{LL.tgcn_selfsep.RMSE}} ± {{LL.tgcn_selfsep.RMSE_sd}}, tốt hơn GRU có ý nghĩa (p = 0.010) và tốt hơn T-GCN gốc ({{LL.tgcn_selfsep.DM_p_vs_tgcn:p}}). Thông tin láng giềng có giá trị thật; vấn đề nằm ở *cách trộn*.

![Hình 7. Permutation importance trên tập test Los-loop. Trái: từng độ trễ. Phải: từng nguồn thông tin. T-GCN gốc (cam) dùng lịch sử chính nút ít nhất và láng giềng nhiều nhất.](figures/fi_importance_losloop.png)

### 6.3 Cải tiến và nghiên cứu cắt bỏ (Q3)

Bảng 8 thêm hoặc bỏ từng thành phần trên T-GCN, cùng seed 42.

*Bảng 8. Ablation trên Los-loop (seed 42). Số in đậm tốt hơn T-GCN gốc.*

ABLATION_TABLE

- **Residual sửa tầm ngắn, đặc trưng thời gian sửa tầm dài.** Residual đưa RMSE 5 phút từ 4.84 xuống 4.33. Đặc trưng thời gian đưa RMSE 60 phút từ 9.07 xuống 8.53. Kết hợp cả hai (RT) lấy được lợi ích ở cả hai đầu.
- **Đồ thị gây hại khi đã có RT, trừ khi tách self:** T-GCN-RT bỏ đồ thị (Â = I) tốt hơn có đồ thị (7.09 so với 7.35). T-GCN-RT tách self thì lấy lại lợi thế (7.17).
- **Một seed không đủ để kết luận:** loss theo đơn vị gốc cải thiện GRU-RT ở seed 42 nhưng không lặp lại qua 3 seed (7.14 ± 0.24 so với 6.98 ± 0.06).
- **Siêu tham số không phải đòn bẩy chính** (Bảng 9): cửa sổ L ∈ {6, 12, 24} và hidden ∈ {32, 64, 100} chỉ thay đổi RMSE ≤ 1.3%, so với −7% của GRU-RT so với GRU.

*Bảng 9. Cửa sổ đầu vào và số hidden units (seed 42).*

TUNING_TABLE

![Hình 8. Đóng góp của từng thành phần: thay đổi % RMSE/MAE so với T-GCN gốc (TB 12 tầm, seed 42).](figures/ablation_losloop.png)

### 6.4 Kiến trúc hiện đại, trên CPU và GPU (Q4)

Bảng 10 và 11 tổng hợp 7 cấu hình chạy trên GPU, so với T-GCN gốc. Bảng đầy đủ mọi mô hình nằm ở Phụ lục C.

*Bảng 10. Los-loop: các cấu hình chạy trên GPU (3 seed mỗi cấu hình).*

GPU_TABLE_LL

*Bảng 11. SZ-taxi: các cấu hình chạy trên GPU.*

GPU_TABLE_SZ

Các kiểm định cặp trả lời từng câu hỏi cụ thể:

*Bảng 12. Los-loop: kiểm định cặp cho các câu hỏi về phần cứng, kích thước và residual.*

P_TESTS_LL

*Bảng 13. SZ-taxi: kiểm định cặp.*

P_TESTS_SZ

Năm kết luận rút ra:

1. **Kết quả tái lập được giữa hai máy.** Graph WaveNet + residual cho {{LL.gpu.gwnet_res.RMSE}} ± {{LL.gpu.gwnet_res.RMSE_sd}} trên GPU và {{LL.gwnet_res.RMSE}} ± {{LL.gwnet_res.RMSE_sd}} trên CPU. Hai dự báo trung bình seed không khác nhau ({{LLT.q1.p:p}}). Cùng một seed không cho cùng một quỹ đạo huấn luyện trên phần cứng khác, nên 3 seed là cần thiết.
2. **Cỡ đầy đủ không tốt hơn cỡ gọn** cho Graph WaveNet: Los-loop {{LLT.q3.d:+.3f}} ({{LLT.q3.p:p}}); SZ-taxi còn kém hơn một chút ({{SZT.q4.d:+.3f}}, {{SZT.q4.p:p}}). Với STAEformer, cỡ gọn quá yếu và không ổn định trên Los-loop ({{LL.gpu.staeformer.RMSE}} ± {{LL.gpu.staeformer.RMSE_sd}}, kém cả T-GCN gốc). Cỡ đầy đủ tốt hơn cỡ gọn ({{LLT.q4.p:p}}) nhưng vẫn kém Graph WaveNet gọn.
3. **Mô hình lớn quá khớp sớm** (Hình 9, 10). Trên Los-loop, STAEformer cỡ đầy đủ có 1.26 triệu tham số cho khoảng 1 400 cửa sổ train. Nó đạt tốt nhất ở epoch 7–12, và độ lệch giữa các seed (0.43) lớn gấp hơn 70 lần GRU (0.006). GRU và T-GCN, với 13–14 nghìn tham số, hội tụ đều sau 65–101 epoch.
4. **Residual phụ thuộc dữ liệu:** trên Los-loop, residual giúp Graph WaveNet (cỡ gọn {{LL.gpu.gwnet.RMSE}} → {{LL.gpu.gwnet_res.RMSE}}), dù chênh lệch của dự báo trung bình seed chưa có ý nghĩa ({{LLT.q2.p:p}}). Trên SZ-taxi, residual làm tệ đi có ý nghĩa ({{SZT.q3.d:+.3f}}, {{SZT.q3.p:p}}): trên chuỗi nhiễu, neo dự báo vào giá trị cuối là neo vào nhiễu.
5. **Trên SZ-taxi, các mô hình tự học hồ sơ theo giờ dẫn đầu.** Graph WaveNet GPU ({{SZ.gpu.gwnet.RMSE_nz}}), STAEformer GPU ({{SZ.gpu.staeformer.RMSE_nz}}) và STID ({{SZ.stid.RMSE_nz}}) gần như ngang nhau. Graph WaveNet không khác STID ({{SZT.q1.p:p}}), còn dự báo trung bình seed của STAEformer tốt hơn STID có ý nghĩa ({{SZT.q2.p:p}}).

![Hình 9. Số tham số (thang log) và RMSE test, mỗi điểm là trung bình 3 seed (vạch: ± độ lệch chuẩn). Trên Los-loop (5 ngày train), thêm tham số không giúp mà còn tăng độ biến thiên; trên SZ-taxi (22 ngày), mọi kiến trúc hiện đại hội tụ về cùng một mức.](figures/paper_params.png)

![Hình 10. RMSE validation theo epoch (seed 42). Trên Los-loop, Graph WaveNet và STAEformer tốt nhất ở epoch 10–14 rồi dao động hoặc xấu đi; T-GCN gốc hội tụ chậm và đều (epoch 65 trên Los-loop, 116 trên SZ-taxi).](figures/paper_learning.png)

![Hình 11. Bảy cấu hình chạy trên GPU (trung bình ± độ lệch chuẩn 3 seed); đường đứng là các mốc chạy trên CPU.](figures/modern_gpu_configs.png)

### 6.5 LightGBM dựa vào thông tin gì? (ảnh hưởng của thuộc tính)

LightGBM v2 (127 lá, chọn theo validation) là mô hình đơn tốt nhất trên Los-loop: {{LL.lgbm_best.RMSE}} / {{LL.lgbm_best.MAE}}. Nó cũng cực kỳ ổn định giữa các seed (độ lệch chuẩn < 0.001). Tỉ trọng gain theo nhóm thông tin (Bảng 14, Hình 12) cho thấy:

*Bảng 14. Los-loop: tỉ trọng gain của từng nhóm đặc trưng theo tầm dự báo (TB 3 seed).*

LGBM_GROUPS

- **Hồ sơ theo giờ của chính cảm biến là nguồn thông tin số một**, chiếm khoảng 50% gain ở 5 phút và 65% ở 60 phút. Hai đặc trưng chính là độ lệch hiện tại so với hồ sơ ("đang chậm bất thường bao nhiêu") và thay đổi hồ sơ dự kiến tới t + k ("sắp vào hay ra giờ cao điểm"). Đây chính là thông tin mà các mạng học sâu ở mục 6.2 thiếu: sin/cos của giờ cho biết *bây giờ là mấy giờ*, nhưng không cho biết *cảm biến này thường kẹt lúc mấy giờ*.
- **Láng giềng đóng góp khoảng 11–21%**, đạt đỉnh ở tầm 15–25 phút. Điều này khớp với kết luận rằng đồ thị có ích nhất ở tầm trung và xa.
- Trên SZ-taxi, lịch sử của chính nút chiếm 27–33% gain (Bảng 15). Đó là trung bình hóa để lọc nhiễu, khớp với việc trung bình trượt là baseline mạnh ở đây.

*Bảng 15. SZ-taxi: tỉ trọng gain theo nhóm đặc trưng.*

P_LGBM_GROUPS_SZ

![Hình 12. LightGBM trên Los-loop: 15 đặc trưng quan trọng nhất (trái) và tỉ trọng từng nhóm thông tin theo tầm (phải).](figures/lgbm_importance_losloop.png)

### 6.6 Trộn theo tầm và chọn mô hình cuối

Hai bản trộn được so: bản cũ (chỉ thành viên CPU) và bản có thêm thành viên GPU. Thành viên GPU là cấu hình tốt nhất trên validation của mỗi kiến trúc: Graph WaveNet đầy đủ + res và STAEformer đầy đủ cho Los-loop; Graph WaveNet và STAEformer gọn cho SZ-taxi. Bản trộn được chọn chỉ bằng RMSE validation kiểm định chéo hai nửa (Bảng 16).

*Bảng 16. Chọn bản trộn trên validation.*

P_BLEND_SELECT

Trên cả hai bộ dữ liệu, bản có thành viên GPU có RMSE validation thấp hơn nên được chọn. Trên test, nó tốt hơn bản cũ {{LLT.q8.d:+.3f}} trên Los-loop (chưa có ý nghĩa, {{LLT.q8.p:p}}) và {{SZT.q7.d:+.3f}} trên SZ-taxi ({{SZT.q7.p:p}}). Trọng số (Hình 13, 14; Bảng 17, 18) cho thấy vì sao trộn có ích:

- **Los-loop:** LightGBM giữ khoảng 0.35–0.45 trọng số ở mọi tầm. Graph WaveNet-res (CPU) chiếm phần còn lại ở tầm ngắn, rồi Graph WaveNet cỡ đầy đủ (GPU) thay chỗ ở tầm 30–60 phút. STAEformer nhận 0.05–0.20. GRU-RT và T-GCN-RTSP gần như bằng 0, vì chúng dùng cùng thông tin với LightGBM nên sai số trùng nhau. Ensemble cần thành viên *đa dạng*, không nhất thiết là những thành viên mạnh nhất.
- **SZ-taxi:** STAEformer (0.35–0.45), STID-res (0.30–0.40) và Graph WaveNet (0.20–0.25) chia nhau trọng số. Ba mô hình mạnh ngang nhau nhưng khác kiến trúc nên sai số ít tương quan, và trộn giảm thêm khoảng 1–1.5% RMSE so với mô hình đơn tốt nhất.

*Bảng 17. Los-loop: trọng số của mô hình cuối theo tầm.*

P_BLEND_W_LL

*Bảng 18. SZ-taxi: trọng số của mô hình cuối theo tầm.*

P_BLEND_W_SZ

![Hình 13. Los-loop: trọng số trộn theo tầm dự báo (học trên validation).](figures/blend_gpu_weights_losloop.png)

![Hình 14. SZ-taxi: trọng số trộn theo tầm dự báo.](figures/blend_gpu_weights_sztaxi.png)

### 6.7 So sánh tổng hợp với baseline gốc

Phần này tổng hợp mọi mô hình so với hai mốc. Mốc thứ nhất là T-GCN *trong Bảng 1 của bài báo* (cách tính của bài báo; Bảng 19, 21). Mốc thứ hai là T-GCN *gốc do chúng tôi tái lập* (giao thức nghiêm ngặt; Bảng 20, 22). Dòng baseline được đánh dấu, và mọi số tốt hơn baseline được in đậm.

*Bảng 19. Los-loop, cách tính của bài báo.*

VS_PAPER_LL

*Bảng 20. Los-loop, giao thức nghiêm ngặt.*

VS_STRICT_LL

*Bảng 21. SZ-taxi, cách tính của bài báo (mọi mục tiêu).*

VS_PAPER_SZ

*Bảng 22. SZ-taxi, giao thức nghiêm ngặt.*

VS_STRICT_SZ

- **Los-loop, so với con số của bài báo:** mô hình cuối đạt "15 phút" {{LL.final.c15_RMSE}} / {{LL.final.c15_MAE}} / {{LL.final.c15_Acc}} / {{LL.final.c15_R2}} và "60 phút" {{LL.final.c60_RMSE}} / {{LL.final.c60_MAE}} / {{LL.final.c60_Acc}} / {{LL.final.c60_R2}}. T-GCN của bài báo đạt {{LL.paper_tgcn.c15_RMSE}} / {{LL.paper_tgcn.c15_MAE}} / {{LL.paper_tgcn.c15_Acc}} / {{LL.paper_tgcn.c15_R2}} và {{LL.paper_tgcn.c60_RMSE}} / {{LL.paper_tgcn.c60_MAE}} / {{LL.paper_tgcn.c60_Acc}} / {{LL.paper_tgcn.c60_R2}}. Như vậy mô hình cuối tốt hơn ở cả 16/16 ô (RMSE "60 phút" {{LL.final.dp_c60_RMSE_%:pct}}, MAE {{LL.final.dp_c60_MAE_%:pct}}), dù dùng giao thức chặt hơn và ít dữ liệu train hơn.
- **Los-loop, giao thức nghiêm ngặt:** {{LL.final.RMSE}} / {{LL.final.MAE}} so với {{LL.tgcn.RMSE}} / {{LL.tgcn.MAE}} của T-GCN gốc ({{LL.final.d_RMSE_%:pct}} RMSE, {{LL.final.d_MAE_%:pct}} MAE). Mọi cải tiến chính đều tốt hơn baseline có ý nghĩa (Hình 15). Chỉ DCRNN-lite ({{LL.dcrnn_res.DM_p_vs_tgcn:p}}) và GRU ({{LL.gru.DM_p_vs_tgcn:p}}) không khác T-GCN gốc.
- **SZ-taxi:** mô hình cuối đạt RMSE/MAE trên mục tiêu ≠ 0 là {{SZ.final.RMSE_nz}} / {{SZ.final.MAE_nz}}, so với {{SZ.tgcn.RMSE_nz}} / {{SZ.tgcn.MAE_nz}} ({{SZ.final.d_RMSE_nz_%:pct}} / {{SZ.final.d_MAE_nz_%:pct}}). So với con số của bài báo (mọi mục tiêu), nó tốt hơn ở 11/16 ô: RMSE từ "30 phút" trở đi ("60 phút" {{SZ.final.c60_RMSE}} so với {{SZ.paper_tgcn.c60_RMSE}}), cùng MAE và R² ở cả 4 tầm. RMSE "15 phút" vẫn cao hơn một chút ({{SZ.final.c15_RMSE}} so với {{SZ.paper_tgcn.c15_RMSE}}), và Accuracy không vượt ở tầm nào. Bảng 21 cho thấy Accuracy và R² có thể cho kết luận ngược nhau khi tập test khác nhau.

*Bảng 23. Los-loop: sai số tại từng bước (RMSE / MAE) của mô hình cuối.*

P_FINAL_STEPS_LL

*Bảng 24. SZ-taxi: sai số tại từng bước trên mục tiêu ≠ 0.*

P_FINAL_STEPS_SZ

![Hình 15. ΔRMSE (%) của từng mô hình so với T-GCN gốc, kèm khoảng tin cậy 95% (bootstrap khối) và p-value Diebold–Mariano. Dự báo trung bình các seed, cùng tập test.](figures/paper_forest.png)

![Hình 16. RMSE và MAE của mọi mô hình. Góc dưới–trái của đường chữ thập là vùng tốt hơn T-GCN gốc ở cả hai chỉ số.](figures/paper_scatter.png)

![Hình 17. Sai số tại từng tầm dự báo của các mô hình chính (TB 3 seed).](figures/paper_horizon.png)

### 6.8 Giờ cao điểm và trạng thái giao thông (Q5)

Giờ cao điểm ngày thường (7–9h, 16–19h) chỉ chiếm 24% mục tiêu test của Los-loop, nhưng MAE ở đó cao gấp 1.4–2 lần ngoài cao điểm. Bảng 25 tách tập test theo trạng thái giao thông.

*Bảng 25. Los-loop: MAE theo trạng thái giao thông (dự báo trung bình 3 seed). "Kẹt xe": tốc độ thực < 40 mph; "biến động mạnh": |yₜ₊ₖ − xₜ| > 10.*

MODERN_SUBSETS

- **Trước cải tiến, giờ cao điểm là điểm yếu chung.** Persistence có MAE thấp nhất trong cao điểm, còn T-GCN gốc kém nhất ở 15 phút (5.21 so với 4.20 của persistence).
- **Mô hình cuối khắc phục được điểm yếu này:** trong cao điểm, MAE 15 phút giảm xuống 3.99, thấp hơn cả persistence. MAE 60 phút giảm từ 8.59 (T-GCN gốc) xuống 5.89 (−31%). Khi kẹt xe, MAE 60 phút giảm từ 16.2 xuống 10.9. Hình 18 và 19 cho thấy nguyên nhân: mô hình biết cảm biến *đang ở khung giờ thường kẹt* (hồ sơ theo giờ), nên đón trước được đợt kẹt lúc 7h, thay vì trễ một tầm dự báo như T-GCN.

![Hình 18. MAE theo giờ trong ngày, dự báo trước 60 phút (vùng xám: giờ cao điểm ngày thường).](figures/paper_hourly.png)

![Hình 19. Los-loop, cảm biến 767542 trên toàn tập test. T-GCN gốc (cam) "hồi phục" quá sớm và trễ một nhịp khi kẹt xe bắt đầu; mô hình cuối (tím) bám sát đợt kẹt sáng 07/03 ở cả 15 và 60 phút.](figures/paper_example.png)

Trên SZ-taxi không có giờ cao điểm rõ rệt (Hình 18 phải; Bảng 26). Đồ thị lại có ích khi tốc độ biến động mạnh: trong tập con này, các mô hình có thông tin láng giềng (T-GCN, Graph WaveNet, LightGBM, mô hình cuối) đều tốt hơn GRU-RT không dùng đồ thị.

*Bảng 26. SZ-taxi: MAE theo trạng thái giao thông (mục tiêu ≠ 0).*

P_SZ_SUBSETS

### 6.9 SZ-taxi: một bộ dữ liệu khác hẳn

Kết luận Q2 lặp lại trên SZ-taxi: T-GCN gốc kém GRU có ý nghĩa ({{SZ.tgcn.RMSE_nz}} so với {{SZ.gru.RMSE_nz}} trên mục tiêu ≠ 0). Ngoài ra có ba điểm khác với Los-loop, và chính sự khác biệt đó là minh chứng cho cơ chế:

1. **Residual không giúp, thậm chí phá T-GCN** (T-GCN-RT: 5.28). Với chuỗi nhiễu, mô hình phải học *triệt tiêu* phần xₜ được cộng vào, điều đòi hỏi biết chính xác xₜ. GRU làm được, còn T-GCN chỉ thấy khoảng 26% giá trị của chính nút sau Â.
2. **STID và các mô hình có embedding nút/giờ thắng ở đây nhưng thua ở Los-loop.** Embedding "danh tính cảm biến × khung giờ" thực chất tự học hồ sơ theo giờ. Trên SZ-taxi, mỗi khung giờ được thấy khoảng 22 lần trong train, đủ để học; trên Los-loop chỉ khoảng 5 lần, nên các mô hình này quá khớp. Cùng một ý tưởng cho hai kết luận ngược nhau, tùy vào lượng dữ liệu.
3. **Baseline HA của bài báo cho SZ-taxi yếu bất thường:** 7.92, gần gấp đôi một trung bình trượt đúng nghĩa (4.17 trên cùng các cửa sổ, Bảng 6). Gần như toàn bộ "kỹ năng" mà bài báo báo cáo trên SZ-taxi đạt được bằng một trung bình trượt.

### 6.10 Độ tin cậy

**Ổn định theo seed** (Bảng 27). Các cấu hình chính có hệ số biến thiên của RMSE ≤ 1%. Ngoại lệ là các mô hình dễ quá khớp: loss đơn vị gốc 3.4%, STAEformer 6–9%.

*Bảng 27. Los-loop: trung bình ± độ lệch chuẩn qua 3 seed. Số in đậm tốt hơn T-GCN gốc.*

SEED_TABLE

**Độ lạc quan của việc chọn epoch theo test** (Bảng 28). Mọi run đều ghi lại RMSE test ở mỗi epoch (chỉ để đo, không dùng để chọn). Trên {{oracle.LL.n:int}} run Los-loop, chọn epoch theo test làm RMSE đẹp hơn trung bình {{oracle.LL.mean:.2f}}%, tối đa {{oracle.LL.max:.1f}}%. Hiệu ứng lớn nhất ở các mô hình dễ quá khớp: DCRNN-lite {{oracle.LL.max:.1f}}%, STAEformer cỡ đầy đủ + residual {{oracle.LL.gpu.max:.1f}}%. Con số nghe nhỏ, nhưng nó cùng cỡ với toàn bộ lợi thế 1.8% mà bài báo báo cáo cho T-GCN so với GRU ("15 phút" 5.13 so với 5.22). Trên SZ-taxi, chuỗi nhiễu làm đường test phẳng, nên hiệu ứng chỉ {{oracle.SZ.mean:.2f}}% ({{oracle.SZ.n:int}} run).

*Bảng 28. Los-loop: RMSE test khi chọn epoch theo validation và theo test.*

ORACLE_TABLE

**Độ bền khi dữ liệu đầu vào xấu** (Hình 20). Nhiễu Gauss nhỏ ảnh hưởng không đáng kể. Nhưng khi 5% đầu vào bị mất (đặt = 0), RMSE tăng 12–64%, nặng nhất ở các mô hình residual, vì chúng neo dự báo vào giá trị cuối. Khi triển khai, cần kiểm tra và điền giá trị thiếu trước khi dự báo, và cắt dự báo về miền vật lý [0, v_max] (đã cài trong `predict.py`).

![Hình 20. RMSE khi thêm nhiễu Gauss (trái) và khi một tỉ lệ đầu vào bị mất và đặt = 0 (phải).](figures/rel_robustness_losloop.png)

**Khoảng dự báo** (Bảng 29). Khoảng conformal 90% đạt độ phủ tổng 84–87%, nhưng chỉ 68–80% trong giờ cao điểm. Khoảng đúng cho cả ngày nhưng quá hẹp đúng lúc cần nhất, nên cần conformal có điều kiện theo giờ.

*Bảng 29. Los-loop: độ phủ của khoảng dự báo conformal 90%.*

CONFORMAL_TABLE

## 7. Thảo luận

**Vì sao đồ thị (theo cách của T-GCN) không giúp nhiều?** Có ba lý do cộng lại. (a) Với chuẩn hóa (1), mỗi nút chỉ giữ khoảng một phần ba tín hiệu của chính nó. (b) Tương quan của *biến động* giữa các nút kề rất thấp (0.066), nên láng giềng ít báo trước cú sốc kế tiếp. (c) Phần thông tin "khu vực" mà láng giềng mang lại phần lớn đã nằm trong hồ sơ theo giờ của chính cảm biến. Cả ba đều là tính chất của dữ liệu và của phép chuẩn hóa, không phải giới hạn của ý tưởng đồ thị. Khi giữ trọng số riêng cho chính nút (tách self, DCRNN, Graph WaveNet), đồ thị có ích trở lại.

**Vì sao mô hình lớn không giúp?** Los-loop chỉ có khoảng 1 400 cửa sổ train. Các bằng chứng đều chỉ về quá khớp do thiếu dữ liệu, không phải thiếu sức tính: epoch tốt nhất rất sớm, độ lệch giữa seed lớn, cỡ đầy đủ không tốt hơn cỡ gọn, và GPU nhanh hơn CPU tới 16 lần (Graph WaveNet + res: 2.3 so với 36 phút mỗi run) mà sai số vẫn như nhau. Trên SZ-taxi (22 ngày) mọi kiến trúc hội tụ về cùng một mức, cho thấy bộ dữ liệu có một "trần" khoảng 4.4 với thông tin đầu vào hiện có. Kết luận đúng là "chưa kiểm chứng được trên dữ liệu đủ lớn", không phải "kiến trúc hiện đại kém": trên METR-LA (4 tháng), các bài gốc báo cáo lợi ích rõ rệt [5, 7].

**Tri thức miền quan trọng hơn kiến trúc.** Cùng một tri thức (cảm biến nào thường kẹt lúc nào) có thể được đưa vào bằng tay (LightGBM với hồ sơ theo giờ) khi dữ liệu ít, hoặc được học tự động (embedding của STID/STAEformer, đồ thị thích nghi của Graph WaveNet) khi đủ dữ liệu. Trộn hai cách có sai số ít tương quan với nhau cho kết quả tốt nhất trên cả hai bộ dữ liệu.

**Phản biện bài báo gốc.** (P1) Epoch được chọn theo tập test; chúng tôi đo được độ lạc quan cùng cỡ với lợi thế mà bài báo báo cáo. (P2) "15/30/45/60 phút" là sai số gộp các bước, không phải sai số tại tầm đó, nên làm sai số tầm xa có vẻ nhỏ hơn. (P3) Không có baseline persistence, trong khi persistence có MAE "15 phút" (3.15) thấp hơn T-GCN (3.18). (P4) Không báo cáo độ biến thiên hay kiểm định thống kê. (P5) Kết luận "tốt nhất trên mọi chỉ số" mâu thuẫn với chính Bảng 1, nơi MAE của GRU thấp hơn T-GCN ở cả 8 ô. (P6) Chuẩn hóa max trên toàn chuỗi để lộ thông tin của tập test. (P7) Baseline HA của SZ-taxi yếu bất thường.

**Hạn chế và mối đe dọa đến tính hợp lệ.** Tập test của Los-loop chỉ có khoảng 1.4 ngày, nên các kết luận về giờ cao điểm dựa trên 3 đợt cao điểm. Chỉ có một cách chia theo thời gian. Tập validation nhỏ (1 ngày) làm việc chọn cấu hình có nhiễu: Graph WaveNet đầy đủ + res tốt nhất trên validation nhưng không trên test. Ngân sách tinh chỉnh của các kiến trúc hiện đại có hạn. Kết quả GPU tái lập được về thống kê nhưng không tái lập từng bit.

## 8. Kết luận

Chúng tôi đã tái lập và kiểm chứng T-GCN trên Los-loop và SZ-taxi dưới một giao thức nghiêm ngặt. **GRU tái lập đúng bài báo; T-GCN gốc không vượt được GRU**, vì phép chuẩn hóa đồ thị làm loãng tín hiệu của chính nút. Sửa đúng chỗ đó (tách self/láng giềng) làm đồ thị có ích. Cải tiến hiệu quả nhất là cách đặt bài toán (residual, đặc trưng giờ) và tri thức miền (hồ sơ theo giờ của từng cảm biến). Mô hình lớn hơn chạy trên GPU không giúp khi dữ liệu chỉ có vài ngày. Mô hình cuối, chọn hoàn toàn bằng validation, là trộn theo tầm của LightGBM, Graph WaveNet và STAEformer. Nó đạt {{LL.final.RMSE}} / {{LL.final.MAE}} trên Los-loop ({{LL.final.d_RMSE_%:pct}} / {{LL.final.d_MAE_%:pct}} so với T-GCN gốc, tốt hơn mọi con số của bài báo) và {{SZ.final.RMSE_nz}} / {{SZ.final.MAE_nz}} trên SZ-taxi ({{SZ.final.d_RMSE_nz_%:pct}} / {{SZ.final.d_MAE_nz_%:pct}}), với ý nghĩa thống kê ({{LL.final.DM_p_vs_tgcn:p}} trên cả hai). Mô hình này cũng khắc phục được điểm yếu ở giờ cao điểm.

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

PREDICT_GBDT_EXAMPLE

Bản trộn không cần mã riêng: lấy dự báo của các thành viên rồi cộng có trọng số theo Bảng 17/18. Trọng số được lưu trong `results/<dataset>/ensemble/blend_gpu/metrics.json`.

## Phụ lục C. Bảng đầy đủ mọi mô hình

*Bảng C1. Los-loop: mọi mô hình trên cùng tập test. Thời gian train: phút/run trên 1 nhân CPU, hoặc trên GPU với các dòng "(GPU)".*

MODERN_TABLE

*Bảng C2. SZ-taxi: mọi mô hình (mục tiêu ≠ 0).*

SZ_MODERN_TABLE
