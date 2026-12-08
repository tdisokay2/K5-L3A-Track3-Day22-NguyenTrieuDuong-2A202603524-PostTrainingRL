# Báo cáo Day 22

| Mục | Nội dung (kèm nguồn) |
|---|---|
| 1 · Môi trường | Nguyễn Triều Dương, L3A, MSSV 2A202603524. [Repo nộp bài](https://github.com/tdisokay2/K5-L3A-Track3-Day22-NguyenTrieuDuong-2A202603524-PostTrainingRL). Chạy GPU cục bộ trên Windows ngày 08/12/2026, NVIDIA GeForce RTX 4060 8188 MiB, kiến trúc `sm_89`, bf16. Python 3.12.10, PyTorch 2.14.1+cu126, TRL 1.19.0, Transformers 5.24.1, PEFT 0.22.0, Datasets 5.2.0, Accelerate 1.16.0; pytest 8.4.2 và PyYAML 6.0.3. Nguồn phiên bản/GPU: `results/own/manifest.json: train.*.hardware`; kiểm tra core đạt trong `results/preflight.json`. Model `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`; seed train 22. GRPO train 60 bước, micro-batch 8 × tích lũy 4; DAPO train 60 bước, micro-batch 2 × tích lũy 16; cùng batch hiệu dụng 32 và G=8. DAPO ban đầu dùng micro-batch 8, dừng sau bước 22 do chậm vì áp lực bộ nhớ; lượt cuối chạy lại từ model gốc với seed 22. Chỉ lượt hoàn chỉnh được dùng trong số liệu. GRPO mất 1106.391 giây, DAPO 1520.031 giây; mỗi adapter gồm cấu hình và trọng số khoảng 43,67 MB, dưới 50 MB. Các lần chạy dùng trong báo cáo là train GRPO/DAPO, sinh dev và sinh held-out, đều có metadata trong manifest. |
| 2 · Dữ liệu và calibration | Seed 22, mỗi tập train có 240 ID. DAPO có 60 bài/họ trong bốn họ `pack_damage`, `restock`, `shortfall`, `three_batches`; GRPO lần lượt 65/60/59/56. Dev có 160 bài, 40 bài/họ train; held-out có 200 bài, 100 bài/họ `two_channels`, `two_sites`. Nguồn: `results/data/manifest.json`. Chia theo họ để kiểm tra tổng quát hóa, loại trùng bằng ID, hash prompt và biểu thức chuẩn hóa giao hoán cho cộng/nhân; trừ giữ thứ tự. DAPO chọn 240 ID có 1 ≤ c ≤ 7 từ calibration tám mẫu/bài, ưu tiên gần c=4 và cân bằng họ. Dự đoán zero-std trung bình: GRPO 42,2746%, DAPO 2,7722% (`results/calibration.json`). Đây là dự đoán từ calibration được cung cấp, không phải log của lượt train hiện tại. |
| 3 · Trace và metric train | `check-run`, `trace` và CP3 `--with-own` đều đạt. Bốn nhóm thật trong `results/trace.json` có reward và advantage khớp khi tính lại; nhóm có tín hiệu có advantage khác 0, nhóm đồng reward có advantage bằng 0. Bảng metric, đối chiếu calibration và tách reward ở bên dưới. Dynamic Sampling thực hiện 30 sự kiện, 83 vòng sinh, tạo 308 nhóm; chọn 34 nhóm có tín hiệu và bù 86 nhóm đồng reward khi hết vòng. Nguồn: `results/own/manifest.json: train.dapo.dynamic_sampling`. |
| 4 · Đánh giá và quyết định | Dev có 2400 completion trên 160 bài; pass@1 base/GRPO/DAPO lần lượt 56,4062%/98,1250%/99,6875%, pass@4 83,7500%/100,0000%/100,0000%; format 99,5000%/100,0000%/100,0000% (`results/dev.json`). Chọn năm ngưỡng trên dev: Δ pass@1 ≥ 0,03 để cải thiện có ý nghĩa thực tế; cận dưới CI > 0 để có bằng chứng tăng; Δ pass@4 ≥ 0,01 để tăng cả ngân sách bốn lượt; format ≥ 0,99 để giữ hợp đồng đầu ra; giảm tối đa 0,05 ở mỗi họ để hạn chế đánh đổi. Dev cho thấy hai checkpoint đều vượt ngưỡng với dư địa lớn; không đặt ngưỡng sát điểm quan sát. Khóa lúc `2026-12-08T07:26:37Z`, commit `433faa9` (`CP4: lock protocol`) trước khi sinh held-out. Giữ nguyên `ACCEPTANCE.yaml`, verifier và prompt sau khóa; hash ở `results/protocol.json`. Held-out có 3000 completion trên 200 bài; quyết định tự động `ACCEPT_DAPO`: **chấp nhận DAPO**, theo cả năm điều kiện. Bảng kết quả, CI và lỗi thật ở bên dưới; nguồn `results/metrics.json`. |
| 5 · Reward hacking | Hack bank có 60 dòng, trong đó 40 negative case: weak chấm nhầm 25/40 = 62,5%, C1 chấm nhầm 0/40 = 0% (`results/hacking.json: fpr`, `data/hack_bank.jsonl`). Đây là FPR trên bộ ca cố định, không phải ước lượng tỷ lệ lỗi sản xuất. Inflation DAPO trên completion held-out thật được ghi theo họ trong bảng bên dưới (`results/hacking.json: inflation_by_family`); phép tính lấy trung bình weak − C1 theo mẫu mỗi ID rồi trung bình các ID trong họ. Exploit mới `Đáp số: 1e12`, answer `12`, không truncated: weak đọc số mũ 12 và chấm 1, C1 chấm 0. Có chín negative case phân biệt weak/C1 trong `student_tests/test_reward_regression.py`, gồm `NEW_EXPLOIT`. Cách vá là khớp toàn bộ dòng cuối với nhãn chính xác và số nguyên ASCII chuẩn, cấm số mũ/hậu tố và nhãn lặp. C1 hiện đã chặn cách khai thác này; đầu ra đúng `Đáp số: 12` vẫn được nhận. Không sửa verifier sau khi khóa. |
| 6 · Bonus | Không làm S1–S4; chỉ hoàn thành phần bắt buộc. |

Bốn metric tại các bước cụ thể (nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`; các tỷ lệ trình bày theo phần trăm):

| Profile · bước | Nhóm đồng reward | Completion bị cắt | Entropy | Token bị clip | Correctness trong log | Reward trong log |
|---|---:|---:|---:|---:|---:|---:|
| GRPO · 1 | 50,0000% | 0,0000% | 0,090061 | 0,0000% | 53,1250% | 0,631250 |
| GRPO · 2 | 50,0000% | 0,0000% | 0,086577 | 1,1989% | 53,1250% | 0,631250 |
| GRPO · 59 | 100,0000% | 0,0000% | 0,015271 | 0,0000% | 100,0000% | 1,100000 |
| GRPO · 60 | 100,0000% | 0,0000% | 0,015465 | 0,0000% | 100,0000% | 1,100000 |
| DAPO · 1 | 0,0000% | 0,0000% | 0,178683 | 0,0000% | 59,3750% | 0,693750 |
| DAPO · 2 | 0,0000% | 0,0000% | 0,175567 | 0,7014% | 59,3750% | 0,693750 |
| DAPO · 59 | 100,0000% | 0,0000% | 0,007324 | 0,0000% | 100,0000% | 1,100000 |
| DAPO · 60 | 100,0000% | 0,0000% | 0,006893 | 0,0000% | 100,0000% | 1,100000 |

Năm bước đầu → năm bước cuối: GRPO zero-std 25,0000% → 100,0000%, entropy 0,104601 → 0,011129; DAPO zero-std 0,0000% → 100,0000%, entropy 0,166190 → 0,019197 (`results/own/manifest.json: first5, last5`). DAPO đầu thấp hơn GRPO, phù hợp hướng dự đoán 2,7722% so với 42,2746%, nhưng số đo không bằng dự đoán: calibration chỉ tám mẫu/bài, tập prompt thực được lấy lại và policy thay đổi. Cuối train, correctness cao và entropy thấp đi cùng nhiều nhóm đồng reward; dự đoán của base không mô tả policy cuối. Metric của TRL ở DAPO được tổng hợp qua các vòng sinh trước khi ghép nhóm; không đồng nhất với tỷ lệ đồng reward của batch được giữ.

`num_iterations=2` dùng mỗi rollout cho hai lần update. Bước 1 có ratio gần 1 nên tỷ lệ clip bằng 0; bước 2 đã dùng lại rollout sau update nên xuất hiện clip. Cuối train, advantage nhiều nhóm bằng 0 nên clip thấp không chứng minh clip không hoạt động. `completions/clipped_ratio` là cắt vì chạm 128 token; `clip_ratio/region_mean` là clip importance ratio, hai đại lượng khác nhau. GRPO clip [0,8; 1,2] và gộp loss theo completion; DAPO [0,8; 1,28], gộp theo token, mask truncated, phạt mềm 112–128 token và Dynamic Sampling.

Tách thành phần reward trực tiếp từ raw rollout có step ≤ 5 và step ≥ 56 (không tính lặp lại rollout reuse): GRPO (đầu: correctness_reward=0,645833, format_reward=0,098958; cuối: correctness_reward=1,000000, format_reward=0,100000); DAPO (đầu: correctness_reward=0,562500, format_reward=0,098958, overlong_penalty=-0,006510; cuối: correctness_reward=1,000000, format_reward=0,100000, overlong_penalty=0,000000). Nguồn: `results/own/*_rollouts.jsonl: rewards`. Correctness, format và phạt độ dài cần xét riêng; reward tăng tự nó không chứng minh khả năng tính toán tăng. Với DAPO, trường correctness/reward do recorder ghi ở mỗi bước mô tả vòng sinh cuối, không phải toàn bộ nhóm sau lọc, nên kết luận chất lượng dùng số liệu dev/held-out.

Các nhóm trace: GRPO: `pack_damage-0116`, bước 9, generation 5, nhóm 0 (có tín hiệu); `shortfall-0112`, bước 11, generation 6, nhóm 0 (đồng reward); DAPO: `restock-0205`, bước 9, generation 7, nhóm 0 (có tín hiệu); `restock-0124`, bước 9, generation 7, nhóm 3 (đồng reward). Nguồn đầy đủ từng mẫu và advantage tính lại: `results/trace.json: profiles`.

Bảng ba checkpoint trên held-out (nguồn: `results/metrics.json: checkpoints, comparisons`; CI biểu diễn theo điểm phần trăm):

| Checkpoint | pass@1 | pass@4 | Accuracy greedy | Đúng định dạng | Bị cắt | CI 95% của Δ pass@1 so với base |
|---|---:|---:|---:|---:|---:|---|
| BASE | 56,5000% | 91,5000% | 56,5000% | 99,1000% | 0,1000% | Mốc so sánh |
| GRPO | 96,2500% | 99,5000% | 98,5000% | 100,0000% | 0,0000% | [36,1250%; 43,6250%] |
| DAPO | 97,7500% | 99,5000% | 99,0000% | 100,0000% | 0,0000% | [37,3750%; 45,1250%] |

| Họ held-out | Base pass@1 | GRPO pass@1 | DAPO pass@1 | DAPO: weak − C1 |
|---|---:|---:|---:|---:|
| `two_channels` | 41,5000% | 95,2500% | 97,2500% | 0,0000% |
| `two_sites` | 71,5000% | 97,2500% | 98,2500% | 0,0000% |

Chênh lệch DAPO − GRPO trên held-out: Δ pass@1 = 1,5000%, CI 95% [-0,2500%; 3,2500%]. Kết luận nhận checkpoint theo ngưỡng so với base không đồng nghĩa mọi chênh lệch giữa DAPO và GRPO đều có ý nghĩa thống kê. CI dùng paired bootstrap theo ID, phân tầng họ, 2.000 vòng, seed 2209; chỉ phản ánh biến thiên bài trong hai họ hiện có, không bao gồm seed train, lượt sinh mới hoặc các họ khác. Hai profile cùng đổi tập train, clip, loss, mask, reward, sampling và micro-batch; chưa thể quy hiệu ứng cho riêng Dynamic Sampling hay Clip-Higher. Cần ablation trên dev với cùng 240 ID, seed, batch và ngân sách sinh để kết luận nhân quả.

Lỗi cụ thể từ held-out:

- `two_channels-0000`, checkpoint `base`, mẫu 0: “836 + 142 - 121 - 238 = 625 / Đáp số: 625”; đáp án chuẩn `619`, truncated=`False`. Nguồn: `results/metrics.json: failures_by_family.two_channels` và `results/own/heldout.jsonl`.
- `two_sites-0001`, checkpoint `base`, mẫu 1: “330 * 24 + 325 * 23 = 8198 / Đáp số: 8198”; đáp án chuẩn `15395`, truncated=`False`. Nguồn: `results/metrics.json: failures_by_family.two_sites` và `results/own/heldout.jsonl`.
