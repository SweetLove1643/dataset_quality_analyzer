# Hướng Dẫn Nhanh DIQP CLI (Tiếng Việt)

Tài liệu này giải thích ngắn gọn các lệnh CLI (`diqp`), 3 mức độ phân tích (Nhẹ / Trung bình / Chi tiết), tham số phổ biến, và ý nghĩa các dòng kết quả tiếng Anh in ra trên terminal. Mọi báo cáo HTML sinh ra mặc định sử dụng **tiếng Việt** (`--lang vi`, có thể đổi sang `--lang en`).

> **Nguyên tắc an toàn tuyệt đối:** `diqp` chỉ **đọc (read-only)** thư mục dataset gốc (`dataset_root`). Mọi file cấu hình, cache, cơ sở dữ liệu và báo cáo chỉ được ghi ra thư mục `workspace` nằm hoàn toàn bên ngoài `dataset_root`.
>
> Xem thêm hướng dẫn chọn môi trường & phần cứng tại [docs/deployment_and_hardware_vi.md](deployment_and_hardware_vi.md).

---

## 1. Lệnh tổ hợp đơn theo 3 mức độ phân tích (Khuyên dùng)

| Mức độ | Lệnh chạy ngay (1 dòng) | Phạm vi phân tích |
|---|---|---|
| **Mức 1 — Nhẹ / Nhanh** | `diqp quick-check .\dataset -w .\workspace` | Cấu trúc (A) + Thống kê (B) + Trùng SHA-256 (C) + Đánh giá chất lượng % & Gợi ý Training + HTML tiếng Việt. |
| **Mức 2 — Trung bình (Tối ưu CPU)** | `diqp standard-check .\dataset -w .\workspace` | Toàn bộ Mức 1 + pHash/dHash/Burst (C) + Hình học BBox/Mask (G,H) + Độ phủ/Nguồn/Policy (I,J,K) + Mẫu khó (M) + Split Report *(bỏ qua Embedding D/E/F)*. |
| **Mức 3 — Chi tiết (Full)** | `diqp full-check .\dataset -w .\workspace` | Tự khởi tạo `diqp.yaml` nếu chưa có + Toàn bộ Modules A→K, M + Visual Embeddings/Clustering + Split Report + Đánh giá & Gợi ý Training *(hỗ trợ thêm `--plan-splits`, `--unlabeled-dir`, `--predictions`, `--eval-summary`)*. |

Bạn cũng có thể dùng lệnh `diqp analyze` trực tiếp với cờ `--mode quick|standard|full` (hoặc alias `fast|medium|detailed`):
```powershell
diqp analyze .\dataset -w .\workspace --mode standard --with-split-report --lang vi
```

---

## 2. Đầy đủ các lệnh CLI khác

| Lệnh | Mục đích | Ví dụ nhanh |
|---|---|---|
| `diqp inspect DATASET` | Kiểm tra nhanh định dạng, cấu trúc thư mục, ghép cặp ảnh-nhãn và cấu trúc XML (không ghi workspace). | `diqp inspect .\dataset --xml-sample` |
| `diqp init DATASET -w WS` | Tạo file cấu hình `diqp.yaml` trong `WS` ngoài thư mục dataset. | `diqp init .\dataset -w .\workspace` |
| `diqp scan DATASET -w WS` | Chỉ chạy kiểm tra cấu trúc cơ bản (Module A). | `diqp scan .\dataset -w .\workspace` |
| `diqp report -w WS` | Dựng lại `report/index.html` từ dữ liệu đã lưu trong lần chạy gần nhất (`--lang vi` hoặc `--lang en`). | `diqp report -w .\workspace --lang vi` |
| `diqp split-report DATASET` | Báo cáo phân bố split hiện có (nếu có) và cảnh báo trùng lặp xuyên split. | `diqp split-report .\dataset -w .\workspace` |
| `diqp plan-splits DATASET -w WS` | Mô phỏng chia train/val/test theo nhóm hoặc phân tầng và lưu manifest trong `workspace/splits/` (không di chuyển file). | `diqp plan-splits .\dataset -w .\workspace --strategy group_stratified` |
| `diqp review -w WS` | Mở giao diện web cục bộ (`127.0.0.1:8765`) để duyệt phát hiện và lưu ghi chú vào `diqp.sqlite`. | `diqp review -w .\workspace` |
| `diqp export-review -w WS` | Xuất danh sách phát hiện kèm trạng thái review ra JSONL / CSV để đội ngũ chỉnh nhãn xử lý. | `diqp export-review -w .\workspace` |
| `diqp compare RUN_A RUN_B -w WS` | So sánh 2 lần chạy (`run_id`) về thay đổi ảnh/nhãn, lớp và cảnh báo hồi quy chất lượng. | `diqp compare RUN_A RUN_B -w .\workspace` |
| `diqp audit-predictions DATASET -p PRED -w WS` | Đối chiếu dự đoán mô hình có sẵn với ground truth (Module L), kết hợp Cleanlab nếu đã cài và kiểm tra eval summary (Module P). | `diqp audit-predictions .\dataset -p .\preds.json -w .\workspace` |
| `diqp select-unlabeled UNLABELED_DIR -w WS` | Chọn top ảnh chưa gán nhãn đáng ưu tiên gán nhãn nhất bằng embedding diversity + novelty (Module N). | `diqp select-unlabeled .\unlabeled -w .\workspace -k 100` |

---

## 3. Các tham số thường dùng

- `--workspace`, `-w`: Đường dẫn thư mục lưu kết quả phân tích. Bắt buộc nằm ngoài `dataset_root`.
- `--mode quick | standard | full` (alias: `fast | medium | detailed`): Mức độ phân tích cho `diqp analyze`.
- `--lang vi | en`: Ngôn ngữ của báo cáo HTML (`vi` mặc định với giải thích tiếng Việt và thuật ngữ chuẩn; `en` toàn bộ tiếng Anh).
- `--device auto | cpu | cuda`: Chọn thiết bị cho bước Embedding (`full-check` / `select-unlabeled`).
- `--embedding-model local_stats_v1 | dinov2_vits14 | dinov2_vitb14`: Chọn bộ trích xuất đặc trưng (`local_stats_v1` chạy CPU sẵn có; `dinov2_*` chạy GPU/CPU khi đã có PyTorch & weights local).
- `--batch-size N`: Kích thước batch khi trích xuất Embedding (tăng lên `32`/`64` khi chạy GPU).
- `--bbox-padding RATIO`: Tỷ lệ nới viền quanh từng BBox crop cho Modules D/E/F (`0.0` = cắt sát BBox gốc, mặc định `0.10`).
- `--no-debug-visuals`: Tắt bước vẽ ảnh kiểm tra vào thư mục `debug_visuals/` nếu cần tiết kiệm dung lượng ổ cứng.
- `--max-images N`: Chỉ lấy mẫu tối đa `N` ảnh đầu tiên để chạy thử nhanh.
- `--metadata-csv PATH`: File CSV metadata ngoài (camera, ca chụp, người gán nhãn...) khớp theo `relative_path` hoặc `image_id`.
- `--predictions`, `-p`: File COCO/DIQP JSON hoặc thư mục YOLO `.txt` chứa dự đoán mô hình để kiểm toán nhãn.
- `--eval-summary` / `--compare-eval`: File JSON tổng hợp kết quả đánh giá (eval) để kiểm tra mẫu số và so sánh delta hợp lệ.

---

## 4. Giải nghĩa các dòng kết quả tiếng Anh trên CLI

- `Images: 804 (readable=804) | Objects: 6415 | Classes: 2`: Số ảnh giải mã được, tổng số box/polygon và số lớp nhãn.
- `Split status: not_provided | present | ambiguous`: Dataset chưa chia tập (`not_provided` vẫn phân tích bình thường), đã chia (`present`), hoặc tên thư mục dễ gây nhầm (`ambiguous`).
- `Findings: total=... | critical=..., high=..., medium=..., low=..., info=...`: Số phát hiện theo mức độ ưu tiên (`severity`).
- `Training readiness: ...%`: Chỉ số chất lượng tổng hợp dựa trên 6 nhóm tiêu chí minh bạch + kết luận khả năng training (tab **Đánh giá & Gợi ý Training** trong `report/index.html`).
- `Debug visuals: <N> annotated image(s) -> ...\debug_visuals`: Thư mục chứa ảnh đã vẽ sẵn BBox bất thường theo từng thư mục con (`cross_class_inconsistency/`, `visual_outliers/`, `duplicate_and_overlap_boxes/`, `geometry_anomalies/`, `model_disagreements/`, `empty_annotations/`, `near_duplicates/`), kèm `index.csv` và dải phóng to `#1..#6` cho box nhỏ. *(Modules E & F phân cụm trực tiếp trên từng BBox crop `object_embeddings`, không phân cụm trên toàn ảnh.)*
- `Cleanlab status: not_installed | completed`: Báo trạng thái bộ kiểm tra Cleanlab tùy chọn (`not_installed` nếu chưa cài `cleanlab`, thuật toán Hungarian của DIQP vẫn chạy bình thường).

---

## 5. Phân loại thông tin (`info_category`) trong báo cáo

1. `verified_structural_issue`: Lỗi kỹ thuật xác thực 100% (ảnh hỏng, XML lỗi cú pháp, box ngoài khung hình, `xmin >= xmax`, đa giác tự cắt).
2. `measured_fact`: Số đo trực tiếp (tổng số ảnh, độ sáng/độ mờ pixel, SHA-256 trùng khít).
3. `statistical_observation`: Quan sát phân bố (lệch lớp, lát cắt độ phủ bị thiếu, khác biệt policy giữa các nguồn).
4. `heuristic_review_candidate`: Ứng viên cần người xem lại dựa trên pHash gần giống hoặc khoảng cách Embedding (không mặc định là nhãn sai).
5. `model_disagreement`: Bất đồng giữa dự đoán mô hình và ground truth — chỉ là tín hiệu kiểm tra, không phải ground truth.
