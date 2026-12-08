# Hướng Dẫn Nhanh DIQP CLI (Tiếng Việt)

Tài liệu này giải thích ngắn gọn các lệnh CLI (`diqp`), tham số phổ biến, và ý nghĩa các dòng kết quả tiếng Anh in ra trên terminal. Mọi báo cáo HTML sinh ra mặc định sử dụng **tiếng Việt** (`--lang vi`, có thể đổi sang `--lang en`).

> **Nguyên tắc an toàn tuyệt đối:** `diqp` chỉ **đọc (read-only)** thư mục dataset gốc (`dataset_root`). Mọi file cấu hình, cache, cơ sở dữ liệu và báo cáo chỉ được ghi ra thư mục `workspace` nằm hoàn toàn bên ngoài `dataset_root`.

---

## 1. Các lệnh CLI chính

| Lệnh | Mục đích | Ví dụ nhanh |
|---|---|---|
| `diqp inspect DATASET` | Kiểm tra nhanh định dạng, cấu trúc thư mục, ghép cặp ảnh-nhãn và cấu trúc XML (không ghi workspace). | `diqp inspect .\dataset --xml-sample` |
| `diqp init DATASET -w WS` | Tạo file cấu hình `diqp.yaml` trong `WS` ngoài thư mục dataset. | `diqp init .\dataset -w .\workspace` |
| `diqp scan DATASET -w WS` | Chỉ chạy kiểm tra cấu trúc cơ bản (Module A), nhanh, kiểm tra đọc ảnh & bbox hợp lệ. | `diqp scan .\dataset -w .\workspace` |
| `diqp analyze DATASET -w WS` | Chạy phân tích đầy đủ (Modules A–K, M) + xuất báo cáo HTML tiếng Việt. | `diqp analyze .\dataset -w .\workspace` |
| `diqp report -w WS` | Dựng lại `report/index.html` từ dữ liệu đã lưu trong lần chạy gần nhất (không đọc lại ảnh gốc). | `diqp report -w .\workspace --lang vi` |
| `diqp split-report DATASET` | Báo cáo phân bố split hiện có (nếu có) và cảnh báo trùng lặp xuyên split. | `diqp split-report .\dataset -w .\workspace` |
| `diqp plan-splits DATASET -w WS` | Mô phỏng chia train/val/test theo nhóm hoặc phân tầng và lưu manifest trong `workspace/splits/` (không di chuyển file). | `diqp plan-splits .\dataset -w .\workspace --strategy group_stratified` |
| `diqp review -w WS` | Mở giao diện web cục bộ (`127.0.0.1:8765`) để duyệt phát hiện và lưu ghi chú xem xét vào `diqp.sqlite`. | `diqp review -w .\workspace` |
| `diqp export-review -w WS` | Xuất danh sách phát hiện kèm trạng thái review ra JSONL / CSV để đội ngũ chỉnh nhãn xử lý. | `diqp export-review -w .\workspace` |
| `diqp compare RUN_A RUN_B -w WS` | So sánh 2 lần chạy (`run_id`) về thay đổi ảnh/nhãn, lớp và cảnh báo hồi quy chất lượng. | `diqp compare RUN_A RUN_B -w .\workspace` |
| `diqp audit-predictions DATASET -p PRED -w WS` | Đối chiếu dự đoán mô hình có sẵn với ground truth (Module L), kết hợp Cleanlab nếu đã cài và kiểm tra eval summary (Module P). | `diqp audit-predictions .\dataset -p .\preds.json -w .\workspace` |
| `diqp select-unlabeled UNLABELED_DIR -w WS` | Chọn top ảnh chưa gán nhãn đáng ưu tiên gán nhãn nhất bằng embedding diversity + novelty (Module N). | `diqp select-unlabeled .\unlabeled -w .\workspace -k 100` |

---

## 2. Giải thích các tham số thường dùng

- `--workspace`, `-w`: Đường dẫn thư mục lưu kết quả phân tích. Bắt buộc nằm ngoài `dataset_root`.
- `--mode quick | full`: `quick` chạy cấu trúc + thống kê nhanh; `full` (mặc định) chạy thêm trùng lặp, hình học, embedding/clustering, độ phủ, domain & policy, và hàng đợi mẫu khó.
- `--lang vi | en`: Ngôn ngữ của file báo cáo HTML (`vi` mặc định, `en` tiếng Anh).
- `--max-images N`: Chỉ lấy mẫu tối đa `N` ảnh đầu tiên để chạy thử nhanh.
- `--no-embeddings`: Bỏ qua bước trích xuất vector đặc trưng ảnh/crop (Modules D/E/F) nếu muốn chạy nhanh hơn.
- `--embedding-model local_stats_v1 | dinov2_vits14`: Chọn bộ trích xuất đặc trưng (`local_stats_v1` chạy CPU nhẹ sẵn có; `dinov2_vits14` cần cài thêm `diqp[embeddings]`).
- `--metadata-csv PATH`: Truyền thêm file CSV chứa metadata ngoài (ví dụ camera, ca chụp, người gán nhãn, thời tiết) khớp theo `relative_path` hoặc `image_id`.
- `--predictions`, `-p`: File COCO/DIQP JSON hoặc thư mục YOLO `.txt` chứa dự đoán mô hình để kiểm toán nhãn.
- `--eval-summary` / `--compare-eval`: File JSON tổng hợp kết quả đánh giá (eval) để kiểm tra mẫu số và so sánh delta hợp lệ.

---

## 3. Giải nghĩa các dòng kết quả tiếng Anh trên CLI

### Khi chạy `diqp inspect`
- `Files discovered: images=804, xml=804...`: Tổng số file ảnh và annotation tìm thấy đệ quy trong thư mục.
- `Layout: flat | nested | mixed`: Ảnh nằm phẳng một cấp hay chia theo thư mục con.
- `Matched image/annotation pairs: 804`: Số cặp ảnh–nhãn khớp tên (cùng thư mục gốc hoặc cấu trúc `images/`–`labels/` song song).
- `images_without_annotation` / `annotations_without_image`: Ảnh chưa có nhãn hoặc file nhãn mồ côi không thấy ảnh.
- `Detected annotation schema: labelme_xml (status=detected, confidence=...)`: Bộ phân tích tự nhận diện định dạng thành công và độ tin cậy.

### Khi chạy `diqp analyze`
- `Images: 804 (readable=804) | Objects: 6415 | Classes: 2`: Số ảnh đọc giải mã thành công, tổng số bounding box/polygon và số lớp nhãn.
- `Split status: not_provided | present | ambiguous`:
  - `not_provided`: Dataset chưa chia train/val/test — công cụ tự phân tích toàn tập bình thường.
  - `present`: Đã phát hiện các split hợp lệ.
  - `ambiguous`: Tên thư mục dễ nhầm với tên split nhưng chưa đủ rõ ràng; xem thêm `split-report`.
- `Findings: total=... | critical=..., high=..., medium=..., low=..., info=...`: Tổng số phát hiện theo **mức độ ưu tiên xử lý (Severity)** — *khác với độ chắc chắn (`confidence`)*.

### Khi chạy `diqp audit-predictions` & `select-unlabeled`
- `Matched TP`: Dự đoán khớp ground truth đúng lớp với IoU đạt ngưỡng.
- `Missing obj (FN)`: Mô hình có dự đoán tự tin nhưng ground truth chưa có box -> **ứng viên nghi thiếu nhãn**.
- `Extra GT (FP)`: Ground truth có nhãn nhưng mô hình không dự đoán ra -> có thể nhãn dư/nhầm hoặc mô hình yếu.
- `Wrong class`: Trùng vị trí (IoU cao) nhưng khác class giữa nhãn gốc và dự đoán.
- `Poor loc`: Cùng class nhưng IoU nằm dưới ngưỡng chuẩn (`poor_localization_iou_min <= IoU < iou_threshold`).
- `Cleanlab status: not_installed | completed`: Báo trạng thái bộ kiểm tra Cleanlab tùy chọn (`not_installed` nếu chưa cài gói `cleanlab`, DIQP vẫn chạy bình thường bằng thuật toán ghép cặp tối ưu Hungarian).
- `Active-learning shortlist ready: selected=K/Pool`: Xuất ra `shortlist.json`, `shortlist.csv`, và `image_paths.txt` trong `workspace/active_learning/` để đưa vào quy trình gán nhãn.

---

## 4. Phân loại thông tin (`info_category`) trong báo cáo & `findings.jsonl`

DIQP tách bạch rạch ròi giữa sự thật đo được và phán đoán gợi ý:
1. `verified_structural_issue`: Lỗi kỹ thuật xác thực 100% (ảnh hỏng, XML lỗi cú pháp, box ngoài khung hình, `xmin >= xmax`, đa giác tự cắt).
2. `measured_fact`: Số đo trực tiếp (tổng số ảnh, kích thước, độ sáng/độ mờ ước lượng từ pixel, SHA-256 trùng khít).
3. `statistical_observation`: Quan sát phân bố (lệch lớp, lát cắt độ phủ bị thiếu, khác biệt tỷ lệ box nhỏ giữa các nguồn/người gán nhãn).
4. `heuristic_review_candidate`: Ứng viên cần con người xem lại dựa trên pHash gần giống hoặc khoảng cách embedding (không mặc định là nhãn sai).
5. `model_disagreement`: Bất đồng giữa dự đoán mô hình và ground truth — **chỉ là tín hiệu kiểm tra, không phải ground truth**.

---

## 5. Cấu trúc thư mục đầu ra trong `workspace`

```text
workspace/
├── diqp.yaml                  # Cấu hình dự án đã khởi tạo
├── diqp.sqlite                # Lịch sử các lần chạy và trạng thái review của người dùng
├── cache/embeddings.sqlite    # Cache embedding để chạy lại nhanh hơn
├── splits/                    # File đề xuất chia tập (nếu chạy plan-splits)
├── active_learning/           # Danh sách ảnh chưa gán nhãn được chọn (nếu chạy select-unlabeled)
└── runs/<run_id>/
    ├── manifest.json          # Fingerprint dataset, phiên bản tool, môi trường
    ├── summary.json           # Toàn bộ tóm tắt JSON (cơ sở để dựng lại HTML)
    ├── findings.jsonl         # Danh sách chi tiết từng phát hiện (mỗi dòng 1 JSON)
    ├── statistics/*.csv       # Bảng thống kê từng class, từng ảnh, từng đối tượng, queue review
    ├── thumbnails/            # Ảnh thu nhỏ phục vụ xem nhanh trên báo cáo HTML
    └── report/index.html      # Báo cáo tương tác offline bằng tiếng Việt
```
