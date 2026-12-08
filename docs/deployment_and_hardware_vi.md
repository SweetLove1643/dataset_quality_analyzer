# Hướng Dẫn Cài Đặt & Vận Hành DIQP Theo Phần Cứng (CPU-only vs GPU CUDA)

Tài liệu này giúp AI Engineer triển khai nhanh **DIQP (`diqp`)** trên cả hai loại môi trường phổ biến: **máy chỉ có CPU (Laptop/Server văn phòng)** và **máy có GPU NVIDIA CUDA (Workstation/Training Server)**, đồng thời chọn đúng **1 trong 3 mức độ phân tích** để đạt tốc độ và hiệu quả tối ưu.

---

## 1. Bảng chọn 3 mức độ phân tích (Nhẹ — Trung bình — Chi tiết)

| Mức độ | Lệnh tổ hợp đơn (1 dòng) | Lệnh tương đương | Các module chạy | Khi nào nên dùng |
|---|---|---|---|---|
| **Mức 1 — Nhẹ / Nhanh** | `diqp quick-check DS -w WS` | `diqp analyze DS -w WS --mode quick` | **A** (cấu trúc), **B** (thống kê), **C** (trùng SHA-256) + **Đánh giá sẵn sàng Training** | Kiểm tra tức thì ngay sau khi tải/export dataset, CI/CD, hoặc dataset > 10.000 ảnh cần rà lỗi file hỏng trước. |
| **Mức 2 — Trung bình** | `diqp standard-check DS -w WS` | `diqp analyze DS -w WS --mode standard --with-split-report` | **A, B, C** (SHA-256 + pHash/dHash + Burst), **G** (BBox), **H** (Mask), **I** (độ phủ), **J** (nguồn), **K** (policy), **M** (mẫu khó), **Split Report** *(bỏ qua D/E/F Embedding)* | Máy **CPU-only** phân tích dataset vừa/lớn (~1.000–20.000 ảnh) cực nhanh mà vẫn đầy đủ hình học, độ phủ, trùng lặp pHash và gợi ý Training. |
| **Mức 3 — Chi tiết (Full)** | `diqp full-check DS -w WS` | `diqp analyze DS -w WS --mode full --with-split-report` | **Toàn bộ A → K, M + Split Report** *(tự tạo `diqp.yaml` nếu chưa có; tùy chọn `--plan-splits`, `--unlabeled-dir`, `--predictions`, `--eval-summary`)* | Nghiệm thu chất lượng toàn diện trước khi train chính thức: có thêm **Visual Embedding + HDBSCAN Clustering + Cross-Class Similarity**. |

> Ghi chú tương thích flag `--mode`: DIQP nhận cả `quick`/`fast`, `standard`/`medium`, `full`/`detailed`. Mọi mức đều sinh báo cáo HTML tiếng Việt kèm tab **Đánh giá & Gợi ý Training** và giữ nguyên **read-only** dữ liệu gốc.

---

## 2. Môi trường 1: CPU-only (Không cần GPU / PyTorch)

### 2.1. Cài đặt chuẩn
- **Windows PowerShell:**
  ```powershell
  .\scripts\setup_windows.ps1 -Profile cpu
  ```
- **Linux / macOS:**
  ```bash
  bash scripts/setup_linux.sh --profile cpu
  ```

### 2.2. Cách chạy tối ưu trên CPU-only
1. **Chạy hằng ngày với tốc độ cao (Mức 1 & Mức 2):**
   ```powershell
   .\.venv\Scripts\diqp.exe quick-check D:\path\to\dataset -w D:\path\to\workspace
   .\.venv\Scripts\diqp.exe standard-check D:\path\to\dataset -w D:\path\to\workspace
   ```
2. **Chạy chi tiết (Mức 3) trên CPU bằng encoder nhẹ mặc định `local_stats_v1`:**
   ```powershell
   .\.venv\Scripts\diqp.exe full-check D:\path\to\dataset -w D:\path\to\workspace --device cpu --embedding-model local_stats_v1
   ```
   - `local_stats_v1` (128 chiều RGB/HSV + edge-grid) chạy thuần CPU/NumPy với ~800 ảnh / ~6.400 crop chỉ mất vài chục giây và kết quả được cache vào `workspace/cache/embeddings.sqlite` cho các lần chạy sau.
   - **Không dùng máy CPU-only để huấn luyện** detector thị giác (`YOLO`, `RF-DETR`, `RT-DETR`): hãy chỉ dùng máy CPU để audit dataset và tham khảo cấu hình gợi ý trước khi đẩy sang máy GPU.

---

## 3. Môi trường 2: Có GPU NVIDIA (CUDA)

### 3.1. Cài đặt hỗ trợ GPU CUDA
Đảm bảo máy đã cài NVIDIA Driver tương thích CUDA 12.1 / 12.4 (`nvidia-smi` hoạt động bình thường):

- **Windows PowerShell:**
  ```powershell
  .\scripts\setup_windows.ps1 -Profile cuda -CudaTag cu124
  ```
- **Linux:**
  ```bash
  bash scripts/setup_linux.sh --profile cuda --cuda-tag cu124
  ```
*(Có thể đổi `-CudaTag cu121` nếu driver máy hỗ trợ CUDA 12.1.)*

Kiểm tra nhận GPU:
```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')"
```

### 3.2. Dùng DINOv2 trên GPU cho Module D / E / F / N
Mặc định DIQP bật `privacy.local_only = True`, do đó sẽ **không tự tải weights từ Internet** trong lúc phân tích trừ khi đã có cache Torch Hub cục bộ:
1. Tải trước repo/weights `dinov2_vits14` vào cache Torch Hub (`~/.cache/torch/hub/`) ở môi trường chuẩn bị một lần duy nhất:
   ```powershell
   .\.venv\Scripts\python.exe -c "import torch; torch.hub.load('facebookresearch/dinov2:main', 'dinov2_vits14', pretrained=True, trust_repo=True)"
   ```
2. Sau khi weights đã nằm trong cache local, chạy phân tích GPU hoàn toàn offline với `--batch-size` lớn hơn:
   ```powershell
   .\.venv\Scripts\diqp.exe full-check D:\path\to\dataset -w D:\path\to\workspace `
     --device cuda --embedding-model dinov2_vits14 --batch-size 64
   ```
*(Nếu chưa cần deep semantic DINOv2 hoặc chưa tải weights, `--embedding-model auto` hoặc `local_stats_v1` vẫn chạy tức thì không báo lỗi.)*

### 3.3. Gợi ý tài nguyên GPU khi chạy phân tích vs Training

| VRAM GPU | Chạy DIQP `full-check` (DINOv2 `vits14`/`vitb14`) | Huấn luyện tham khảo (chi tiết xem trong báo cáo HTML) |
|---|---|---|
| **4–6 GB VRAM** | `--embedding-model dinov2_vits14 --batch-size 16` (hoặc `local_stats_v1` CPU) | YOLO `n/s` `imgsz=640`, batch `8–16` |
| **8–12 GB VRAM** | `--embedding-model dinov2_vits14 --batch-size 32` | YOLO `s/m` `imgsz=640..960`, YOLO+SAHI tile `640`, RF-DETR `res=560/672` + `grad_accum=8` |
| **16–24+ GB VRAM** | `--embedding-model dinov2_vitb14 --batch-size 64` | YOLO `imgsz=1280` (P2 head) batch `8–16`, RF-DETR `res=896/1008` batch `4–8` (`AMP FP16/BF16`) |

---

## 4. Xử lý sự cố thường gặp

- **`EncoderUnavailableError: privacy.local_only=True and DINOv2 weights were not found`**: Máy chưa có sẵn cache weights DINOv2 trong Torch Hub. Hãy chạy bước tải weights ở mục 3.2, hoặc đổi về `--embedding-model local_stats_v1` / dùng `standard-check`.
- **Dataset lớn > 20.000 ảnh trên máy RAM/CPU hạn chế**: Chạy `quick-check` toàn tập trước, sau đó dùng `standard-check` (không trích xuất crop embeddings), hoặc thử nhanh bằng `--max-images 2000`.
- **Workspace nằm trong thư mục dataset (`WorkspaceSafetyError`)**: Luôn đặt `--workspace` ở ngoài thư mục `dataset/` (ví dụ `.\workspace` cạnh `.\dataset`, không đặt `.\dataset\.diq`).
- **Tối ưu ổ cứng nếu dataset có rất nhiều ảnh lỗi (`--no-debug-visuals`)**: Mặc định DIQP v0.7 tạo tối đa 80 ảnh debug/nhóm vào `run_dir/debug_visuals/`; thêm `--no-debug-visuals` nếu muốn tắt xuất ảnh vẽ BBox trực quan.
- **Điều chỉnh độ cắt BBox khi phân cụm (`--bbox-padding`)**: Modules E & F chạy trên từng BBox crop (`object_embeddings`). Dùng `--bbox-padding 0.0` nếu muốn cắt sát 100% đúng tọa độ BBox (mặc định `0.10` lấy thêm 10% viền).
