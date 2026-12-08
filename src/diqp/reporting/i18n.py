"""Bilingual (Vietnamese default, English optional) UI labels and report translator."""

from __future__ import annotations

import copy
from typing import Any

I18N: dict[str, dict[str, str]] = {
    "vi": {
        "title": "Báo Cáo Chất Lượng Dataset DIQP",
        "header_sub": "Chỉ đọc dữ liệu gốc & cung cấp thông tin chẩn đoán",
        "header_run": "Mã phiên chạy",
        "header_dataset": "Thư mục Dataset",
        "header_format": "Định dạng",
        "header_mode": "Chế độ",
        "header_time": "Thời điểm tạo",
        "tab_overview": "Tổng quan",
        "tab_training": "Đánh giá & Gợi ý Training",
        "tab_structure": "Cấu trúc & Parser",
        "tab_composition": "Thành phần nhãn",
        "tab_dups_geom": "Trùng lặp & Hình học",
        "tab_visual": "Cụm ảnh & Tương đồng",
        "tab_coverage": "Độ phủ & Nguồn",
        "tab_integrity": "Phát hiện & Kiểm tra",
        "tab_model": "Mô hình & Mẫu khó",
        "tab_provenance": "Nguồn gốc & Cấu hình",
        "split_none": "Chưa cung cấp thông tin chia tập (split) — đang phân tích toàn bộ dataset như một tập hợp chung.",
        "split_present": "Đã phát hiện metadata chia tập — đang sử dụng cấu hình split hiện có.",
        "split_ambiguous": "Thông tin chia tập chưa rõ ràng — phân tích tiếp tục trên toàn bộ dataset và tạm tắt báo cáo từng split.",
        "kpi_quality": "Chất lượng tổng thể",
        "kpi_quality_btn": "Xem gợi ý Training",
        "kpi_images": "Tổng số ảnh",
        "kpi_readable_fmt": "{n} ảnh đọc được ({pct}%)",
        "kpi_objects": "Số đối tượng gán nhãn",
        "kpi_annotated_fmt": "{n} ảnh có đối tượng",
        "kpi_classes": "Số lớp (Class)",
        "kpi_sources_fmt": "Nhóm nguồn: {n}",
        "kpi_pairs": "Cặp ảnh - nhãn khớp",
        "kpi_unmatched_fmt": "{no_ann} chưa nhãn / {orphan} mồ côi",
        "kpi_verified": "Lỗi cấu trúc đã xác minh",
        "kpi_crit_high_fmt": "Nghiêm trọng: {c} | Cao: {h}",
        "findings_by_sev": "Phân bố phát hiện theo mức độ",
        "modules_status": "Trạng thái các Module phân tích",
        "col_module": "Module",
        "col_status": "Trạng thái",
        "col_note": "Ghi chú",
        "dims_title": "Các chiều chất lượng độc lập (Không gộp thành 1 điểm mù mờ)",
        "dim_ratio": "Tỷ lệ đạt",
        "dim_limits": "Giới hạn diễn giải",
        "recs_title": "Khuyến nghị dựa trên bằng chứng",
        "tr_gauge_title": "Đánh giá mức độ sẵn sàng huấn luyện (Training Readiness)",
        "tr_task_label": "Bài toán phát hiện",
        "tr_mode_label": "Chế độ phân tích",
        "tr_verdict_label": "Kết luận khả năng Training",
        "tr_profile_title": "Hồ sơ đặc trưng của Dataset",
        "tr_breakdown_title": "Điểm thành phần (Minh bạch trọng số & công thức)",
        "tr_component": "Thành phần",
        "tr_weight": "Trọng số hiệu dụng",
        "tr_score": "Điểm (%)",
        "tr_checklist_title": "Việc cần lưu ý / xử lý trước khi Training",
        "tr_priority": "Mức ưu tiên",
        "tr_models_title": "Gợi ý kiến trúc Model & Siêu tham số khởi điểm (YOLOv5-12, RF-DETR, RT-DETR, SAHI, Two-Stage)",
        "tr_hp_imgsz": "Kích thước ảnh / Resolution",
        "tr_hp_batch": "Batch size theo VRAM",
        "tr_hp_epochs": "Epochs / Patience",
        "tr_hp_optim": "Optimizer & Learning Rate",
        "tr_hp_aug": "Augmentation khuyên dùng",
        "tr_hp_pretrain": "Pretrained & Freeze",
        "tr_hp_vram": "Độ chính xác / VRAM dự kiến",
        "tr_hp_metric": "Metric theo dõi",
        "tr_starter_cmd": "Lệnh / Snippet tham khảo nhanh",
        "tr_hardware_title": "Hướng dẫn chọn môi trường: CPU-only vs GPU CUDA",
        "tr_cpu_title": "Máy chỉ có CPU (CPU-only)",
        "tr_cuda_title": "Máy có GPU NVIDIA (CUDA)",
        "sec_pairing": "Chẩn đoán ghép cặp & Cấu trúc thư mục",
        "sec_split_report": "Tóm tắt hiện trạng chia tập (Split Report)",
        "sec_diagnostics": "Cảnh báo từ Parser",
        "lbl_format_support": "Định dạng / Mức hỗ trợ",
        "lbl_layout": "Cấu trúc thư mục",
        "lbl_pairing_mode": "Chế độ ghép cặp",
        "lbl_pairing_counts": "Khớp cặp / Ảnh chưa nhãn / Nhãn mồ côi / Mơ hồ",
        "lbl_source_groups": "Các nhóm nguồn (Source group) phát hiện được",
        "lbl_split_status": "Trạng thái chia tập (Split)",
        "lbl_unsupported_types": "Kiểu annotation chưa hỗ trợ",
        "lbl_assumptions": "Giả định của bộ Parser",
        "lbl_none": "Không có",
        "col_code": "Mã",
        "col_sev": "Mức độ",
        "col_file": "Tệp nguồn",
        "col_line": "Dòng",
        "col_msg": "Thông điệp",
        "sec_class_dist": "Phân bố nhãn (Số đối tượng & Số ảnh chứa nhãn)",
        "sec_class_table": "Bảng thống kê chi tiết từng nhãn",
        "col_class": "Class",
        "col_objects": "Số đối tượng",
        "col_obj_pct": "Tỷ lệ ĐT %",
        "col_images": "Số ảnh",
        "col_img_pct": "Tỷ lệ ảnh %",
        "col_mean_obj": "TB ĐT/Ảnh",
        "col_small": "Nhỏ",
        "col_medium": "Trung bình",
        "col_large": "Lớn",
        "col_med_area": "Diện tích TB (px²)",
        "col_med_ar": "Tỷ lệ khung TB",
        "sec_size_buckets": "Phân bố kích thước tương đối",
        "sec_source_groups": "Phân bố theo nhóm nguồn (Source group)",
        "sec_obj_hist": "Số đối tượng trên mỗi ảnh",
        "sec_area_hist": "Diện tích tương đối BBox",
        "sec_coocc": "Ma trận đồng xuất hiện giữa các nhãn",
        "sec_dup": "Module C — Trùng lặp SHA-256, pHash/dHash, chuỗi liên tiếp & rò rỉ Split",
        "lbl_exact_dup": "Nhóm trùng khít 100% (SHA-256)",
        "lbl_phash_dup": "Nhóm gần trùng lặp (pHash)",
        "lbl_dhash_dup": "Nhóm gần trùng lặp (dHash)",
        "lbl_emb_dup": "Nhóm gần trùng theo Embedding",
        "lbl_burst_dup": "Chuỗi khung hình liên tiếp (Burst)",
        "lbl_leak_dup": "Nhóm rò rỉ xuyên Split (Leakage)",
        "sec_dup_groups": "Các nhóm gần trùng lặp / trùng khít tiêu biểu",
        "sec_geom": "Module G & H — Hình học BBox & Đa giác / Mask",
        "lbl_boxes_checked": "Tổng số BBox đã kiểm tra",
        "lbl_border_clipped": "BBox chạm / sát biên ảnh",
        "lbl_geom_cands": "Thống kê ứng viên hình học",
        "sec_geom_class": "Hình học theo từng Class",
        "sec_geom_source": "Hình học theo nhóm nguồn",
        "sec_seg_title": "Module H — Kiểm tra Segmentation / Đa giác",
        "sec_overlays": "Ảnh minh họa Segmentation Overlay",
        "sec_emb": "Module D, E & F — Không gian Embedding, Cụm ảnh & Tương đồng chéo nhãn",
        "emb_disclaimer": "Lưu ý: Điểm bất thường về thị giác hay lân cận Embedding chỉ là tín hiệu gợi ý để con người kiểm tra (heuristic), không đồng nghĩa nhãn sai.",
        "lbl_img_emb": "Số ảnh đã trích xuất Embedding",
        "lbl_obj_emb": "Số đối tượng đã trích xuất Embedding",
        "lbl_cache": "Cache Hits / Misses",
        "lbl_clus_cands": "Ứng viên từ phân cụm nội lớp (Module E)",
        "lbl_cross_cand": "Ứng viên nghi lẫn nhãn chéo lớp (Module F)",
        "sec_cross_pairs": "Cặp nhãn tương đồng cao trong không gian Embedding",
        "sec_crop_gallery": "Thư viện BBox Crop bất thường cần kiểm tra",
        "bbox_scope_banner": "Phân cụm nội lớp (Module E) và tương đồng chéo nhãn (Module F) chạy TRỰC TIẾP trên từng BBox crop (object_embeddings) — KHÔNG gom cụm trên toàn ảnh.",
        "sec_bbox_clusters": "Kết quả phân cụm BBox nội lớp theo từng Class (Module E)",
        "copy_path": "Copy đường dẫn ảnh",
        "copied": "Đã sao chép",
        "debug_folder_title": "Thư mục ảnh Debug trực quan (debug_visuals)",
        "debug_folder_note": "Mở thư mục bên dưới trong File Explorer để xem toàn bộ ảnh đã vẽ khung BBox bất thường + dải phóng to đối tượng nhỏ:",
        "debug_img_label": "Ảnh Debug đã vẽ BBox / Polygon",
        "raw_thumb_label": "Ảnh gốc thu nhỏ",
        "crop_all_cls": "Mọi Class",
        "crop_all_types": "Mọi loại bất thường",
        "crop_search_ph": "Tìm theo tên ảnh, đường dẫn, object_id...",
        "crop_empty": "Không có BBox crop nào khớp bộ lọc.",
        "crop_click_hint": "Nhấp vào thẻ ảnh bất kỳ để phóng to BBox & xem ảnh Debug toàn khung hình.",
        "bbox_detail_title": "Chi tiết BBox Crop & Ảnh Debug",
        "sec_cov": "Module I — Độ phủ điều kiện ảnh & Lát cắt thiếu / ít mẫu",
        "lbl_bright_b": "Phân bố độ sáng (Pixel)",
        "lbl_contrast_b": "Phân bố độ tương phản",
        "lbl_blur_b": "Phân bố độ nét / mờ",
        "lbl_crowd_b": "Phân bố mật độ đối tượng",
        "lbl_miss_combo": "Số tổ hợp Class × Nguồn/Kích thước bị thiếu (0 mẫu)",
        "lbl_under_combo": "Số tổ hợp ít mẫu (< ngưỡng)",
        "sec_miss_table": "Danh sách lát cắt thiếu / ít mẫu (trích mẫu)",
        "sec_dom": "Module J & K — Thiên lệch nguồn dữ liệu & Nhất quán quy ước gán nhãn",
        "lbl_src_cnt": "Số nhóm nguồn phân tích",
        "lbl_confound": "Class phụ thuộc nguồn (>=85% từ 1 nguồn)",
        "lbl_src_pred": "Chẩn đoán khả năng phân biệt nguồn (Source Predictability)",
        "lbl_policy_cnt": "Cảnh báo khác biệt quy ước gán nhãn (Module K)",
        "sec_src_profiles": "Hồ sơ chi tiết theo từng nhóm nguồn",
        "sec_confound_tbl": "Chi tiết Class bị phụ thuộc nguồn",
        "sec_findings": "Danh sách phát hiện chi tiết (Nhấp vào một dòng để xem bằng chứng & ảnh)",
        "btn_reset": "Đặt lại bộ lọc",
        "btn_prev": "Trang trước",
        "btn_next": "Trang sau",
        "btn_close": "Đóng",
        "all_sev": "Mọi mức độ",
        "all_info": "Mọi phân loại thông tin",
        "all_types": "Mọi loại phát hiện",
        "search_ph": "Tìm theo đường dẫn ảnh, class, giải thích...",
        "no_match": "Không có phát hiện nào khớp với bộ lọc hiện tại.",
        "matching_fmt": "{n} phát hiện phù hợp",
        "page_fmt": "Trang {p} / {m}",
        "col_info_cat": "Phân loại thông tin",
        "col_type": "Mã loại",
        "col_img_path": "Đường dẫn ảnh",
        "col_explain": "Giải thích chi tiết",
        "sec_model_audit": "Module L — Đối chiếu dự đoán của mô hình (Tín hiệu tham khảo, không phải Ground Truth)",
        "sec_eval_ev": "Module P — Bằng chứng đánh giá mô hình & So sánh tương thích",
        "sec_hard_ex": "Module M — Khai thác mẫu khó (4 hàng đợi tách biệt có giải thích)",
        "sec_manifest": "Hồ sơ phiên chạy (Manifest) & Môi trường thực thi",
        "lbl_run_id": "Mã phiên chạy (Run ID)",
        "lbl_tool_schema": "Phiên bản Tool / Schema",
        "lbl_fp": "Dataset Fingerprint",
        "lbl_py_plat": "Python / Hệ điều hành",
        "lbl_dev": "Thiết bị tính toán",
        "lbl_dur": "Thời gian chạy",
        "lbl_sampled": "Chế độ lấy mẫu (Sampled)",
        "lbl_parquet": "Xuất Parquet",
        "sec_limitations": "Giới hạn đã biết của báo cáo",
        "sec_config": "Cấu hình đã áp dụng (diqp.yaml)",
        "modal_title": "Chi tiết phát hiện",
        "modal_evidence": "Bằng chứng chi tiết",
        "modal_confidence": "Độ tin cậy tín hiệu",
        "modal_finding_id": "Mã phát hiện (Finding ID)",
        "modal_source_file": "Tệp nguồn",
        "modal_obj_cls": "Object ID / Class",
        "modal_limits": "Giới hạn diễn giải",
        "modal_action": "Hành động gợi ý cho người kiểm tra",
        "not_run_msg": "Module này chưa chạy ở chế độ hiện tại (hoặc chưa cung cấp dữ liệu đầu vào tương ứng).",
    },
    "en": {
        "title": "DIQP — Dataset Intelligence & Quality Report",
        "header_sub": "Informational & Read-Only Source",
        "header_run": "Run ID",
        "header_dataset": "Dataset",
        "header_format": "Format",
        "header_mode": "Mode",
        "header_time": "Generated",
        "tab_overview": "Overview",
        "tab_training": "Training Readiness",
        "tab_structure": "Structure & Parser",
        "tab_composition": "Composition",
        "tab_dups_geom": "Duplicates & Geometry",
        "tab_visual": "Visual Clusters",
        "tab_coverage": "Coverage & Policy",
        "tab_integrity": "Integrity & Findings",
        "tab_model": "Model Audit & Hard Examples",
        "tab_provenance": "Provenance & Config",
        "split_none": "No split metadata supplied — analyzing the full dataset as one pool.",
        "split_present": "Existing split metadata detected — using the configured mapping.",
        "split_ambiguous": "Split mapping is ambiguous — analysis continued on the full pool, and split-specific reports are disabled.",
        "kpi_quality": "Overall Quality",
        "kpi_quality_btn": "View Training Guide",
        "kpi_images": "Total Images",
        "kpi_readable_fmt": "{n} readable ({pct}%)",
        "kpi_objects": "Annotated Objects",
        "kpi_annotated_fmt": "{n} images with objects",
        "kpi_classes": "Classes",
        "kpi_sources_fmt": "Source groups: {n}",
        "kpi_pairs": "Paired Files",
        "kpi_unmatched_fmt": "{no_ann} no-ann / {orphan} orphan",
        "kpi_verified": "Verified Structural Issues",
        "kpi_crit_high_fmt": "Critical: {c} | High: {h}",
        "findings_by_sev": "Findings by Severity",
        "modules_status": "Analysis Modules Status",
        "col_module": "Module",
        "col_status": "Status",
        "col_note": "Note",
        "dims_title": "Independent Quality Dimensions (No Opaque Single Score)",
        "dim_ratio": "Ratio",
        "dim_limits": "Limitations",
        "recs_title": "Evidence-Based Recommendations",
        "tr_gauge_title": "Dataset Training Readiness Assessment",
        "tr_task_label": "Detected Task",
        "tr_mode_label": "Analysis Mode",
        "tr_verdict_label": "Trainability Verdict",
        "tr_profile_title": "Dataset Profile Summary",
        "tr_breakdown_title": "Quality Score Breakdown (Transparent Weights)",
        "tr_component": "Component",
        "tr_weight": "Effective Weight",
        "tr_score": "Score (%)",
        "tr_checklist_title": "Pre-Training Action Checklist",
        "tr_priority": "Priority",
        "tr_models_title": "Recommended Model Families & Starter Hyperparameters",
        "tr_hp_imgsz": "Image Size / Resolution",
        "tr_hp_batch": "Batch Size by VRAM",
        "tr_hp_epochs": "Epochs / Patience",
        "tr_hp_optim": "Optimizer & Learning Rate",
        "tr_hp_aug": "Recommended Augmentations",
        "tr_hp_pretrain": "Pretrained & Freeze",
        "tr_hp_vram": "Precision / Est. VRAM",
        "tr_hp_metric": "Target Metric",
        "tr_starter_cmd": "Starter Reference Command / Snippet",
        "tr_hardware_title": "Hardware Guidance: CPU-only vs GPU CUDA",
        "tr_cpu_title": "CPU-only Machine",
        "tr_cuda_title": "NVIDIA CUDA GPU Machine",
        "sec_pairing": "Pairing & Layout Diagnostics",
        "sec_split_report": "Split Report Summary",
        "sec_diagnostics": "Parser Diagnostics",
        "lbl_format_support": "Format / Support Level",
        "lbl_layout": "Layout Type",
        "lbl_pairing_mode": "Pairing Mode",
        "lbl_pairing_counts": "Paired / Unmatched Images / Orphan Annotations / Ambiguous",
        "lbl_source_groups": "Source Groups Detected",
        "lbl_split_status": "Split Status",
        "lbl_unsupported_types": "Unsupported Annotation Types",
        "lbl_assumptions": "Parser Assumptions",
        "lbl_none": "None",
        "col_code": "Code",
        "col_sev": "Severity",
        "col_file": "File",
        "col_line": "Line",
        "col_msg": "Message",
        "sec_class_dist": "Class Distribution (Objects vs Images Containing Class)",
        "sec_class_table": "Class Breakdown Table",
        "col_class": "Class",
        "col_objects": "Objects",
        "col_obj_pct": "Obj %",
        "col_images": "Images",
        "col_img_pct": "Img %",
        "col_mean_obj": "Mean Obj/Img",
        "col_small": "Small",
        "col_medium": "Medium",
        "col_large": "Large",
        "col_med_area": "Median Area (px²)",
        "col_med_ar": "Median Aspect",
        "sec_size_buckets": "Relative Size Buckets",
        "sec_source_groups": "Source Groups",
        "sec_obj_hist": "Objects per Image",
        "sec_area_hist": "BBox Relative Area",
        "sec_coocc": "Class Co-occurrence Matrix",
        "sec_dup": "Module C — Exact/Near Duplicates, Bursts & Split Leakage",
        "lbl_exact_dup": "Exact Duplicate Groups (SHA-256)",
        "lbl_phash_dup": "Perceptual Near-Duplicate Groups (pHash)",
        "lbl_dhash_dup": "Perceptual Near-Duplicate Groups (dHash)",
        "lbl_emb_dup": "Embedding Near-Duplicate Groups",
        "lbl_burst_dup": "Sequential Burst Groups",
        "lbl_leak_dup": "Cross-Split Leakage Groups",
        "sec_dup_groups": "Sample Duplicate / Near-Duplicate Groups",
        "sec_geom": "Modules G & H — Box Geometry & Segmentation Topology",
        "lbl_boxes_checked": "Valid BBoxes Analyzed",
        "lbl_border_clipped": "Border-Clipped BBoxes",
        "lbl_geom_cands": "Geometry Candidate Counts",
        "sec_geom_class": "Geometry by Class",
        "sec_geom_source": "Geometry by Source Group",
        "sec_seg_title": "Module H — Segmentation Quality",
        "sec_overlays": "Segmentation Overlay Samples",
        "sec_emb": "Modules D, E & F — Embedding Provenance, Clusters & Cross-Class Similarity",
        "emb_disclaimer": "Note: Visual outliers and embedding proximity are heuristic review signals, not proof of labeling errors.",
        "lbl_img_emb": "Images Embedded",
        "lbl_obj_emb": "Objects Embedded",
        "lbl_cache": "Cache Hits / Misses",
        "lbl_clus_cands": "Intra-Class Clustering Candidates (Module E)",
        "lbl_cross_cand": "Cross-Class Consistency Candidates (Module F)",
        "sec_cross_pairs": "Top Cross-Class Similar Pairs (Embedding Signal)",
        "sec_crop_gallery": "Candidate BBox Outlier Crops",
        "bbox_scope_banner": "Intra-class clustering (Module E) and cross-class similarity (Module F) run directly on per-BBox crops (object_embeddings), NOT whole-image vectors.",
        "sec_bbox_clusters": "Per-Class BBox Clustering Summary (Module E)",
        "copy_path": "Copy image path",
        "copied": "Copied",
        "debug_folder_title": "Annotated Debug Visuals Folder (debug_visuals)",
        "debug_folder_note": "Open this folder in your file manager to visually inspect annotated BBoxes and zoomed tiny-object inset strips:",
        "debug_img_label": "Annotated Debug Image",
        "raw_thumb_label": "Image Thumbnail",
        "crop_all_cls": "All classes",
        "crop_all_types": "All anomaly types",
        "crop_search_ph": "Search image path, object_id...",
        "crop_empty": "No candidate BBox crops match filters.",
        "crop_click_hint": "Click any crop card to inspect the BBox alongside the full annotated debug frame.",
        "bbox_detail_title": "BBox Crop & Debug Frame Detail",
        "sec_cov": "Module I — Condition Coverage & Missing/Underrepresented Slices",
        "lbl_bright_b": "Brightness Buckets",
        "lbl_contrast_b": "Contrast Buckets",
        "lbl_blur_b": "Blur Buckets",
        "lbl_crowd_b": "Crowding Buckets",
        "lbl_miss_combo": "Missing Class x Source/Scale Combinations",
        "lbl_under_combo": "Underrepresented Combinations",
        "sec_miss_table": "Missing / Underrepresented Slices (Sample)",
        "sec_dom": "Modules J & K — Domain/Source Bias & Annotation Policy Consistency",
        "lbl_src_cnt": "Source Groups Analyzed",
        "lbl_confound": "Confounded Classes (>=85% single source)",
        "lbl_src_pred": "Source Predictability Diagnostic",
        "lbl_policy_cnt": "Policy Consistency Candidates (Module K)",
        "sec_src_profiles": "Per-Source Group Profiles",
        "sec_confound_tbl": "Class/Source Confounding Details",
        "sec_findings": "Filterable Findings Log (Click any row for full evidence & thumbnail)",
        "btn_reset": "Clear Filters",
        "btn_prev": "Previous",
        "btn_next": "Next",
        "btn_close": "Close",
        "all_sev": "All severities",
        "all_info": "All classifications",
        "all_types": "All finding types",
        "search_ph": "Search path, class, explanation...",
        "no_match": "No findings match the current filters.",
        "matching_fmt": "{n} matching finding(s)",
        "page_fmt": "Page {p} of {m}",
        "col_info_cat": "Classification",
        "col_type": "Type",
        "col_img_path": "Image Path",
        "col_explain": "Explanation",
        "sec_model_audit": "Module L — Model-Assisted Label Audit (Disagreement Signal, Not Ground Truth)",
        "sec_eval_ev": "Module P — Existing Evaluation Evidence & Compatible Comparison",
        "sec_hard_ex": "Module M — Multi-Queue Hard-Example Mining",
        "sec_manifest": "Run Manifest & Environment Provenance",
        "lbl_run_id": "Run ID",
        "lbl_tool_schema": "Tool / Schema Version",
        "lbl_fp": "Dataset Fingerprint",
        "lbl_py_plat": "Python / Platform",
        "lbl_dev": "Compute Device",
        "lbl_dur": "Duration",
        "lbl_sampled": "Sampled Run",
        "lbl_parquet": "Parquet Exports",
        "sec_limitations": "Known Limitations",
        "sec_config": "Resolved Configuration (diqp.yaml)",
        "modal_title": "Finding Detail",
        "modal_evidence": "Evidence",
        "modal_confidence": "Confidence",
        "modal_finding_id": "Finding ID",
        "modal_source_file": "Source File",
        "modal_obj_cls": "Object ID / Class",
        "modal_limits": "Limitations",
        "modal_action": "Recommended Action",
        "not_run_msg": "This module was not executed in this run (or optional input was not provided).",
    },
}

_MODULE_NAMES_VI: dict[str, str] = {
    "module_a_structural": "Module A — Kiểm tra cấu trúc tệp & nhãn",
    "module_b_statistics": "Module B — Thống kê phân bố Dataset",
    "module_c_duplicates": "Module C — Trùng lặp, chuỗi liên tiếp & rò rỉ Split",
    "module_d_embeddings": "Module D — Trích xuất Visual Embeddings & Cache",
    "module_e_clustering": "Module E — Phân cụm nội lớp & điểm bất thường",
    "module_f_cross_class": "Module F — Tương đồng thị giác chéo nhãn",
    "module_g_geometry": "Module G — Chất lượng hình học BBox",
    "module_h_segmentation": "Module H — Hình học Polygon / Mask",
    "module_i_coverage": "Module I — Độ phủ điều kiện & đa dạng mẫu",
    "module_j_domain": "Module J — Thiên lệch nguồn & Domain Shift",
    "module_k_policy": "Module K — Nhất quán quy ước gán nhãn",
    "module_l_model_audit": "Module L — Kiểm toán theo dự đoán mô hình",
    "module_m_hard_examples": "Module M — Khai thác mẫu khó (4 hàng đợi)",
    "module_p_evaluation_evidence": "Module P — Bằng chứng đánh giá mô hình",
}

_STATUS_VI: dict[str, str] = {
    "completed": "Hoàn tất",
    "skipped": "Bỏ qua",
    "assessed": "Đã đánh giá",
    "not_supplied": "Chưa cung cấp",
    "not_applicable": "Không áp dụng",
    "informational": "Tham khảo",
    "blocked": "Chặn",
    "available": "Khả dụng",
    "not_installed": "Chưa cài gói tùy chọn",
    "disabled": "Đã tắt",
    "incompatible": "Không tương thích",
}

_SEV_VI: dict[str, str] = {
    "critical": "Nghiêm trọng",
    "high": "Cao",
    "medium": "Trung bình",
    "low": "Thấp",
    "info": "Thông tin",
}

_INFO_CAT_VI: dict[str, str] = {
    "verified_structural_issue": "Lỗi cấu trúc xác minh",
    "measured_fact": "Số đo trực tiếp",
    "statistical_observation": "Quan sát thống kê",
    "heuristic_review_candidate": "Ứng viên xem xét (Heuristic)",
    "model_disagreement": "Bất đồng với mô hình",
    "recommendation": "Khuyến nghị",
    "unknown_not_assessed": "Chưa đánh giá",
}

_DIM_TITLES_VI: dict[str, str] = {
    "structural_integrity": "1. Toàn vẹn cấu trúc tệp & giải mã",
    "geometry_and_annotations": "2. Chất lượng BBox & Nhãn",
    "coverage_and_balance": "3. Độ phủ & Cân bằng lớp",
    "redundancy_and_leakage": "4. Trùng lặp & Rò rỉ Split",
    "segmentation_integrity": "5. Toàn vẹn Polygon / Mask",
    "visual_consistency": "6. Nhất quán thị giác (Clustering / Embedding)",
    "model_agreement": "7. Đối chiếu mô hình (Tùy chọn)",
}

_QUEUE_NAMES_VI: dict[str, str] = {
    "annotation_review_candidates": "Hàng đợi 1 — Ứng viên cần rà soát nhãn",
    "model_failure_candidates": "Hàng đợi 2 — Bất đồng / Lỗi từ mô hình",
    "rare_coverage_candidates": "Hàng đợi 3 — Mẫu hiếm / Độ phủ mỏng",
    "difficult_but_valid_examples": "Hàng đợi 4 — Mẫu khó nhưng hợp lệ (đông đúc / nhỏ / che khuất)",
}


def _translate_reason_vi(mod_id: str, reason: str) -> str:
    low = reason.lower()
    if "not applicable" in low or "no polygon" in low:
        return "Không áp dụng (dataset không có polygon hoặc mask)."
    if "no predictions supplied" in low:
        return "Chưa cung cấp file dự đoán mô hình (dùng --predictions hoặc 'diqp audit-predictions')."
    if "no evaluation summary" in low:
        return "Chưa cung cấp file kết quả đánh giá (--eval-summary)."
    if "skipped in scan/quick mode" in low or "skipped in 'quick' mode" in low:
        return "Đã bỏ qua ở chế độ quick/scan."
    if "skipped in 'standard' mode" in low:
        return "Đã bỏ qua ở chế độ standard (tối ưu tốc độ CPU không chạy Embedding)."
    if "requires module d" in low:
        return "Yêu cầu kết quả Embedding từ Module D (chỉ chạy ở chế độ full)."
    if "disabled in configuration" in low:
        return "Đã tắt trong tệp cấu hình."
    if mod_id == "module_a_structural":
        return f"Đã kiểm tra cấu trúc ({reason})."
    return reason


def _translate_finding_vi(f: dict[str, Any]) -> None:
    ftype = str(f.get("type", ""))
    ev = f.get("evidence") or {}
    cls_name = f.get("class_name") or "-"

    mapping: dict[str, tuple[str, str, str]] = {
        "duplicate_annotation_record": (
            f"Đối tượng '{f.get('object_id')}' trùng hoàn toàn class '{cls_name}' và tọa độ với '{ev.get('first_object_id', '')}' trên cùng một ảnh.",
            "Annotation trùng lặp có thể làm sai lệch chỉ số đánh giá và NMS.",
            "Kiểm tra xem hai box trùng nhau có bị export lặp từ công cụ gán nhãn hay không.",
        ),
        "annotation_without_objects": (
            f"Tệp nhãn '{f.get('source_file', '')}' hợp lệ nhưng có 0 đối tượng (có thể là ảnh nền / negative sample).",
            "Ảnh không có object có thể là mẫu nền chủ đích.",
            "Xác nhận đây là ảnh nền hợp lệ hay bị sót chưa gán nhãn.",
        ),
        "bbox_out_of_bounds": (
            f"Bounding box lớp '{cls_name}' vượt ra ngoài kích thước khung ảnh.",
            "Lỗi tọa độ đã xác minh dựa trên kích thước ảnh thực tế.",
            "Kiểm tra lại tọa độ box trong tệp annotation nguồn.",
        ),
        "class_imbalance_observation": (
            f"Mất cân bằng lớp: '{ev.get('majority_class', '')}' có {ev.get('majority_object_count', 0)} đối tượng trong khi '{ev.get('minority_class', '')}' có {ev.get('minority_object_count', 0)} (chênh lệch {ev.get('imbalance_ratio', '')}x).",
            "Chênh lệch tần suất có thể phản ánh mật độ tự nhiên ngoài thực tế.",
            "Xem xét thu thập thêm mẫu cho lớp ít hoặc cấu hình sampling / loss trọng số.",
        ),
        "coverage_gap_observation": (
            f"Quan sát thấy {len(ev.get('missing_combinations', []))} tổ hợp Class x Nguồn/Kích thước bị thiếu (0 mẫu) và {len(ev.get('underrepresented_combinations', []))} tổ hợp ít mẫu.",
            "Đây là thống kê độ phủ theo lát cắt, không tự động kết luận dataset lỗi.",
            "Kiểm tra xem các điều kiện bị thiếu có quan trọng với kịch bản triển khai thực tế không.",
        ),
        "tiny_object_candidate": (
            f"BBox lớp '{cls_name}' có kích thước rất nhỏ (diện tích {ev.get('area_px', ev.get('bbox_area', '?'))} px² / tỷ lệ tương đối {ev.get('rel_area', '?')}).",
            "Vật thể nhỏ ở xa vẫn có thể là nhãn đúng hoàn toàn.",
            "Nếu hợp lệ, cân nhắc huấn luyện với độ phân giải cao (imgsz>=960/1280) hoặc SAHI.",
        ),
        "extreme_aspect_ratio": (
            f"BBox lớp '{cls_name}' có tỷ lệ khung hình bất thường so với phân bố của lớp (AR={ev.get('aspect_ratio', '?')}).",
            "Tư thế nằm ngang/đặc biệt hoặc bị che khuất một phần có thể tạo AR lệch.",
            "Kiểm tra nhanh box để chắc chắn không phải lỗi kéo khung nhãn nhầm.",
        ),
        "duplicate_or_nested_box_candidate": (
            f"Phát hiện hai BBox trùng hoặc lồng nhau mạnh trên cùng ảnh (IoU={ev.get('iou', '?')}).",
            "Hai người đứng sát chồng lấn nhau có thể tạo IoU cao hợp lệ.",
            "Rà soát xem có bị gán đúp hai box cho cùng một đối tượng không.",
        ),
        "unexpected_box_overlap": (
            f"Hai BBox có độ chồng lấn cao bất thường trên cùng ảnh (IoU={ev.get('iou', '?')}).",
            "Tùy ngữ cảnh, cảnh đông đúc vẫn có thể xuất hiện chồng lấn tự nhiên.",
            "Kiểm tra đường bao BBox để tránh nhầm lẫn giữa hai thực thể gần nhau.",
        ),
        "burst_frame_sequence": (
            f"Phát hiện chuỗi khung hình liên tiếp gồm {ev.get('member_count', ev.get('count', '?'))} ảnh giống nhau (video burst).",
            "Chuỗi frame video tự nhiên có độ tương đồng cao giữa các frame kế tiếp.",
            "Không chia random split qua các chuỗi burst này để tránh rò rỉ train/val/test.",
        ),
        "near_duplicate_group": (
            f"Nhóm {ev.get('member_count', ev.get('count', '?'))} ảnh có pHash/dHash hoặc Embedding rất gần nhau.",
            "Ảnh gần trùng thường đến từ cùng camera/thời điểm chụp.",
            "Giữ toàn bộ nhóm trong cùng một split khi huấn luyện.",
        ),
        "isolated_object_candidate": (
            f"Crop đối tượng lớp '{cls_name}' nằm cách xa cụm láng giềng cùng lớp trong không gian Embedding.",
            "Tín hiệu Embedding phụ thuộc góc nhìn/ánh sáng; không mặc định là gán sai nhãn.",
            "Xem nhanh ảnh crop: có thể là ca khó (hiếm) hoặc nhiễu nhãn.",
        ),
        "small_visual_subgroup": (
            f"Đối tượng lớp '{cls_name}' nằm trong tiểu cụm thị giác tách biệt nhỏ (cần kiểm tra tính đồng nhất).",
            "Tiểu cụm có thể là một biến thể hợp lệ của lớp (ví dụ người ngồi/cúi).",
            "Duyệt nhanh gallery ảnh crop trong tab Cụm ảnh & Tương đồng.",
        ),
        "context_dominated_cluster": (
            f"Cụm nội lớp bị chi phối mạnh bởi nền/camera xung quanh giữa các crop lớp '{cls_name}'.",
            "Gợi ý khả năng model học đặc trưng hậu cảnh thay vì bản thân đối tượng.",
            "Kiểm tra xem cụm ảnh có đến từ cùng 1 camera/bối cảnh cố định hay không.",
        ),
        "possible_class_inconsistency": (
            f"Crop lớp '{cls_name}' có láng giềng Embedding gần nhất chủ yếu thuộc lớp khác (tín hiệu embedding_similarity).",
            "Chỉ là tín hiệu tương đồng trực quan; hai lớp có thể vốn giống nhau.",
            "Đối chiếu hai lớp để loại trừ khả năng gán nhầm nhãn.",
        ),
        "embedding_neighborhood_disagreement": (
            f"Bất đồng lân cận Embedding giữa đặc trưng object crop và context crop lớp '{cls_name}'.",
            "Tín hiệu tham khảo heuristic trên vector đặc trưng.",
            "Kiểm tra lại kích thước crop hoặc vật thể bị che khuất.",
        ),
        "class_source_confounding": (
            f"Lớp '{cls_name}' tập trung chủ yếu (>=85%) ở một nhóm nguồn duy nhất.",
            "Model dễ học mẹo nhận diện nền camera nguồn thay vì đặc trưng thực của lớp.",
            "Kiểm tra đánh giá theo từng nhóm nguồn hoặc thu thập thêm ở nguồn khác.",
        ),
        "model_missing_object_candidate": (
            f"Mô hình dự đoán lớp '{cls_name}' (conf={ev.get('pred_confidence', '?')}) nhưng ground truth chưa có box.",
            "Mô hình có thể dự đoán sai (FP); đây chỉ là tín hiệu tham khảo.",
            "Kiểm tra ảnh xem có bỏ sót gán nhãn hay mô hình nhận nhầm.",
        ),
        "model_extra_annotation_candidate": (
            f"Nhãn ground truth '{cls_name}' không có dự đoán khớp từ mô hình >= ngưỡng tin cậy.",
            "Có thể là ca khó với mô hình hoặc nhãn dư/nhiễu.",
            "Xem trực tiếp box để phân biệt lỗi mô hình hay lỗi nhãn.",
        ),
        "model_wrong_class_candidate": (
            f"Ground truth là '{ev.get('gt_class', cls_name)}' nhưng mô hình dự đoán '{ev.get('pred_class', '?')}' (IoU={ev.get('iou', '?')}).",
            "Mô hình có thể nhầm lớp; không mặc định ground truth sai.",
            "Xác nhận lại định nghĩa hai lớp trên đối tượng này.",
        ),
        "model_poor_localization_candidate": (
            f"Box dự đoán và ground truth lớp '{cls_name}' khớp lỏng (IoU={ev.get('iou', '?')}).",
            "Có thể do mô hình lệch biên hoặc box nhãn chưa ôm sát.",
            "Kiểm tra độ khít bounding box theo quy chuẩn gán nhãn.",
        ),
        "incompatible_evaluation_comparison": (
            "Từ chối tính delta giữa hai báo cáo đánh giá do khác dataset_fingerprint, metric_definitions hoặc evaluation_protocol.",
            "Không nội suy hoặc so sánh số liệu không cùng hệ quy chiếu.",
            "Chạy lại eval trên cùng một snapshot dataset và cùng bộ tham số đánh giá.",
        ),
    }

    f["severity_label"] = _SEV_VI.get(str(f.get("severity", "")), str(f.get("severity", "")))
    f["info_category_label"] = _INFO_CAT_VI.get(str(f.get("info_category", "")), str(f.get("info_category", "")))
    if ftype in mapping:
        exp, lim, act = mapping[ftype]
        f["explanation"] = exp
        f["limitations"] = lim
        f["recommended_action"] = act


def localize_report_data(
    lang: str,
    *,
    summary: dict[str, Any],
    findings: list[dict[str, Any]],
    hard_examples: dict[str, Any] | None,
    model_audit: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return display copies of dynamic artifacts localized for Vietnamese or passed through for English."""
    s_disp = copy.deepcopy(summary)
    f_disp = copy.deepcopy(findings)
    h_disp = copy.deepcopy(hard_examples) if hard_examples else None
    m_disp = copy.deepcopy(model_audit) if model_audit else None

    if lang != "vi":
        for f in f_disp:
            f["severity_label"] = str(f.get("severity", ""))
            f["info_category_label"] = str(f.get("info_category", ""))
        for mod in s_disp.get("modules", []):
            mod["status_label"] = str(mod.get("status", ""))
        for dim in s_disp.get("quality_dimensions", []):
            dim["status_label"] = str(dim.get("status", ""))
        if h_disp and isinstance(h_disp.get("queues"), dict):
            h_disp["queue_titles"] = {k: k for k in h_disp["queues"]}
        return {
            "summary": s_disp,
            "findings": f_disp,
            "hard_examples": h_disp,
            "model_audit": m_disp,
        }

    # Localize modules
    for mod in s_disp.get("modules", []):
        mid = str(mod.get("module_id", ""))
        if mid in _MODULE_NAMES_VI:
            mod["name"] = _MODULE_NAMES_VI[mid]
        mod["status_label"] = _STATUS_VI.get(str(mod.get("status", "")), str(mod.get("status", "")))
        mod["reason"] = _translate_reason_vi(mid, str(mod.get("reason", "")))

    # Localize quality dimensions
    for dim in s_disp.get("quality_dimensions", []):
        did = str(dim.get("dimension_id", ""))
        if did in _DIM_TITLES_VI:
            dim["title"] = _DIM_TITLES_VI[did]
        st = str(dim.get("status", ""))
        dim["status_label"] = _STATUS_VI.get(st, st)
        if did == "segmentation_integrity" and st == "not_applicable":
            dim["label"] = "Không áp dụng (chỉ có BBox, chưa có Polygon/Mask)"
            dim["summary"] = "Dataset không chứa nhãn đa giác/mask."
            dim["limitations"] = "Chỉ kiểm tra segmentation khi dataset có polygon hoặc mask."
        elif did == "model_agreement" and st == "not_supplied":
            dim["label"] = "Chưa cung cấp dự đoán của mô hình"
            dim["summary"] = "Kiểm toán với dự đoán mô hình chỉ chạy khi người dùng truyền --predictions hoặc chạy 'diqp audit-predictions'."
            dim["limitations"] = "Chỉ đối chiếu mang tính tham khảo khi có dự đoán kèm theo."
        elif did == "structural_integrity":
            num, den = dim.get("numerator"), dim.get("denominator")
            dim["label"] = f"{num}/{den} ảnh đọc giải mã thành công; {dim.get('ratio', 0) and round(float(dim['ratio'])*100, 1) or 0}%"
            dim["summary"] = "Kiểm tra khả năng mở ảnh, ghép cặp nhãn–ảnh và tính hợp lệ của tệp annotation."
            dim["limitations"] = "Kiểm tra tất định mức cấu trúc tệp và biên ảnh; chưa tự chứng minh độ đúng ngữ nghĩa của nhãn."
        elif did == "geometry_and_annotations":
            dim["summary"] = "Kiểm tra tính hữu hạn tọa độ, BBox vượt khung, chạm biên, trùng/lồng nhau và tỷ lệ khung hình."
            dim["limitations"] = "Các ứng viên heuristic (box nhỏ, tỷ lệ dài, chồng lấn) phụ thuộc đặc thù bài toán."
        elif did == "coverage_and_balance":
            dim["summary"] = "Đánh giá cân bằng số lượng theo lớp, nguồn dữ liệu và các lát cắt điều kiện ảnh."
            dim["limitations"] = "Chỉ số độ sáng/nét là ước lượng từ pixel nếu chưa cung cấp metadata CSV."
        elif did == "redundancy_and_leakage":
            dim["summary"] = "Kiểm tra trùng khít SHA-256, gần giống pHash/dHash, chuỗi burst và rò rỉ xuyên split."
            dim["limitations"] = "Các frame video nối tiếp nhau tự nhiên có pHash gần giống nhau."
        elif did == "visual_consistency":
            if st == "assessed":
                dim["summary"] = "Phân tích láng giềng Embedding nội lớp và chéo lớp để gợi ý ảnh cần xem lại."
                dim["limitations"] = "Tín hiệu tương đồng Embedding là gợi ý tham khảo, không phải kết luận gán sai nhãn."
            else:
                dim["label"] = "Chưa chạy (bỏ qua ở chế độ quick/standard)"
                dim["summary"] = "Chạy chế độ full (--mode full hoặc full-check) để phân tích cụm Embedding."
                dim["limitations"] = "Đã bỏ qua bước trích xuất đặc trưng thị giác."

    # Localize recommendations
    rec_title_map = {
        "Inspect potential duplicate annotations on the same image": (
            "Kiểm tra các bản ghi annotation bị trùng lặp trên cùng ảnh",
            "Có một số đối tượng cùng lớp có tọa độ trùng khít trên cùng ảnh.",
            "Có thể gây trùng dự đoán hoặc sai lệch số đếm lúc train/eval.",
            "Mở tab Phát hiện & Kiểm tra để xem ảnh và rà soát file XML/JSON nguồn.",
        ),
        "Check potential duplicate or overlapping boxes": (
            "Rà soát các cặp BBox trùng hoặc chồng lấn bất thường",
            "Module G phát hiện các cặp box trùng/lồng nhau hoặc vượt ngưỡng IoU.",
            "Cảnh đông đúc có thể hợp lệ, hoặc bị gán đúp hai box cho một người.",
            "Lọc theo 'duplicate_or_nested_box_candidate' hoặc 'unexpected_box_overlap' để kiểm tra.",
        ),
        "Investigate visual-clustering or cross-class review candidates": (
            "Xem lại các ứng viên bất thường trong không gian Embedding (Module E/F)",
            "Một số crop đối tượng nằm xa cụm lớp gốc hoặc gần cụm lớp khác.",
            "Có thể do góc nhìn hiếm, che khuất, hậu cảnh giống nhau hoặc nhầm nhãn.",
            "Duyệt gallery ảnh crop trong tab Cụm ảnh & Tương đồng.",
        ),
        "Inspect underrepresented or missing class/source/scale slices": (
            "Xem xét các lát cắt Class × Nguồn/Kích thước bị thiếu hoặc ít mẫu",
            "Module I ghi nhận có các tổ hợp điều kiện chưa có mẫu nào.",
            "Thống kê độ phủ giúp nhận diện điểm mù dữ liệu trước khi deploy.",
            "Đánh giá xem các nhóm nguồn/kích thước bị thiếu có cần thu thập bổ sung hay không.",
        ),
        "Check class/source confounding before evaluating generalization": (
            "Kiểm tra hiện tượng Class phụ thuộc nguồn dữ liệu (Module J)",
            "Có lớp xuất hiện >=85% chỉ trong một nhóm nguồn duy nhất.",
            "Rủi ro mô hình học đặc trưng nền của camera thay vì đối tượng.",
            "Đo riêng metric theo từng nguồn hoặc chạy split giữ riêng một nguồn để kiểm chứng.",
        ),
        "Review class distribution imbalance before training": (
            "Lưu ý độ mất cân bằng lớp trước khi huấn luyện",
            "Số lượng đối tượng giữa lớp nhiều nhất và ít nhất chênh lệch lớn (>=10x).",
            "Lớp thiểu số có nguy cơ Recall thấp nếu train mặc định không điều chỉnh.",
            "Kiểm tra tab Thành phần nhãn và tab Đánh giá & Gợi ý Training.",
        ),
    }
    for rec in s_disp.get("recommendations", []):
        rt = str(rec.get("title", ""))
        if rt in rec_title_map:
            t_vi, o_vi, i_vi, a_vi = rec_title_map[rt]
            rec["title"] = t_vi
            rec["observation"] = o_vi
            rec["interpretation"] = i_vi
            rec["suggested_human_action"] = a_vi

    s_disp["known_limitations"] = [
        "DIQP v0.7 bao gồm đầy đủ Modules A–P: cấu trúc, thống kê, trùng lặp/rò rỉ, Embedding theo từng BBox & Clustering, hình học/segmentation, độ phủ/domain/policy, kiểm toán mô hình, hàng đợi mẫu khó, đánh giá sẵn sàng training và thư mục ảnh trực quan debug_visuals.",
        "Thuộc tính độ sáng, tương phản và độ mờ được đo trực tiếp từ pixel (trừ khi truyền thêm --metadata-csv).",
        "Bất đồng mô hình và ngoại lệ Embedding chỉ là tín hiệu tham khảo (heuristic), không phải khẳng định ground truth.",
        "Công cụ hoạt động hoàn toàn chỉ đọc (read-only) trên dataset nguồn và không tự ý sửa, đổi nhãn, chia file hay tự chạy huấn luyện.",
    ]

    if isinstance(s_disp.get("exports"), dict):
        pn = str(s_disp["exports"].get("parquet_note", ""))
        if "optional" in pn.lower() or "not installed" in pn.lower() or not s_disp["exports"].get("parquet_written"):
            s_disp["exports"]["parquet_note"] = "Chưa xuất Parquet (cần cài gói tùy chọn 'diqp[parquet]'); dữ liệu CSV đã được xuất đầy đủ."

    for f in f_disp:
        _translate_finding_vi(f)

    if h_disp and isinstance(h_disp.get("queues"), dict):
        h_disp["queue_titles"] = {k: _QUEUE_NAMES_VI.get(k, k) for k in h_disp["queues"]}
        if h_disp.get("model_failure_note"):
            h_disp["model_failure_note"] = (
                "Chưa có dữ liệu dự đoán từ mô hình; chạy thêm `--predictions` hoặc `diqp audit-predictions` để điền hàng đợi lỗi mô hình."
            )
        for items in h_disp["queues"].values():
            for it in items:
                qname = it.get("queue")
                if qname == "annotation_review_candidates":
                    it["reason"] = "Có tín hiệu bất thường về nhãn, trùng box, cụm ảnh hoặc mô hình cần xem lại."
                elif qname == "model_failure_candidates":
                    it["reason"] = "Mức độ bất đồng cao giữa dự đoán mô hình và ground truth."
                elif qname == "rare_coverage_candidates":
                    it["reason"] = "Thuộc lớp hiếm, nguồn thiểu số hoặc điều kiện ánh sáng/mờ đặc biệt."
                elif qname == "difficult_but_valid_examples":
                    it["reason"] = "Mẫu hợp lệ có mật độ đối tượng cao, kích thước nhỏ hoặc có che khuất."

    if m_disp:
        m_disp["limitations"] = "Bất đồng giữa mô hình và ground truth chỉ là tín hiệu tham khảo, không phải khẳng định lỗi nhãn."
        if isinstance(m_disp.get("cleanlab"), dict):
            st = str(m_disp["cleanlab"].get("status", ""))
            m_disp["cleanlab"]["status_label"] = _STATUS_VI.get(st, st)

    return {
        "summary": s_disp,
        "findings": f_disp,
        "hard_examples": h_disp,
        "model_audit": m_disp,
    }


def localize_crop_details(lang: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return display copies of enriched BBox crop metadata."""
    out = copy.deepcopy(items)
    for row in out:
        sev = str(row.get("severity", "info"))
        row["severity_label"] = _SEV_VI.get(sev, sev) if lang == "vi" else sev
        if lang == "vi" and row.get("explanation"):
            tmp_f = {
                "type": row.get("primary_finding_type", ""),
                "object_id": row.get("object_id"),
                "class_name": row.get("class_name"),
                "severity": sev,
                "info_category": "heuristic_review_candidate",
                "evidence": {},
            }
            _translate_finding_vi(tmp_f)
            if tmp_f.get("explanation"):
                row["explanation"] = tmp_f["explanation"]
    return out
