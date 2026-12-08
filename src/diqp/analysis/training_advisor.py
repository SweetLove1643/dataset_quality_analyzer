"""Dataset Training Readiness & Model/Hyperparameter Advisor (strictly read-only)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from diqp.core.schemas import FindingRecord

_ANNOTATION_ERROR_TYPES = {
    "bbox_out_of_bounds",
    "invalid_bbox_order",
    "zero_area_bbox",
    "non_finite_coordinate",
    "invalid_polygon_topology",
    "self_intersecting_polygon",
    "too_few_polygon_vertices",
}


def _to_finding_dicts(findings: Sequence[FindingRecord | dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in findings:
        if isinstance(item, FindingRecord):
            out.append(item.model_dump(mode="json"))
        elif isinstance(item, dict):
            out.append(item)
    return out


def _clamp_score(val: float) -> float:
    return round(max(0.0, min(100.0, val)), 1)


def _rfdetr_multiple_of_56(target_px: int) -> int:
    mult = max(8, int(round(target_px / 56.0)))
    return mult * 56


def _infer_task_type(
    total_objects: int,
    annotation_type_counts: dict[str, int] | None,
    segmentation_summary: dict[str, Any] | None,
) -> str:
    if total_objects <= 0:
        return "unannotated_or_classification"
    if annotation_type_counts:
        bbox_cnt = int(annotation_type_counts.get("bbox", 0))
        seg_cnt = int(annotation_type_counts.get("polygon", 0)) + int(annotation_type_counts.get("mask", 0))
        if seg_cnt > 0 and bbox_cnt > 0:
            return "mixed_detection_segmentation"
        if seg_cnt > 0:
            return "instance_segmentation"
        if bbox_cnt > 0:
            return "object_detection"
    if segmentation_summary and segmentation_summary.get("applicable"):
        return "instance_segmentation"
    return "object_detection"


def _recommended_yolo_scale(annotated_images: int, num_classes: int) -> str:
    if annotated_images < 400 and num_classes <= 5:
        return "s"
    if annotated_images < 2500:
        return "s / m"
    return "m / l"


def _build_detection_models(
    *,
    profile: dict[str, Any],
    tiny_heavy: bool,
    crowded_scene: bool,
    imbalance_ratio: float | None,
) -> list[dict[str, Any]]:
    small_pct = float(profile["small_obj_pct"])
    median_w = float(profile["median_width"] or 640.0)
    annotated_imgs = int(profile["annotated_images"])
    num_cls = int(profile["num_classes"])
    burst_heavy = bool(profile["video_burst_heavy"])
    scale = _recommended_yolo_scale(annotated_imgs, num_cls)

    if small_pct >= 50.0 and median_w >= 1280.0:
        yolo_imgsz = 1280
    elif small_pct >= 35.0 or median_w >= 1280.0:
        yolo_imgsz = 960
    else:
        yolo_imgsz = 640

    rfdetr_hi = _rfdetr_multiple_of_56(1008 if yolo_imgsz >= 1280 else (896 if yolo_imgsz >= 960 else 672))
    rfdetr_lo = _rfdetr_multiple_of_56(672 if yolo_imgsz >= 960 else 560)
    epochs = 120 if annotated_imgs < 1500 else (100 if annotated_imgs < 8000 else 80)
    copy_paste = 0.2 if (imbalance_ratio and imbalance_ratio >= 10.0) else 0.1
    scale_aug = 0.65 if small_pct >= 40.0 else 0.5
    max_det = 500 if crowded_scene else 300

    yolo_fit = "recommended" if (tiny_heavy and median_w >= 1280.0) else "primary"
    sahi_fit = "primary" if (tiny_heavy and median_w >= 1280.0) else "alternative"

    yolo_model_note_vi = (
        f"Có {small_pct:.1f}% bbox nhỏ (<1% diện tích ảnh) trên ảnh ~{int(median_w)}px: ưu tiên imgsz={yolo_imgsz} hoặc biến thể P2 head (yolov8s-p2) / kiến trúc YOLO hiện đại (yolo11s, yolov8s, yolo26s nếu dùng stack của bạn)."
        if tiny_heavy
        else f"Phù hợp nhất làm baseline tốc độ cao cho nhận diện tổng quát ({annotated_imgs} ảnh có nhãn)."
    )
    yolo_model_note_en = (
        f"{small_pct:.1f}% tiny objects (<1% image area) on ~{int(median_w)}px frames: use imgsz={yolo_imgsz} or P2 small-object head (yolov8s-p2 / yolo11s / yolov8s)."
        if tiny_heavy
        else f"Strong general-purpose high-FPS baseline for {annotated_imgs} annotated images."
    )

    models: list[dict[str, Any]] = [
        {
            "model_id": "ultralytics_yolo",
            "name": f"Ultralytics YOLO (YOLOv8{scale.split('/')[0].strip()} / YOLO11{scale.split('/')[0].strip()} / YOLOv8s-P2 / YOLOv12)",
            "family": "YOLO Single-Stage (All Versions)",
            "fit_tier": yolo_fit,
            "tag_vi": "Khuyên dùng (High-Res / P2)" if tiny_heavy else "Ưu tiên số 1",
            "tag_en": "Recommended (High-Res / P2)" if tiny_heavy else "Primary Pick",
            "reason_vi": yolo_model_note_vi,
            "reason_en": yolo_model_note_en,
            "hyperparams": {
                "imgsz": yolo_imgsz,
                "batch_size_8gb": 4 if yolo_imgsz >= 1280 else (8 if yolo_imgsz >= 960 else 16),
                "batch_size_16gb": 8 if yolo_imgsz >= 1280 else 16,
                "batch_size_24gb": 16 if yolo_imgsz >= 1280 else 32,
                "epochs": epochs,
                "patience": 25,
                "optimizer": "AdamW" if annotated_imgs < 1500 else "SGD / auto",
                "lr0": 0.0015 if annotated_imgs < 1500 else 0.01,
                "cos_lr": True,
                "weight_decay": 0.0005,
                "warmup_epochs": 3,
                "augmentation": (
                    f"mosaic=1.0, close_mosaic=10, copy_paste={copy_paste}, mixup=0.05, "
                    f"scale={scale_aug}, fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4"
                ),
                "pretrained_and_freeze": "Pretrained COCO weights; freeze=0 (or freeze=10 for <300 images)",
                "precision": "AMP FP16 (amp=True)",
                "estimated_vram_gb": "8–16 GB" if yolo_imgsz >= 1280 else "6–8 GB",
                "eval_metric": "mAP@50-95, mAP@50, Recall(small)" + (f", max_det={max_det}" if crowded_scene else ""),
                "notes_vi": (
                    "Lưu ý burst/imbalance: dùng class weights/oversampling cho class hiếm và split theo cụm video."
                    if (burst_heavy or (imbalance_ratio and imbalance_ratio >= 10.0))
                    else "Hỗ trợ xuất ONNX / TensorRT FP16 trực tiếp."
                ),
                "notes_en": "Exportable cleanly to ONNX / TensorRT FP16.",
            },
            "starter_cmd": (
                f"yolo detect train data=data.yaml model=yolo11s.pt imgsz={yolo_imgsz} "
                f"epochs={epochs} patience=25 batch=8 optimizer=AdamW lr0=0.0015 cos_lr=True "
                f"copy_paste={copy_paste} close_mosaic=10"
            ),
        },
        {
            "model_id": "yolo_sahi",
            "name": "YOLO + SAHI (Sliced Tiling Training & Inference)",
            "family": "Tiled High-Resolution Detection",
            "fit_tier": sahi_fit,
            "tag_vi": "Ưu tiên số 1 cho vật thể siêu nhỏ" if sahi_fit == "primary" else "Lựa chọn cho vật thể nhỏ",
            "tag_en": "Primary for Tiny Objects" if sahi_fit == "primary" else "Small-Object Option",
            "reason_vi": (
                f"Rất phù hợp vì {small_pct:.1f}% object nằm ở bucket nhỏ (<1% khung hình 1080p); cắt tile 640x640 (overlap 20%) giữ nguyên chi tiết pixel mà chỉ cần VRAM thấp."
                if tiny_heavy
                else "Hữu ích khi deploy camera góc rộng phát hiện người/vật thể ở rất xa."
            ),
            "reason_en": (
                f"Strong fit because {small_pct:.1f}% of objects are small (<1% image area); 640x640 slicing preserves tiny features with low VRAM."
                if tiny_heavy
                else "Useful for wide-angle surveillance with distant tiny targets."
            ),
            "hyperparams": {
                "imgsz": "640x640 per tile (slice overlap=0.20, original ~1920x1080 -> ~6 tiles)",
                "batch_size_8gb": 16,
                "batch_size_16gb": 32,
                "batch_size_24gb": 64,
                "epochs": epochs,
                "patience": 20,
                "optimizer": "AdamW",
                "lr0": 0.0015,
                "cos_lr": True,
                "weight_decay": 0.0005,
                "warmup_epochs": 3,
                "augmentation": "mosaic=0.7, scale=0.35, fliplr=0.5 (keep tile scale moderate)",
                "pretrained_and_freeze": "Pretrained COCO weights on base YOLO (yolo11s / yolov8s)",
                "precision": "AMP FP16 + SAHI post-merge NMS/NMM (match_threshold=0.5)",
                "estimated_vram_gb": "6–8 GB",
                "eval_metric": "mAP@50-95, Recall(small), FPS sau khi ghép tile",
                "notes_vi": "Đánh đổi: tốc độ inference chậm hơn (~3–6x số tile) nhưng cải thiện recall vật thể nhỏ rất rõ rệt.",
                "notes_en": "Trade-off: ~3–6x slower inference due to tiling, major small-object recall gain.",
            },
            "starter_cmd": (
                "# Slice offline via SAHI -> train YOLO imgsz=640 epochs=100 batch=16, "
                "predict with slice_height=640 slice_width=640 overlap=0.2"
            ),
        },
        {
            "model_id": "rf_detr",
            "name": "RF-DETR (Nano / Small / Base / Medium — NMS-free DINOv2)",
            "family": "Transformer End-to-End Detection",
            "fit_tier": "recommended",
            "tag_vi": "Độ chính xác cao / Không cần NMS",
            "tag_en": "High-Accuracy NMS-Free",
            "reason_vi": (
                f"Kiến trúc DETR dùng backbone DINOv2 không cần NMS — lợi thế lớn khi cảnh đông người (mean={profile['mean_objects_per_image']}, max={profile['max_objects_per_image']} obj/ảnh). Bắt buộc dùng độ phân giải bội số của 56 ({rfdetr_hi}px hoặc {rfdetr_lo}px)."
                if crowded_scene
                else f"Transformer hội tụ nhanh trên dataset nhỏ/trung bình; bắt buộc dùng resolution chia hết cho 56 ({rfdetr_lo}px / {rfdetr_hi}px)."
            ),
            "reason_en": (
                f"NMS-free DINOv2-backbone detector handles crowded scenes cleanly (max={profile['max_objects_per_image']} objs/img). Resolution must be a multiple of 56 ({rfdetr_lo}/{rfdetr_hi})."
            ),
            "hyperparams": {
                "imgsz": f"resolution={rfdetr_hi} (24GB+) hoặc {rfdetr_lo} (8–12GB) [bắt buộc bội số 56]",
                "batch_size_8gb": "batch_size=2, grad_accum_steps=8 (eff=16)",
                "batch_size_16gb": "batch_size=4, grad_accum_steps=4 (eff=16)",
                "batch_size_24gb": "batch_size=8, grad_accum_steps=2 (eff=16)",
                "epochs": 60 if annotated_imgs >= 500 else 80,
                "patience": 15,
                "optimizer": "AdamW",
                "lr0": "lr=1e-4 (head/decoder), lr_encoder=1e-5 (backbone DINOv2)",
                "weight_decay": 0.0001,
                "warmup_epochs": 2,
                "augmentation": "Multi-scale resize (bội số 56), RandomHorizontalFlip, ColorJitter; use_ema=True",
                "pretrained_and_freeze": "Pretrained COCO + DINOv2; giữ backbone lr thấp hơn 10x",
                "precision": "BF16 / FP16 (AMP)",
                "estimated_vram_gb": "12–24 GB",
                "eval_metric": "COCO AP@[.50:.95], AP50, AP_small",
                "notes_vi": "Cần dataset format COCO JSON khi train RF-DETR; rất mạnh ở kịch bản nhiều vật thể chồng lấn.",
                "notes_en": "Uses COCO JSON dataset layout; strong in occluded/crowded detection.",
            },
            "starter_cmd": (
                f"from rfdetr import RFDETRBase; model = RFDETRBase(); "
                f"model.train(dataset_dir='coco_ds', epochs={60 if annotated_imgs >= 500 else 80}, "
                f"batch_size=4, grad_accum_steps=4, lr=1e-4, lr_encoder=1e-5, resolution={rfdetr_hi})"
            ),
        },
        {
            "model_id": "rt_detr",
            "name": "RT-DETR / RT-DETRv2 (rtdetr-l / RT-DETRv2-S)",
            "family": "Real-Time DETR",
            "fit_tier": "alternative",
            "tag_vi": "Thay thế không dùng NMS",
            "tag_en": "Real-Time NMS-Free",
            "reason_vi": "Cân bằng giữa độ chính xác DETR (tránh mất box khi NMS ở vùng đông đúc) và tốc độ suy luận real-time trên TensorRT.",
            "reason_en": "Balances DETR global context (no NMS suppression in crowds) with real-time inference.",
            "hyperparams": {
                "imgsz": 640 if not tiny_heavy else 960,
                "batch_size_8gb": 4,
                "batch_size_16gb": 8,
                "batch_size_24gb": 16,
                "epochs": 80,
                "patience": 20,
                "optimizer": "AdamW",
                "lr0": 0.0001,
                "weight_decay": 0.0001,
                "warmup_epochs": 3,
                "augmentation": "Multi-scale flip + color jitter (tránh mosaic quá gắt cuối epoch)",
                "pretrained_and_freeze": "Pretrained COCO weights; full fine-tune",
                "precision": "AMP FP16",
                "estimated_vram_gb": "10–16 GB",
                "eval_metric": "mAP@50-95, mAP@50, Recall(crowded)",
                "notes_vi": "Hội tụ nhạy với learning rate cao -> giữ lr <= 1e-4 + warmup.",
                "notes_en": "Sensitive to high lr -> keep lr <= 1e-4 with warmup.",
            },
            "starter_cmd": (
                f"yolo detect train data=data.yaml model=rtdetr-l.pt imgsz={640 if not tiny_heavy else 960} "
                f"epochs=80 batch=8 optimizer=AdamW lr0=0.0001 warmup_epochs=3"
            ),
        },
        {
            "model_id": "yolov9_yolox",
            "name": "YOLOv9 (yolov9s / yolov9c) hoặc YOLOX-M",
            "family": "Anchor-Free / PGI Single-Stage",
            "fit_tier": "alternative",
            "tag_vi": "Ổn định gradient vật thể nhỏ",
            "tag_en": "Small-Object Friendly YOLO",
            "reason_vi": "YOLOv9 giữ thông tin gradient sâu tốt (PGI), phù hợp nếu triển khai DeepStream / TensorRT với ảnh độ phân giải cao.",
            "reason_en": "Preserves fine-grained features across deep layers cleanly for DeepStream/TensorRT pipelines.",
            "hyperparams": {
                "imgsz": yolo_imgsz,
                "batch_size_8gb": 4 if yolo_imgsz >= 1280 else 8,
                "batch_size_16gb": 8 if yolo_imgsz >= 1280 else 16,
                "batch_size_24gb": 16 if yolo_imgsz >= 1280 else 32,
                "epochs": epochs,
                "patience": 25,
                "optimizer": "SGD",
                "lr0": 0.01,
                "weight_decay": 0.0005,
                "warmup_epochs": 3,
                "augmentation": f"mosaic=1.0, copy_paste={copy_paste}, scale={scale_aug}, close_mosaic=15",
                "pretrained_and_freeze": "Pretrained COCO weights (yolov9s/c)",
                "precision": "AMP FP16",
                "estimated_vram_gb": "8–16 GB",
                "eval_metric": "mAP@50-95, mAP@50",
                "notes_vi": "Nếu dùng DeepStream trên Jetson/server, kiểm tra phiên bản TensorRT hỗ trợ layer trước khi chốt.",
                "notes_en": "Verify TensorRT plugin compatibility if targeting DeepStream.",
            },
            "starter_cmd": (
                f"yolo detect train data=data.yaml model=yolov9c.pt imgsz={yolo_imgsz} epochs={epochs} batch=8"
            ),
        },
        {
            "model_id": "faster_rcnn_fpn",
            "name": "Faster R-CNN ResNet50-FPN-v2 / ConvNeXt-FPN (Two-Stage)",
            "family": "Two-Stage FPN Baseline",
            "fit_tier": "baseline",
            "tag_vi": "Baseline đối chứng độ chuẩn xác",
            "tag_en": "Diagnostic Two-Stage Baseline",
            "reason_vi": "Two-stage RPN + FPN (Torchvision / MMDetection) có recall rất ổn định cho vật thể nhỏ, dùng làm mốc kiểm chứng chất lượng dataset độc lập với YOLO/DETR.",
            "reason_en": "High-recall FPN two-stage reference model to benchmark dataset quality independently of single-stage detectors.",
            "hyperparams": {
                "imgsz": "min_size=800..1080, max_size=1920 (Multi-scale)",
                "batch_size_8gb": 2,
                "batch_size_16gb": 4,
                "batch_size_24gb": 8,
                "epochs": 24,
                "patience": 6,
                "optimizer": "AdamW hoặc SGD+Momentum",
                "lr0": 0.0001,
                "weight_decay": 0.0001,
                "warmup_epochs": 1,
                "augmentation": "Multi-scale resize + RandomHorizontalFlip; tùy chỉnh anchor sizes nhỏ (16, 32, 64)",
                "pretrained_and_freeze": "COCO fasterrcnn_resnet50_fpn_v2 pretrained",
                "precision": "AMP FP16",
                "estimated_vram_gb": "8–12 GB",
                "eval_metric": "COCO AP_small, AR@100, AP50",
                "notes_vi": "Tốc độ train/infer chậm hơn YOLO/RT-DETR nhưng đặc biệt hữu ích để phát hiện lỗi nhãn hoặc đánh giá ngưỡng trần.",
                "notes_en": "Slower inference than YOLO, great scientific reference baseline.",
            },
            "starter_cmd": "# torchvision fasterrcnn_resnet50_fpn_v2(weights='DEFAULT', box_detections_per_img=300)",
        },
    ]
    return models


def _build_segmentation_models(profile: dict[str, Any]) -> list[dict[str, Any]]:
    annotated_imgs = int(profile["annotated_images"])
    epochs = 100 if annotated_imgs < 2000 else 80
    return [
        {
            "model_id": "yolo_seg",
            "name": "Ultralytics YOLO-Seg (yolo11s-seg / yolov8s-seg / yolo11m-seg)",
            "family": "Real-Time Instance Segmentation",
            "fit_tier": "primary",
            "tag_vi": "Ưu tiên số 1 (Nhanh & Nhẹ)",
            "tag_en": "Primary Real-Time Seg",
            "reason_vi": "Hỗ trợ trực tiếp YOLO polygon/mask, train nhanh và dễ deploy ONNX/TensorRT.",
            "reason_en": "Fastest instance segmentation baseline with direct polygon ingest and TensorRT deployment.",
            "hyperparams": {
                "imgsz": 640 if float(profile["small_obj_pct"]) < 40.0 else 960,
                "batch_size_8gb": 8,
                "batch_size_16gb": 16,
                "batch_size_24gb": 32,
                "epochs": epochs,
                "patience": 25,
                "optimizer": "AdamW",
                "lr0": 0.0015,
                "weight_decay": 0.0005,
                "warmup_epochs": 3,
                "augmentation": "mosaic=1.0, copy_paste=0.2, overlap_mask=True, mask_ratio=4",
                "pretrained_and_freeze": "COCO pretrained *-seg.pt weights",
                "precision": "AMP FP16",
                "estimated_vram_gb": "8–12 GB",
                "eval_metric": "Mask mAP@50-95, Box mAP@50-95, Boundary IoU",
                "notes_vi": "Đảm bảo không còn đa giác tự cắt (self-intersecting) trước khi train.",
                "notes_en": "Resolve self-intersecting polygons before training.",
            },
            "starter_cmd": f"yolo segment train data=data.yaml model=yolo11s-seg.pt imgsz=640 epochs={epochs} batch=16",
        },
        {
            "model_id": "rfdetr_or_mask2former",
            "name": "RF-DETR-Seg / Mask2Former (Swin-S / Swin-B)",
            "family": "Transformer Segmentation",
            "fit_tier": "recommended",
            "tag_vi": "Biên Mask sắc nét cao",
            "tag_en": "High-Precision Mask",
            "reason_vi": "Phù hợp khi bài toán cần đường biên polygon chính xác cao hoặc nhiều instance chồng lấn.",
            "reason_en": "Excels when crisp mask boundaries and crowded instance separation matter.",
            "hyperparams": {
                "imgsz": "672 (bội số 56 cho RF-DETR-Seg) hoặc 800–1024 (Mask2Former)",
                "batch_size_8gb": 2,
                "batch_size_16gb": 4,
                "batch_size_24gb": 8,
                "epochs": 50,
                "patience": 12,
                "optimizer": "AdamW",
                "lr0": 0.0001,
                "weight_decay": 0.05,
                "warmup_epochs": 2,
                "augmentation": "LSJ / Multi-scale crop + RandomFlip",
                "pretrained_and_freeze": "COCO instance-seg pretrained weights",
                "precision": "AMP BF16/FP16",
                "estimated_vram_gb": "12–24 GB",
                "eval_metric": "COCO Mask AP@[.50:.95], Boundary F1",
                "notes_vi": "Yêu cầu GPU VRAM >= 12 GB để đạt hiệu năng tốt.",
                "notes_en": "Requires >= 12 GB VRAM for comfortable training.",
            },
            "starter_cmd": "# Export COCO segmentation JSON and fine-tune Mask2Former / RF-DETR-Seg with lr=1e-4",
        },
        {
            "model_id": "mask_rcnn_fpn",
            "name": "Mask R-CNN ResNet50-FPN-v2 (Torchvision / Detectron2)",
            "family": "Two-Stage Instance Segmentation",
            "fit_tier": "baseline",
            "tag_vi": "Baseline chuẩn học thuật",
            "tag_en": "Classic Two-Stage Baseline",
            "reason_vi": "Mốc đối chứng chuẩn công nghiệp, ít nhạy với biến động hyperparameter.",
            "reason_en": "Dependable two-stage baseline resilient to hyperparameter noise.",
            "hyperparams": {
                "imgsz": "min_size=800, max_size=1333",
                "batch_size_8gb": 2,
                "batch_size_16gb": 4,
                "batch_size_24gb": 8,
                "epochs": 24,
                "patience": 6,
                "optimizer": "AdamW",
                "lr0": 0.0001,
                "weight_decay": 0.0001,
                "warmup_epochs": 1,
                "augmentation": "RandomHorizontalFlip + multi-scale",
                "pretrained_and_freeze": "COCO maskrcnn_resnet50_fpn_v2 pretrained",
                "precision": "AMP FP16",
                "estimated_vram_gb": "8–12 GB",
                "eval_metric": "Mask AP, Box AP",
                "notes_vi": "Cẩn thận với polygon rỗng hoặc diện tích 0.",
                "notes_en": "Filter zero-area polygons before loading.",
            },
            "starter_cmd": "# torchvision maskrcnn_resnet50_fpn_v2(weights='DEFAULT')",
        },
    ]


def build_training_readiness(
    *,
    statistics: dict[str, Any],
    findings: Sequence[FindingRecord | dict[str, Any]],
    dataset_manifest: dict[str, Any],
    analysis_mode: str = "full",
    duplicates_summary: dict[str, Any] | None = None,
    geometry_summary: dict[str, Any] | None = None,
    segmentation_summary: dict[str, Any] | None = None,
    clustering_summary: dict[str, Any] | None = None,
    cross_class_summary: dict[str, Any] | None = None,
    coverage_summary: dict[str, Any] | None = None,
    domain_summary: dict[str, Any] | None = None,
    policy_summary: dict[str, Any] | None = None,
    model_audit_summary: dict[str, Any] | None = None,
    annotation_type_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute transparent 0-100% dataset quality score, trainability verdict, and model recommendations."""
    f_dicts = _to_finding_dicts(findings)
    totals = statistics.get("totals", {})
    classes = statistics.get("classes", [])
    img_dist = statistics.get("image_distributions", {})
    obj_dist = statistics.get("object_distributions", {})
    obj_per_img_summary = statistics.get("objects_per_image", {}).get("summary", {})
    size_rel = obj_dist.get("size_buckets_relative", {})

    total_images = int(totals.get("total_images", 0))
    readable_images = int(totals.get("readable_images", 0))
    annotated_images = int(totals.get("annotated_images", 0))
    empty_images = int(totals.get("empty_or_negative_images", 0))
    total_objects = int(totals.get("total_objects", 0))
    num_classes = int(totals.get("num_classes", len(classes)))
    num_sources = int(totals.get("num_source_groups", 0))
    imbalance_ratio_raw = totals.get("class_imbalance_ratio")
    imbalance_ratio = float(imbalance_ratio_raw) if isinstance(imbalance_ratio_raw, (int, float)) else None

    class_counts = [int(c.get("object_count", 0)) for c in classes]
    min_class_count = min(class_counts) if class_counts else 0
    max_class_count = max(class_counts) if class_counts else 0
    sorted_cls = sorted(class_counts)
    median_class_count = sorted_cls[len(sorted_cls) // 2] if sorted_cls else 0

    pairing = dataset_manifest.get("pairing", {})
    unmatched_imgs = int(pairing.get("images_without_annotation", 0))
    orphan_anns = int(pairing.get("annotations_without_image", 0))
    ambiguous_pairs = int(pairing.get("ambiguous_pairs", 0))
    split_status = str(dataset_manifest.get("split_status", "not_provided"))

    critical_count = sum(1 for f in f_dicts if f.get("severity") == "critical")
    high_struct_count = sum(
        1
        for f in f_dicts
        if f.get("category") == "structural" and f.get("severity") in ("critical", "high")
    )
    ann_verified_err_count = sum(
        1
        for f in f_dicts
        if f.get("info_category") == "verified_structural_issue" and f.get("type") in _ANNOTATION_ERROR_TYPES
    )
    dup_ann_rec_count = sum(1 for f in f_dicts if f.get("type") == "duplicate_annotation_record")

    # 1. Structural Integrity (weight 0.25)
    readable_ratio = (readable_images / total_images) if total_images > 0 else 0.0
    struct_penalty = (
        (1.0 - readable_ratio) * 60.0
        + min(35.0, (high_struct_count / max(total_images, 1)) * 100.0)
        + min(15.0, ((orphan_anns + ambiguous_pairs) / max(total_images, 1)) * 40.0)
    )
    score_struct = _clamp_score(100.0 - struct_penalty)

    # 2. Annotation & Geometry Integrity (weight 0.20)
    geom_cands = (geometry_summary or {}).get("candidate_counts", {})
    dup_box_cnt = int(geom_cands.get("duplicate_or_nested_box_candidate", 0))
    overlap_cnt = int(geom_cands.get("unexpected_box_overlap", 0))
    extreme_ar_cnt = int(geom_cands.get("extreme_aspect_ratio", 0))
    clipped_pct = float((geometry_summary or {}).get("border_clipped_pct", 0.0) or 0.0)
    tiny_obj_cnt = int(geom_cands.get("tiny_object_candidate", 0))
    denom_objs = max(total_objects, 1)
    geom_penalty = (
        min(45.0, (ann_verified_err_count / denom_objs) * 180.0)
        + min(12.0, ((dup_ann_rec_count + dup_box_cnt) / denom_objs) * 200.0)
        + min(10.0, (overlap_cnt / denom_objs) * 150.0)
        + min(10.0, clipped_pct * 0.4)
        + min(8.0, (extreme_ar_cnt / denom_objs) * 50.0)
    )
    score_geom = _clamp_score(100.0 - geom_penalty) if total_objects > 0 else 30.0

    # 3. Scale & Sample Size (weight 0.15)
    if annotated_images <= 0 or total_objects <= 0:
        score_scale = 0.0
    else:
        if annotated_images >= 2000:
            img_pts = 55.0
        elif annotated_images >= 500:
            img_pts = 48.0
        elif annotated_images >= 150:
            img_pts = 38.0
        elif annotated_images >= 30:
            img_pts = 26.0
        else:
            img_pts = 12.0

        if min_class_count >= 200:
            cls_pts = 45.0
        elif min_class_count >= 50:
            cls_pts = 35.0
        elif min_class_count >= 20:
            cls_pts = 22.0
        elif min_class_count >= 5:
            cls_pts = 12.0
        else:
            cls_pts = 4.0
        score_scale = _clamp_score(img_pts + cls_pts)

    # 4. Balance & Coverage (weight 0.15)
    if num_classes == 0:
        imb_score = 0.0
    elif imbalance_ratio is None or imbalance_ratio <= 3.0:
        imb_score = 100.0
    elif imbalance_ratio <= 10.0:
        imb_score = 85.0
    elif imbalance_ratio <= 50.0:
        imb_score = 68.0
    elif imbalance_ratio <= 150.0:
        imb_score = 52.0
    else:
        imb_score = 38.0

    cov_assessed = coverage_summary is not None
    miss_cov = len((coverage_summary or {}).get("missing_combinations", []))
    under_cov = len((coverage_summary or {}).get("underrepresented_combinations", []))
    empty_pct = (empty_images / total_images * 100.0) if total_images > 0 else 0.0
    bal_penalty = min(15.0, miss_cov * 1.2 + under_cov * 0.6)
    if empty_pct > 40.0:
        bal_penalty += min(20.0, (empty_pct - 40.0) * 0.5)
    score_balance = _clamp_score(imb_score - bal_penalty)

    # 5. Data Independence & Splits (weight 0.15)
    exact_dup_imgs = int((duplicates_summary or {}).get("exact_duplicate_images", 0))
    phash_dup_imgs = int((duplicates_summary or {}).get("phash_near_duplicate_images", 0))
    burst_imgs = int((duplicates_summary or {}).get("burst_sequence_images", 0))
    leakage_grps = int((duplicates_summary or {}).get("split_leakage_groups", 0))
    exact_ratio = (exact_dup_imgs / total_images) if total_images > 0 else 0.0
    phash_ratio = (phash_dup_imgs / total_images) if total_images > 0 else 0.0
    burst_ratio = (burst_imgs / total_images) if total_images > 0 else 0.0

    indep_penalty = min(30.0, exact_ratio * 80.0)
    if duplicates_summary is not None:
        indep_penalty += min(22.0, phash_ratio * 15.0 + burst_ratio * 10.0)
    if split_status == "not_provided":
        indep_penalty += 15.0
    elif split_status == "ambiguous":
        indep_penalty += 25.0
    if leakage_grps > 0:
        indep_penalty += 50.0
    score_indep = _clamp_score(100.0 - indep_penalty)

    # 6. Visual & Domain Consistency (weight 0.10, skipped cleanly when modules didn't run)
    vis_dom_assessed = any(x is not None for x in (coverage_summary, domain_summary, cross_class_summary, policy_summary))
    vqd = (coverage_summary or {}).get("visual_quality_distributions", {})
    dark_cnt = int((vqd.get("brightness_buckets") or {}).get("dark", 0))
    blur_cnt = int((vqd.get("blur_buckets") or {}).get("blurry", 0))
    confounded_cnt = len((domain_summary or {}).get("class_source_confounding", []))
    cross_cand = int((cross_class_summary or {}).get("possible_class_inconsistency_candidates", 0))
    policy_cand = int((policy_summary or {}).get("candidate_findings_count", 0))

    vis_penalty = (
        min(20.0, ((dark_cnt + blur_cnt) / max(total_images, 1)) * 40.0)
        + min(25.0, confounded_cnt * 12.0)
        + min(20.0, (cross_cand / denom_objs) * 150.0)
        + min(15.0, policy_cand * 5.0)
    )
    score_vis_dom = _clamp_score(100.0 - vis_penalty) if vis_dom_assessed else None

    raw_components: list[dict[str, Any]] = [
        {
            "component_id": "structural_integrity",
            "title_vi": "Tính toàn vẹn tệp & Cấu trúc",
            "title_en": "File & Structural Integrity",
            "base_weight": 0.25,
            "assessed": total_images > 0,
            "score_pct": score_struct,
            "note_vi": f"{readable_images}/{total_images} ảnh đọc được, {high_struct_count} lỗi cấu trúc nghiêm trọng/cao.",
            "note_en": f"{readable_images}/{total_images} readable images, {high_struct_count} critical/high structural issues.",
        },
        {
            "component_id": "annotation_geometry",
            "title_vi": "Chất lượng nhãn & Hình học",
            "title_en": "Annotation & Geometry Integrity",
            "base_weight": 0.20,
            "assessed": total_objects > 0,
            "score_pct": score_geom,
            "note_vi": f"{ann_verified_err_count} lỗi hình học xác minh, {dup_ann_rec_count + dup_box_cnt} box trùng, {clipped_pct:.2f}% chạm biên.",
            "note_en": f"{ann_verified_err_count} verified geometry errors, {dup_ann_rec_count + dup_box_cnt} duplicate boxes, {clipped_pct:.2f}% clipped.",
        },
        {
            "component_id": "scale_and_sample_size",
            "title_vi": "Quy mô mẫu dữ liệu",
            "title_en": "Dataset Scale & Sample Size",
            "base_weight": 0.15,
            "assessed": True,
            "score_pct": score_scale,
            "note_vi": f"{annotated_images} ảnh có nhãn, {total_objects} đối tượng, lớp ít nhất có {min_class_count} mẫu.",
            "note_en": f"{annotated_images} annotated images, {total_objects} objects, minority class has {min_class_count} samples.",
        },
        {
            "component_id": "balance_and_coverage",
            "title_vi": "Cân bằng lớp & Độ phủ",
            "title_en": "Class Balance & Coverage",
            "base_weight": 0.15,
            "assessed": True,
            "score_pct": score_balance,
            "note_vi": (
                f"Lệch lớp {imbalance_ratio}x" if imbalance_ratio is not None else "Chỉ có 1 hoặc 0 lớp"
            )
            + (f", {miss_cov} lát cắt thiếu." if cov_assessed else "."),
            "note_en": (
                f"Class imbalance {imbalance_ratio}x" if imbalance_ratio is not None else "0-1 classes"
            )
            + (f", {miss_cov} missing coverage slices." if cov_assessed else "."),
        },
        {
            "component_id": "independence_and_splits",
            "title_vi": "Độ độc lập mẫu & Chia tập",
            "title_en": "Sample Independence & Splits",
            "base_weight": 0.15,
            "assessed": total_images > 0,
            "score_pct": score_indep,
            "note_vi": f"Split: {split_status}; {exact_dup_imgs} ảnh trùng 100%, {phash_dup_imgs} gần giống pHash, {burst_imgs} ảnh chuỗi liên tiếp.",
            "note_en": f"Split: {split_status}; {exact_dup_imgs} exact dups, {phash_dup_imgs} near-dups, {burst_imgs} burst frames.",
        },
        {
            "component_id": "visual_and_domain_consistency",
            "title_vi": "Đồng nhất thị giác & Nguồn",
            "title_en": "Visual & Domain Consistency",
            "base_weight": 0.10,
            "assessed": vis_dom_assessed,
            "score_pct": score_vis_dom,
            "note_vi": (
                f"{confounded_cnt} class phụ thuộc 1 nguồn, {cross_cand} ứng viên trùng chéo nhãn, {policy_cand} cảnh báo policy."
                if vis_dom_assessed
                else "Chưa đánh giá ở chế độ quick (bỏ qua Modules I/J/K/F)."
            ),
            "note_en": (
                f"{confounded_cnt} source-confounded classes, {cross_cand} cross-class candidates, {policy_cand} policy notes."
                if vis_dom_assessed
                else "Not assessed in quick mode (Modules I/J/K/F skipped)."
            ),
        },
    ]

    assessed_weight_sum = sum(c["base_weight"] for c in raw_components if c["assessed"] and c["score_pct"] is not None)
    quality_score_pct = 0.0
    for c in raw_components:
        if c["assessed"] and c["score_pct"] is not None and assessed_weight_sum > 0:
            eff_w = c["base_weight"] / assessed_weight_sum
            c["weight_effective"] = round(eff_w, 4)
            quality_score_pct += float(c["score_pct"]) * eff_w
        else:
            c["weight_effective"] = 0.0
    quality_score_pct = round(quality_score_pct, 1)

    if quality_score_pct >= 85.0:
        grade = "A"
    elif quality_score_pct >= 75.0:
        grade = "B"
    elif quality_score_pct >= 60.0:
        grade = "C"
    elif quality_score_pct >= 45.0:
        grade = "D"
    else:
        grade = "F"

    # Trainability verdict
    if (
        total_images == 0
        or readable_images == 0
        or total_objects == 0
        or annotated_images < 10
        or critical_count > max(1, int(0.1 * total_images))
        or quality_score_pct < 45.0
    ):
        verdict = "blocked"
        can_train = False
        verdict_vi = "Chưa thể huấn luyện (Cần khắc phục lỗi nền tảng)"
        verdict_en = "Blocked / Not Ready for Training"
        verdict_color = "#dc2626"
        summary_vi = (
            "Dataset đang thiếu dữ liệu hợp lệ hoặc gặp quá nhiều lỗi cấu trúc nghiêm trọng; cần xử lý trước khi huấn luyện."
        )
        summary_en = (
            "Dataset lacks valid labeled samples or has severe structural blockers; resolve them before training."
        )
    elif quality_score_pct < 65.0 or leakage_grps > 0 or critical_count > 0:
        verdict = "needs_cleanup"
        can_train = False
        verdict_vi = "Cần làm sạch trước khi huấn luyện chính thức"
        verdict_en = "Needs Cleanup Before Serious Training"
        verdict_color = "#ea580c"
        summary_vi = (
            "Phát hiện rò rỉ dữ liệu xuyên split, lỗi nghiêm trọng hoặc điểm chất lượng dưới 65%; nên làm sạch trước khi train."
        )
        summary_en = (
            "Detected split leakage, critical defects, or quality < 65%; clean the dataset before serious training."
        )
    elif (
        quality_score_pct < 85.0
        or split_status != "present"
        or (imbalance_ratio is not None and imbalance_ratio >= 10.0)
        or burst_ratio >= 0.5
        or phash_ratio >= 0.5
        or min_class_count < 50
        or analysis_mode == "quick"
    ):
        verdict = "ready_with_caveats"
        can_train = True
        verdict_vi = "Có thể huấn luyện (Kèm lưu ý quan trọng)"
        verdict_en = "Trainable with Important Caveats"
        verdict_color = "#d97706"
        summary_vi = (
            f"Dữ liệu đạt {quality_score_pct:.1f}% chất lượng kỹ thuật, đủ điều kiện đưa vào huấn luyện baseline/fine-tune ngay, "
            "nhưng cần xử lý các lưu ý về chia tập chống rò rỉ, cân bằng lớp hiếm và cấu hình độ phân giải phù hợp."
        )
        summary_en = (
            f"Dataset scores {quality_score_pct:.1f}% quality and is usable for baseline/fine-tuning, "
            "provided you address split leakage prevention, minority class handling, and scale configuration."
        )
    else:
        verdict = "ready"
        can_train = True
        verdict_vi = "Sẵn sàng huấn luyện"
        verdict_en = "Ready for Training"
        verdict_color = "#059669"
        summary_vi = f"Dataset đạt {quality_score_pct:.1f}% chất lượng, cấu trúc sạch và sẵn sàng đưa vào huấn luyện."
        summary_en = f"Dataset scores {quality_score_pct:.1f}% quality and is cleanly ready for training."

    small_pct = float((size_rel.get("small") or {}).get("pct", 0.0) or 0.0)
    med_pct = float((size_rel.get("medium") or {}).get("pct", 0.0) or 0.0)
    large_pct = float((size_rel.get("large") or {}).get("pct", 0.0) or 0.0)
    med_w = img_dist.get("width", {}).get("median")
    med_h = img_dist.get("height", {}).get("median")
    top_res = (img_dist.get("top_resolutions") or [{}])[0].get("resolution")
    mean_obj = float(obj_per_img_summary.get("mean") or 0.0)
    p95_obj = float(obj_per_img_summary.get("p95") or 0.0)
    max_obj = int(obj_per_img_summary.get("max") or 0)

    profile: dict[str, Any] = {
        "total_images": total_images,
        "readable_images": readable_images,
        "annotated_images": annotated_images,
        "empty_images": empty_images,
        "total_objects": total_objects,
        "num_classes": num_classes,
        "num_source_groups": num_sources,
        "min_class_count": min_class_count,
        "max_class_count": max_class_count,
        "median_class_count": median_class_count,
        "class_imbalance_ratio": imbalance_ratio,
        "median_width": med_w,
        "median_height": med_h,
        "top_resolution": top_res,
        "small_obj_pct": round(small_pct, 2),
        "medium_obj_pct": round(med_pct, 2),
        "large_obj_pct": round(large_pct, 2),
        "mean_objects_per_image": round(mean_obj, 2),
        "p95_objects_per_image": round(p95_obj, 1),
        "max_objects_per_image": max_obj,
        "phash_dup_pct": round(phash_ratio * 100.0, 1),
        "burst_pct": round(burst_ratio * 100.0, 1),
        "tiny_heavy": small_pct >= 45.0,
        "crowded_scene": mean_obj >= 6.0 or p95_obj >= 12.0,
        "video_burst_heavy": burst_ratio >= 0.4 or phash_ratio >= 0.5,
    }

    task_type = _infer_task_type(total_objects, annotation_type_counts, segmentation_summary)
    if task_type == "object_detection":
        task_label_vi = "Object Detection (Bounding Box)"
        task_label_en = "Object Detection (Bounding Box)"
        model_recommendations = _build_detection_models(
            profile=profile,
            tiny_heavy=bool(profile["tiny_heavy"]),
            crowded_scene=bool(profile["crowded_scene"]),
            imbalance_ratio=imbalance_ratio,
        )
    elif task_type == "instance_segmentation":
        task_label_vi = "Instance Segmentation (Polygon / Mask)"
        task_label_en = "Instance Segmentation (Polygon / Mask)"
        model_recommendations = _build_segmentation_models(profile)
    elif task_type == "mixed_detection_segmentation":
        task_label_vi = "Detection + Segmentation (Hỗn hợp Box & Polygon)"
        task_label_en = "Mixed Object Detection & Instance Segmentation"
        model_recommendations = (
            _build_detection_models(
                profile=profile,
                tiny_heavy=bool(profile["tiny_heavy"]),
                crowded_scene=bool(profile["crowded_scene"]),
                imbalance_ratio=imbalance_ratio,
            )[:3]
            + _build_segmentation_models(profile)[:2]
        )
    else:
        task_label_vi = "Chưa có nhãn Object (Cần gán nhãn / Classification)"
        task_label_en = "Unannotated / Image-Level Pool"
        model_recommendations = []

    # Actionable prioritized checklist
    checklist: list[dict[str, Any]] = []
    if leakage_grps > 0:
        checklist.append(
            {
                "priority": "must",
                "title_vi": "Loại bỏ rò rỉ dữ liệu xuyên Split",
                "title_en": "Resolve cross-split duplicate leakage",
                "detail_vi": f"Có {leakage_grps} nhóm ảnh trùng/gần trùng đang nằm ở cả train và val/test, làm sai lệch nghiêm trọng kết quả đánh giá.",
                "detail_en": f"{leakage_grps} duplicate group(s) span multiple splits, inflating validation metrics.",
                "metric": f"split_leakage_groups={leakage_grps}",
            }
        )
    if critical_count > 0 or ann_verified_err_count > 0:
        checklist.append(
            {
                "priority": "must",
                "title_vi": "Sửa lỗi cấu trúc & hình học đã xác minh",
                "title_en": "Fix verified structural and geometry errors",
                "detail_vi": f"Có {critical_count} lỗi critical và {ann_verified_err_count} lỗi tọa độ BBox/Polygon vượt khung hoặc không hợp lệ.",
                "detail_en": f"{critical_count} critical error(s) and {ann_verified_err_count} verified box/polygon errors.",
                "metric": f"critical={critical_count}, verified_geom={ann_verified_err_count}",
            }
        )
    if dup_ann_rec_count + dup_box_cnt > 0:
        checklist.append(
            {
                "priority": "must" if dup_ann_rec_count > 0 else "should",
                "title_vi": "Kiểm tra các bounding box trùng lặp trên cùng ảnh",
                "title_en": "Audit duplicate annotations on the same image",
                "detail_vi": f"Phát hiện {dup_ann_rec_count} bản ghi trùng hệt và {dup_box_cnt} cặp box trùng/lồng nhau (ví dụ img_3.xml).",
                "detail_en": f"Found {dup_ann_rec_count} exact duplicate annotation record(s) and {dup_box_cnt} overlapping/nested pairs.",
                "metric": f"dup_records={dup_ann_rec_count}, dup_boxes={dup_box_cnt}",
            }
        )
    if split_status != "present":
        checklist.append(
            {
                "priority": "must",
                "title_vi": "Thiết kế chia Train / Val / Test chống rò rỉ",
                "title_en": "Design a leakage-safe Train / Val / Test split",
                "detail_vi": (
                    f"Dataset hiện chưa chia split ({total_images} ảnh). Vì có {burst_imgs} ảnh chuỗi liên tiếp / {phash_dup_imgs} ảnh gần giống pHash, TUYỆT ĐỐI không chia ngẫu nhiên (random split); hãy chia theo đoạn video / ngày quay / camera bằng `diqp plan-splits`."
                    if profile["video_burst_heavy"]
                    else "Dataset chưa có thông tin split; hãy dùng `diqp plan-splits --strategy group_stratified` để chia tách an toàn."
                ),
                "detail_en": (
                    "Unsplit dataset with heavy burst/near-dup sequences: NEVER random-split; split by video sequence, camera, or capture day."
                    if profile["video_burst_heavy"]
                    else "Split metadata is absent; simulate a stratified group split before training."
                ),
                "metric": f"split_status={split_status}, burst={burst_imgs}/{total_images}",
            }
        )
    if imbalance_ratio is not None and imbalance_ratio >= 10.0:
        checklist.append(
            {
                "priority": "should",
                "title_vi": "Xử lý mất cân bằng lớp nghiêm trọng",
                "title_en": "Address strong class imbalance",
                "detail_vi": (
                    f"Tỷ lệ lệch lớp hiện tại là {imbalance_ratio}x (lớp ít nhất chỉ có {min_class_count} mẫu). "
                    "Hãy bổ sung thêm mẫu cho lớp hiếm hoặc bật Weighted/Repeat sampling, focal/class loss hoặc copy-paste augmentation (hoặc gộp/loại lớp nhiễu nếu không dùng cho suy luận)."
                ),
                "detail_en": f"Imbalance ratio is {imbalance_ratio}x (minority class={min_class_count}); consider targeted collection, class weights, or dropping unused noise labels.",
                "metric": f"imbalance={imbalance_ratio}x, min_class={min_class_count}",
            }
        )
    if profile["tiny_heavy"]:
        checklist.append(
            {
                "priority": "should",
                "title_vi": "Giữ độ phân giải cao cho vật thể siêu nhỏ",
                "title_en": "Preserve resolution for small-object detection",
                "detail_vi": f"Có {small_pct:.1f}% ({size_rel.get('small', {}).get('count', tiny_obj_cnt)} đối tượng) có diện tích < 1% khung hình. Không nên resize xuống 640x640 trực tiếp mà hãy dùng imgsz=1280, head P2 hoặc cắt tile SAHI.",
                "detail_en": f"{small_pct:.1f}% of objects are <1% image area. Avoid downsizing straight to 640px; prefer imgsz=1280, P2 head, or SAHI slicing.",
                "metric": f"small_obj={small_pct:.1f}%",
            }
        )
    if unmatched_imgs > 0 or empty_images > 0:
        checklist.append(
            {
                "priority": "tip",
                "title_vi": "Xác nhận các ảnh nền (0 đối tượng)",
                "title_en": "Confirm empty/background-only images",
                "detail_vi": f"Có {empty_images} ảnh hiện có 0 object (negative samples); kiểm tra nhanh để chắc chắn không phải ảnh bị sót nhãn.",
                "detail_en": f"{empty_images} images contain 0 objects; confirm whether they are intentional background samples.",
                "metric": f"empty_images={empty_images}",
            }
        )

    hardware_advice = {
        "cpu_only_note_vi": (
            f"Với {total_images} ảnh độ phân giải ~{top_res or 'HD/FHD'}, máy CPU-only CHỈ phù hợp chạy DIQP phân tích dữ liệu (quick-check / standard-check / full-check với local_stats_v1). KHÔNG nên huấn luyện detector thị giác trên CPU vì sẽ mất nhiều ngày."
        ),
        "cpu_only_note_en": (
            f"For {total_images} images at ~{top_res or 'HD/FHD'}, CPU-only machines are suited for DIQP analysis (quick/standard/full with local_stats_v1), not for training vision detectors."
        ),
        "gpu_cuda_note_vi": (
            "Huấn luyện thực tế nên dùng GPU NVIDIA CUDA (PyTorch CUDA wheel): "
            "• 8 GB VRAM: YOLO imgsz=640 (batch 16) hoặc SAHI tile 640 (batch 16), hoặc RF-DETR resolution=560/672 (batch 2 + grad_accum=8). "
            "• 16–24+ GB VRAM: YOLO imgsz=1280 (batch 8–16) hoặc RF-DETR resolution=896/1008 (batch 4–8, grad_accum=2–4) với AMP FP16/BF16."
        ),
        "gpu_cuda_note_en": (
            "For training, use an NVIDIA CUDA GPU: "
            "8 GB VRAM fits YOLO imgsz=640 / SAHI tiles (batch 16) or RF-DETR res=560/672 (batch 2, grad_accum=8); "
            "16–24+ GB VRAM supports YOLO imgsz=1280 (batch 8–16) and RF-DETR res=896/1008 cleanly with AMP FP16/BF16."
        ),
    }

    return {
        "quality_score_pct": quality_score_pct,
        "grade": grade,
        "verdict": verdict,
        "can_train": can_train,
        "verdict_vi": verdict_vi,
        "verdict_en": verdict_en,
        "verdict_color": verdict_color,
        "summary_vi": summary_vi,
        "summary_en": summary_en,
        "analysis_mode": analysis_mode,
        "task_type": task_type,
        "task_label_vi": task_label_vi,
        "task_label_en": task_label_en,
        "components": raw_components,
        "dataset_profile": profile,
        "model_recommendations": model_recommendations,
        "checklist": checklist,
        "hardware_advice": hardware_advice,
        "disclaimer_vi": (
            "Điểm chất lượng (%) và thông số gợi ý là chỉ số định lượng hỗ trợ ra quyết định dựa trên dữ liệu đo được; "
            "DIQP là công cụ chỉ đọc và KHÔNG tự động huấn luyện hay chỉnh sửa file gốc."
        ),
        "disclaimer_en": (
            "Quality percentage and suggested hyperparameters are data-driven starting points derived from measured dataset signals; "
            "DIQP is strictly read-only and never launches model training."
        ),
    }
