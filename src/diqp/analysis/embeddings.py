"""Module D: Pluggable visual embeddings (image-level, object-crop, context-crop) and caching."""

from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFile

from diqp.config.models import DiqpConfig
from diqp.core.ids import compute_file_sha256
from diqp.core.schemas import CanonicalDataset, ImageRecord, ObjectAnnotationRecord
from diqp.storage.cache import EmbeddingCache

_DINOV2_MODELS = {"dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14"}


class EncoderUnavailableError(RuntimeError):
    """Raised when a requested deep embedding backend is unavailable locally."""


@dataclass(slots=True)
class EncoderMetadata:
    """Provenance metadata identifying the exact visual encoder and preprocessing."""

    name: str
    revision: str
    preprocessing_version: str
    embedding_dim: int
    device: str
    is_pretrained_deep_encoder: bool
    backend_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseEmbeddingEncoder(ABC):
    """Pluggable visual embedding encoder contract."""

    metadata: EncoderMetadata

    @abstractmethod
    def encode_batch(self, images: list[Image.Image]) -> np.ndarray:
        """Encode a batch of RGB PIL images into L2-normalized `(B, D)` float32 embeddings."""


class LightweightVisualEncoder(BaseEmbeddingEncoder):
    """Fast deterministic CPU visual descriptor (128-d multi-region RGB/HSV + edge grid).

    Available out of the box without PyTorch/CUDA; install `diqp[embeddings]` for DINOv2.
    """

    def __init__(self) -> None:
        self.metadata = EncoderMetadata(
            name="local_stats_v1",
            revision="1.0.0",
            preprocessing_version="rgb64_hsv_grad_v1",
            embedding_dim=128,
            device="cpu",
            is_pretrained_deep_encoder=False,
            backend_note=(
                "Lightweight deterministic CPU visual descriptor (128-d RGB/HSV histograms + "
                "spatial quadrant stats + edge-orientation grid). Install optional 'diqp[embeddings]' "
                "and use --embedding-model dinov2_vits14 for pretrained DINOv2 semantic features."
            ),
        )

    @staticmethod
    def _encode_one(im: Image.Image) -> np.ndarray:
        resized = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0

        # 1. Global RGB histograms (3 * 8 = 24 dims)
        rgb_hists = []
        for ch in range(3):
            hist, _ = np.histogram(arr[:, :, ch], bins=8, range=(0.0, 1.0))
            rgb_hists.append(hist.astype(np.float32) / 4096.0)

        # 2. Global HSV histograms (12 + 6 + 6 = 24 dims)
        hsv_arr = np.asarray(resized.convert("HSV"), dtype=np.float32) / 255.0
        h_hist, _ = np.histogram(hsv_arr[:, :, 0], bins=12, range=(0.0, 1.0))
        s_hist, _ = np.histogram(hsv_arr[:, :, 1], bins=6, range=(0.0, 1.0))
        v_hist, _ = np.histogram(hsv_arr[:, :, 2], bins=6, range=(0.0, 1.0))
        hsv_vec = np.concatenate(
            [
                h_hist.astype(np.float32) / 4096.0,
                s_hist.astype(np.float32) / 4096.0,
                v_hist.astype(np.float32) / 4096.0,
            ]
        )

        # 3. 2x2 spatial quadrant RGB mean + std (4 * 6 = 24 dims)
        quad_stats: list[np.ndarray] = []
        for qy in (0, 32):
            for qx in (0, 32):
                patch = arr[qy : qy + 32, qx : qx + 32]
                quad_stats.append(patch.mean(axis=(0, 1)))
                quad_stats.append(patch.std(axis=(0, 1)))
        quad_vec = np.concatenate(quad_stats)

        # 4. 4x4 coarse luminance grid (16 dims)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        lum_grid = gray.reshape(4, 16, 4, 16).mean(axis=(1, 3)).ravel()

        # 5. 2x2 quadrants * 8-bin gradient orientation histogram (32 dims)
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
        mag = np.hypot(gx, gy)
        ang = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi)
        ang_bins = np.clip((ang * 8.0).astype(np.int32), 0, 7)

        grad_quad_vecs: list[np.ndarray] = []
        for qy in (0, 32):
            for qx in (0, 32):
                m_q = mag[qy : qy + 32, qx : qx + 32].ravel()
                b_q = ang_bins[qy : qy + 32, qx : qx + 32].ravel()
                oh = np.bincount(b_q, weights=m_q, minlength=8).astype(np.float32)
                oh = oh / max(float(oh.sum()), 1e-6)
                grad_quad_vecs.append(oh)

        # 6. 8 global luminance/edge summary stats (8 dims)
        center = gray[16:48, 16:48]
        border_mean = float(gray.mean()) * 2.0 - float(center.mean())
        global_stats = np.asarray(
            [
                float(gray.mean()),
                float(gray.std()),
                float(np.percentile(gray, 10)),
                float(np.percentile(gray, 90)),
                float(mag.mean()),
                float(mag.std()),
                float(center.mean()),
                float(border_mean),
            ],
            dtype=np.float32,
        )

        vec = np.concatenate(
            [*rgb_hists, hsv_vec, quad_vec, lum_grid, *grad_quad_vecs, global_stats]
        ).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-12)

    def encode_batch(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.metadata.embedding_dim), dtype=np.float32)
        rows = [self._encode_one(im) for im in images]
        return np.vstack(rows).astype(np.float32)


def resolve_torch_device(requested: str) -> str:
    """Resolve PyTorch compute device with safe CPU fallback."""
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        if requested == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class DinoV2Encoder(BaseEmbeddingEncoder):
    """Pretrained DINOv2 encoder via PyTorch + torchvision (optional dependency)."""

    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        *,
        revision: str = "main",
        device: str = "auto",
        local_only: bool = True,
        local_weights_dir: Path | None = None,
    ) -> None:
        if model_name not in _DINOV2_MODELS:
            raise ValueError(
                f"Unsupported DINOv2 variant '{model_name}'. Choose from: {', '.join(sorted(_DINOV2_MODELS))}"
            )
        try:
            import torch
            from torchvision import transforms
        except ImportError as exc:
            raise EncoderUnavailableError(
                f"Requested '{model_name}', but PyTorch/torchvision are not installed in .venv. "
                "Install optional CPU embeddings with: python -m pip install -e '.[embeddings]' "
                "(or install the official CUDA PyTorch wheel from https://pytorch.org/get-started/locally/)."
            ) from exc

        resolved_device = resolve_torch_device(device)
        self._torch = torch
        self._device = resolved_device

        if local_weights_dir is not None:
            torch.hub.set_dir(str(local_weights_dir))

        hub_dir = Path(torch.hub.get_dir())
        cached_repo = any(hub_dir.glob("facebookresearch_dinov2*"))
        if local_only and not cached_repo:
            raise EncoderUnavailableError(
                f"privacy.local_only=True and DINOv2 weights for '{model_name}' were not found in "
                f"torch hub cache '{hub_dir}'. Pre-populate weights locally or use --embedding-model local_stats_v1."
            )

        try:
            model = torch.hub.load(
                f"facebookresearch/dinov2:{revision}",
                model_name,
                pretrained=True,
                trust_repo=True,
            )
        except Exception as exc:
            raise EncoderUnavailableError(
                f"Failed to load DINOv2 model '{model_name}' (revision='{revision}'): {exc}"
            ) from exc

        model.eval()
        model.to(resolved_device)
        self._model = model
        embed_dim = int(getattr(model, "embed_dim", 384))
        self._transform = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        self.metadata = EncoderMetadata(
            name=model_name,
            revision=revision,
            preprocessing_version="dinov2_imagenet224_v1",
            embedding_dim=embed_dim,
            device=resolved_device,
            is_pretrained_deep_encoder=True,
            backend_note=f"DINOv2 pretrained backbone ({model_name}, revision={revision}) on {resolved_device}.",
        )

    def encode_batch(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.metadata.embedding_dim), dtype=np.float32)
        torch = self._torch
        tensors = [self._transform(im.convert("RGB")) for im in images]
        batch = torch.stack(tensors).to(self._device)
        with torch.no_grad():
            feats = self._model(batch)
            feats = torch.nn.functional.normalize(feats, p=2, dim=1)
        return feats.detach().cpu().numpy().astype(np.float32)


def _dinov2_cached_locally(local_weights_dir: Path | None) -> bool:
    try:
        import torch
        import torchvision  # noqa: F401
    except ImportError:
        return False
    hub_dir = Path(local_weights_dir) if local_weights_dir is not None else Path(torch.hub.get_dir())
    return any(hub_dir.glob("facebookresearch_dinov2*"))


def resolve_encoder(config: DiqpConfig) -> BaseEmbeddingEncoder:
    """Resolve configured embedding encoder (auto selects DINOv2 if cached/allowed, else local_stats_v1)."""
    requested = config.compute.embedding_model.strip()
    ecfg = config.analysis.embeddings_config
    if requested == "local_stats_v1":
        return LightweightVisualEncoder()
    if requested == "auto":
        if _dinov2_cached_locally(ecfg.local_weights_dir) or not config.privacy.local_only:
            try:
                return DinoV2Encoder(
                    "dinov2_vits14",
                    revision=ecfg.dinov2_revision,
                    device=config.compute.device,
                    local_only=config.privacy.local_only,
                    local_weights_dir=ecfg.local_weights_dir,
                )
            except EncoderUnavailableError:
                return LightweightVisualEncoder()
        return LightweightVisualEncoder()
    if requested in _DINOV2_MODELS:
        return DinoV2Encoder(
            requested,
            revision=ecfg.dinov2_revision,
            device=config.compute.device,
            local_only=config.privacy.local_only,
            local_weights_dir=ecfg.local_weights_dir,
        )
    raise ValueError(
        f"Unknown embedding_model '{requested}'. Supported: auto, local_stats_v1, {', '.join(sorted(_DINOV2_MODELS))}."
    )


@dataclass(slots=True)
class EmbeddingBundle:
    """Extracted image, object, and context embedding matrices and provenance."""

    encoder_meta: EncoderMetadata
    image_ids: list[str]
    image_matrix: np.ndarray
    object_ids: list[str]
    object_matrix: np.ndarray
    context_ids: list[str]
    context_matrix: np.ndarray
    cache_hits: int
    cache_misses: int
    skipped_objects: int
    summary: dict[str, Any]

    def image_embedding_map(self) -> dict[str, np.ndarray]:
        return {
            iid: self.image_matrix[idx] for idx, iid in enumerate(self.image_ids)
        }


def _geometry_signature(obj: ObjectAnnotationRecord, mask_bg: bool) -> str:
    box_str = ",".join(f"{v:.2f}" for v in (obj.bbox_xyxy or []))
    if mask_bg and obj.polygon:
        poly_str = ";".join(f"{p[0]:.1f},{p[1]:.1f}" for p in obj.polygon)
        poly_hash = hashlib.sha256(poly_str.encode("utf-8")).hexdigest()[:12]
        return f"box:{box_str}|poly:{poly_hash}"
    return f"box:{box_str}"


def _crop_with_padding(
    rgb_img: Image.Image,
    bbox_xyxy: list[float],
    padding_ratio: float,
    *,
    polygon: list[list[float]] | None = None,
    mask_background: bool = False,
) -> Image.Image | None:
    iw, ih = rgb_img.size
    x1, y1, x2, y2 = bbox_xyxy
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.0 or bh <= 0.0:
        return None
    pad_x = bw * padding_ratio
    pad_y = bh * padding_ratio
    cx1 = max(0, int(math.floor(x1 - pad_x)))
    cy1 = max(0, int(math.floor(y1 - pad_y)))
    cx2 = min(iw, int(math.ceil(x2 + pad_x)))
    cy2 = min(ih, int(math.ceil(y2 + pad_y)))
    if cx2 - cx1 < 1 or cy2 - cy1 < 1:
        return None

    crop = rgb_img.crop((cx1, cy1, cx2, cy2))
    if mask_background and polygon and len(polygon) >= 3:
        mask = Image.new("L", crop.size, 0)
        draw = ImageDraw.Draw(mask)
        shifted = [(p[0] - cx1, p[1] - cy1) for p in polygon]
        draw.polygon(shifted, fill=255)
        bg = Image.new("RGB", crop.size, (128, 128, 128))
        bg.paste(crop, mask=mask)
        return bg
    return crop


def extract_dataset_embeddings(
    dataset: CanonicalDataset,
    config: DiqpConfig,
    workspace: Path,
    *,
    encoder: BaseEmbeddingEncoder | None = None,
) -> EmbeddingBundle:
    """Extract image-level, object-crop, and context-crop embeddings with workspace caching."""
    enc = encoder or resolve_encoder(config)
    meta = enc.metadata
    ecfg = config.analysis.embeddings_config
    use_cache = config.compute.cache_embeddings
    batch_size = config.compute.batch_size

    # Plan all requested embeddings first
    image_tasks: list[tuple[ImageRecord, str]] = []
    object_tasks: list[tuple[ImageRecord, ObjectAnnotationRecord, str, str]] = []
    skipped_objects = 0

    for img in dataset.images:
        if not img.readable:
            continue
        img_sha = img.sha256
        if img_sha is None:
            try:
                img_sha = compute_file_sha256(Path(img.absolute_path))
                img.sha256 = img_sha
            except OSError:
                img_sha = f"meta:{img.file_size}:{img.relative_path}"

        img_key = EmbeddingCache.make_cache_key(
            image_sha256=img_sha,
            geometry_sig="full_image",
            level="image",
            padding_ratio=0.0,
            masked=False,
            encoder_name=meta.name,
            encoder_revision=meta.revision,
            preproc_version=meta.preprocessing_version,
        )
        image_tasks.append((img, img_key))

        for obj in img.annotations:
            if ecfg.max_objects is not None and len(object_tasks) >= ecfg.max_objects:
                skipped_objects += 1
                continue
            if obj.bbox_xyxy is None or len(obj.bbox_xyxy) != 4 or not all(
                math.isfinite(v) for v in obj.bbox_xyxy
            ):
                skipped_objects += 1
                continue
            bw = obj.bbox_xyxy[2] - obj.bbox_xyxy[0]
            bh = obj.bbox_xyxy[3] - obj.bbox_xyxy[1]
            if bw < ecfg.min_crop_size_px or bh < ecfg.min_crop_size_px:
                skipped_objects += 1
                continue
            geom_sig_obj = _geometry_signature(obj, ecfg.mask_object_background)
            geom_sig_ctx = _geometry_signature(obj, False)
            obj_key = EmbeddingCache.make_cache_key(
                image_sha256=img_sha,
                geometry_sig=geom_sig_obj,
                level="object",
                padding_ratio=ecfg.object_padding_ratio,
                masked=bool(ecfg.mask_object_background and obj.polygon),
                encoder_name=meta.name,
                encoder_revision=meta.revision,
                preproc_version=meta.preprocessing_version,
            )
            ctx_key = EmbeddingCache.make_cache_key(
                image_sha256=img_sha,
                geometry_sig=geom_sig_ctx,
                level="context",
                padding_ratio=ecfg.context_padding_ratio,
                masked=False,
                encoder_name=meta.name,
                encoder_revision=meta.revision,
                preproc_version=meta.preprocessing_version,
            )
            object_tasks.append((img, obj, obj_key, ctx_key))

    all_keys = [k for _, k in image_tasks] + [k for _, _, k, _ in object_tasks] + [
        k for _, _, _, k in object_tasks
    ]

    cached: dict[str, np.ndarray] = {}
    cache_ctx: EmbeddingCache | None = None
    if use_cache:
        cache_ctx = EmbeddingCache(workspace / "cache" / "embeddings.sqlite")
        cached = cache_ctx.get_many(all_keys)

    cache_hits = len(cached)
    computed_vectors: dict[str, np.ndarray] = dict(cached)
    pending_crops: list[tuple[str, Image.Image]] = []
    pending_puts: list[tuple[str, np.ndarray]] = []
    cache_misses = 0

    def _flush_batch() -> None:
        if not pending_crops:
            return
        keys = [k for k, _ in pending_crops]
        imgs_batch = [im for _, im in pending_crops]
        vecs = enc.encode_batch(imgs_batch)
        for k, v in zip(keys, vecs, strict=True):
            computed_vectors[k] = v
            pending_puts.append((k, v))
        pending_crops.clear()
        if cache_ctx is not None and len(pending_puts) >= 256:
            cache_ctx.put_many(
                pending_puts,
                encoder_name=meta.name,
                encoder_revision=meta.revision,
                preproc_version=meta.preprocessing_version,
            )
            pending_puts.clear()

    # Group object tasks by image_id so each image is opened at most once when any key misses
    objs_by_img: dict[str, list[tuple[ObjectAnnotationRecord, str, str]]] = {}
    for img, obj, ok, ck in object_tasks:
        objs_by_img.setdefault(img.image_id, []).append((obj, ok, ck))

    prev_trunc = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        for img, img_key in image_tasks:
            img_objs = objs_by_img.get(img.image_id, [])
            need_img = img_key not in computed_vectors
            missing_objs = [
                (o, ok, ck)
                for o, ok, ck in img_objs
                if ok not in computed_vectors or ck not in computed_vectors
            ]
            if not need_img and not missing_objs:
                continue

            try:
                with open(img.absolute_path, "rb") as fh:
                    with Image.open(fh) as src:
                        rgb = src.convert("RGB")
            except Exception:
                continue

            if need_img:
                cache_misses += 1
                pending_crops.append((img_key, rgb.copy()))
                if len(pending_crops) >= batch_size:
                    _flush_batch()

            for o, ok, ck in missing_objs:
                assert o.bbox_xyxy is not None
                if ok not in computed_vectors:
                    crop_o = _crop_with_padding(
                        rgb,
                        o.bbox_xyxy,
                        ecfg.object_padding_ratio,
                        polygon=o.polygon,
                        mask_background=ecfg.mask_object_background,
                    )
                    if crop_o is not None:
                        cache_misses += 1
                        pending_crops.append((ok, crop_o))
                        if len(pending_crops) >= batch_size:
                            _flush_batch()
                if ck not in computed_vectors:
                    crop_c = _crop_with_padding(
                        rgb,
                        o.bbox_xyxy,
                        ecfg.context_padding_ratio,
                        polygon=None,
                        mask_background=False,
                    )
                    if crop_c is not None:
                        cache_misses += 1
                        pending_crops.append((ck, crop_c))
                        if len(pending_crops) >= batch_size:
                            _flush_batch()

        _flush_batch()
        if cache_ctx is not None and pending_puts:
            cache_ctx.put_many(
                pending_puts,
                encoder_name=meta.name,
                encoder_revision=meta.revision,
                preproc_version=meta.preprocessing_version,
            )
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_trunc
        if cache_ctx is not None:
            cache_ctx.close()

    # Assemble deterministic ordered matrices
    dim = meta.embedding_dim
    img_ids: list[str] = []
    img_vecs: list[np.ndarray] = []
    for img, img_key in image_tasks:
        vec = computed_vectors.get(img_key)
        if vec is not None:
            img_ids.append(img.image_id)
            img_vecs.append(vec)

    obj_ids: list[str] = []
    obj_vecs: list[np.ndarray] = []
    ctx_ids: list[str] = []
    ctx_vecs: list[np.ndarray] = []
    for _, obj, ok, ck in object_tasks:
        ov = computed_vectors.get(ok)
        cv = computed_vectors.get(ck)
        if ov is not None and cv is not None:
            obj_ids.append(obj.object_id)
            obj_vecs.append(ov)
            ctx_ids.append(obj.object_id)
            ctx_vecs.append(cv)

    img_mat = np.vstack(img_vecs).astype(np.float32) if img_vecs else np.zeros((0, dim), dtype=np.float32)
    obj_mat = np.vstack(obj_vecs).astype(np.float32) if obj_vecs else np.zeros((0, dim), dtype=np.float32)
    ctx_mat = np.vstack(ctx_vecs).astype(np.float32) if ctx_vecs else np.zeros((0, dim), dtype=np.float32)

    summary = {
        "encoder": meta.to_dict(),
        "images_embedded": len(img_ids),
        "objects_embedded": len(obj_ids),
        "skipped_objects": skipped_objects,
        "cache_enabled": use_cache,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "object_padding_ratio": ecfg.object_padding_ratio,
        "context_padding_ratio": ecfg.context_padding_ratio,
        "mask_object_background": ecfg.mask_object_background,
    }
    return EmbeddingBundle(
        encoder_meta=meta,
        image_ids=img_ids,
        image_matrix=img_mat,
        object_ids=obj_ids,
        object_matrix=obj_mat,
        context_ids=ctx_ids,
        context_matrix=ctx_mat,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        skipped_objects=skipped_objects,
        summary=summary,
    )


def save_embedding_index(run_dir: Path, bundle: EmbeddingBundle) -> Path:
    """Persist NumPy embedding matrices and ID indexes under `run_dir/embedding_index/`."""
    idx_dir = run_dir / "embedding_index"
    idx_dir.mkdir(parents=True, exist_ok=True)
    np.save(idx_dir / "image_embeddings.npy", bundle.image_matrix)
    np.save(idx_dir / "object_embeddings.npy", bundle.object_matrix)
    np.save(idx_dir / "context_embeddings.npy", bundle.context_matrix)

    with open(idx_dir / "image_index.json", "w", encoding="utf-8") as fh:
        json.dump(bundle.image_ids, fh)
    with open(idx_dir / "object_index.json", "w", encoding="utf-8") as fh:
        json.dump(bundle.object_ids, fh)
    with open(idx_dir / "context_index.json", "w", encoding="utf-8") as fh:
        json.dump(bundle.context_ids, fh)
    with open(idx_dir / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(bundle.summary, fh, indent=2)
    return idx_dir


def load_embedding_index(run_dir: Path) -> dict[str, Any] | None:
    """Load persisted embedding index from a run directory if present."""
    idx_dir = run_dir / "embedding_index"
    meta_path = idx_dir / "meta.json"
    if not meta_path.is_file():
        return None
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    with open(idx_dir / "image_index.json", encoding="utf-8") as fh:
        image_ids = json.load(fh)
    with open(idx_dir / "object_index.json", encoding="utf-8") as fh:
        object_ids = json.load(fh)
    return {
        "meta": meta,
        "image_ids": image_ids,
        "object_ids": object_ids,
        "image_embeddings": np.load(idx_dir / "image_embeddings.npy"),
        "object_embeddings": np.load(idx_dir / "object_embeddings.npy"),
        "context_embeddings": np.load(idx_dir / "context_embeddings.npy"),
    }
