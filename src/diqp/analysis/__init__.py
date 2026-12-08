"""Analysis engine modules (Modules A-K, O, splits, quality dimensions)."""

from diqp.analysis.active_learning import run_active_learning_selection
from diqp.analysis.clustering import generate_candidate_crop_thumbnails, run_clustering_analysis
from diqp.analysis.coverage import run_coverage_analysis
from diqp.analysis.cross_class import run_cross_class_analysis
from diqp.analysis.domain import run_domain_analysis
from diqp.analysis.duplicates import run_duplicate_detection
from diqp.analysis.embeddings import (
    BaseEmbeddingEncoder,
    DinoV2Encoder,
    EncoderUnavailableError,
    LightweightVisualEncoder,
    extract_dataset_embeddings,
    load_embedding_index,
    resolve_encoder,
    save_embedding_index,
)
from diqp.analysis.geometry import run_geometry_analysis
from diqp.analysis.hard_examples import build_hard_example_queues
from diqp.analysis.impact import analyze_evaluation_evidence, load_evaluation_summary
from diqp.analysis.model_audit import load_predictions, run_model_audit
from diqp.analysis.policy_consistency import run_policy_consistency_analysis
from diqp.analysis.quality_dimensions import build_quality_dimensions, build_recommendations
from diqp.analysis.segmentation import generate_segmentation_overlays, run_segmentation_analysis
from diqp.analysis.splits import (
    build_split_report,
    check_split_manifest_staleness,
    simulate_split_proposal,
)
from diqp.analysis.statistics import compute_dataset_statistics
from diqp.analysis.structural import run_structural_validation
from diqp.analysis.training_advisor import build_training_readiness
from diqp.analysis.versioning import compare_runs, resolve_run_dir, save_comparison_artifacts

__all__ = [
    "BaseEmbeddingEncoder",
    "DinoV2Encoder",
    "EncoderUnavailableError",
    "LightweightVisualEncoder",
    "analyze_evaluation_evidence",
    "build_hard_example_queues",
    "build_quality_dimensions",
    "build_recommendations",
    "build_split_report",
    "build_training_readiness",
    "check_split_manifest_staleness",
    "compare_runs",
    "compute_dataset_statistics",
    "extract_dataset_embeddings",
    "generate_candidate_crop_thumbnails",
    "generate_segmentation_overlays",
    "load_embedding_index",
    "load_evaluation_summary",
    "load_predictions",
    "resolve_encoder",
    "resolve_run_dir",
    "run_active_learning_selection",
    "run_clustering_analysis",
    "run_coverage_analysis",
    "run_cross_class_analysis",
    "run_domain_analysis",
    "run_duplicate_detection",
    "run_geometry_analysis",
    "run_model_audit",
    "run_policy_consistency_analysis",
    "run_segmentation_analysis",
    "run_structural_validation",
    "save_comparison_artifacts",
    "save_embedding_index",
    "simulate_split_proposal",
]
