"""Tests for Modules I (Coverage), J (Domain Bias), and K (Policy Consistency)."""

from __future__ import annotations

from pathlib import Path

from diqp.adapters import get_adapter
from diqp.analysis.coverage import run_coverage_analysis
from diqp.analysis.domain import run_domain_analysis
from diqp.analysis.embeddings import extract_dataset_embeddings
from diqp.analysis.policy_consistency import run_policy_consistency_analysis
from diqp.config import ComputeConfig, DiqpConfig, InputConfig, ProjectConfig
from diqp.core.discovery import discover_files
from tests.conftest import write_jpeg, write_text


def test_coverage_domain_confounding_and_policy_variance(tmp_path: Path) -> None:
    ds = tmp_path / "cov_dom_pol"
    ws = tmp_path / "ws"
    meta_rows = ["relative_path,lighting,annotator"]

    # cam_dark: 6 dark images, tiny unclipped person boxes only, annotator=alice
    for i in range(6):
        rel = f"cam_dark/d_{i}.jpg"
        write_jpeg(ds / rel, 200, 200, color=(20, 20, 25))
        meta_rows.append(f"{rel},night,alice")
        # 2 tiny boxes per image -> 12 person objects (small rel area = 100 / 40000 = 0.0025)
        write_text(
            ds / f"cam_dark/d_{i}.xml",
            f"<annotation><filename>d_{i}.jpg</filename><size><width>200</width><height>200</height><depth>3</depth></size>"
            "<object><name>person</name><bndbox><xmin>40</xmin><ymin>40</ymin><xmax>50</xmax><ymax>50</ymax></bndbox></object>"
            "<object><name>person</name><bndbox><xmin>80</xmin><ymin>80</ymin><xmax>90</xmax><ymax>90</ymax></bndbox></object>"
            "</annotation>",
        )

    # cam_bright: 6 bright images, large border-clipped person boxes + shadow only here, annotator=bob
    for i in range(6):
        rel = f"cam_bright/b_{i}.jpg"
        write_jpeg(ds / rel, 200, 200, color=(230, 230, 225))
        meta_rows.append(f"{rel},day,bob")
        # 2 large clipped person boxes (area = 100*100 = 10000 -> rel 0.25, 100x larger!) + 1 shadow box
        write_text(
            ds / f"cam_bright/b_{i}.xml",
            f"<annotation><filename>b_{i}.jpg</filename><size><width>200</width><height>200</height><depth>3</depth></size>"
            "<object><name>person</name><bndbox><xmin>0</xmin><ymin>10</ymin><xmax>100</xmax><ymax>110</ymax></bndbox></object>"
            "<object><name>person</name><bndbox><xmin>100</xmin><ymin>90</ymin><xmax>200</xmax><ymax>190</ymax></bndbox></object>"
            "<object><name>shadow</name><bndbox><xmin>20</xmin><ymin>20</ymin><xmax>70</xmax><ymax>70</ymax></bndbox></object>"
            "</annotation>",
        )

    meta_csv = tmp_path / "metadata.csv"
    write_text(meta_csv, "\n".join(meta_rows) + "\n")

    cfg = DiqpConfig(
        project=ProjectConfig(name="cdp", dataset_root=ds, output_dir=ws),
        input=InputConfig(metadata_csv=meta_csv),
        compute=ComputeConfig(embedding_model="local_stats_v1"),
    )
    disc = discover_files(ds, [".jpg"])
    dataset = get_adapter("voc_xml").parse(ds, disc, cfg)
    bundle = extract_dataset_embeddings(dataset, cfg, ws)

    # Module I: Coverage
    cov_sum, per_img_q, cov_findings = run_coverage_analysis(dataset, cfg)
    assert cov_sum["visual_quality_distributions"]["brightness_buckets"]["dark"] == 6
    assert cov_sum["visual_quality_distributions"]["brightness_buckets"]["bright"] == 6
    assert cov_sum["known_external_metadata_distributions"]["lighting"] == {"day": 6, "night": 6}
    assert any(
        m["dimension"] == "class_x_source_group" and m["class_name"] == "shadow" and m["source_group"] == "cam_dark"
        for m in cov_sum["missing_combinations"]
    )
    assert {f.type for f in cov_findings} >= {"coverage_gap_observation", "image_quality_observation"}

    # Module J: Domain & Source Bias
    dom_sum, dom_findings = run_domain_analysis(
        dataset,
        cfg,
        per_image_quality=per_img_q,
        image_embeddings=bundle.image_embedding_map(),
    )
    assert dom_sum["num_source_groups"] == 2
    assert any(c["class_name"] == "shadow" and c["dominant_source_group"] == "cam_bright" for c in dom_sum["class_source_confounding"])
    assert dom_sum["source_predictability_diagnostic"]["ran"] is True
    assert dom_sum["source_predictability_diagnostic"]["cv_accuracy"] >= 0.9
    assert any(f.type == "class_source_confounding" for f in dom_findings)

    # Module K: Policy Consistency
    pol_sum, pol_findings = run_policy_consistency_analysis(dataset, cfg)
    assert pol_sum["has_annotator_metadata"] is True
    assert set(pol_sum["annotators_detected"]) == {"alice", "bob"}
    pol_types = {f.type for f in pol_findings}
    assert "policy_small_object_threshold_variance" in pol_types
    assert "policy_truncation_variance" in pol_types
    assert all("paired_examples" in f.evidence for f in pol_findings)
