"""Typer CLI entry point for Dataset Intelligence & Quality Platform (diqp)."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from diqp import __version__
from diqp.adapters import list_supported_formats
from diqp.config.models import (
    DiqpConfig,
    InputConfig,
    ProjectConfig,
    WorkspaceSafetyError,
    load_config,
    resolve_workspace,
    save_config,
)
from diqp.core.orchestrator import (
    FormatSelectionError,
    RunResult,
    normalize_analysis_mode,
    run_analyze,
    run_audit_predictions,
    run_combined_check,
    run_compare,
    run_export_review,
    run_inspect,
    run_plan_splits,
    run_report,
    run_scan,
    run_select_unlabeled,
    run_split_report,
)
from diqp.review import serve_review_app

app = typer.Typer(
    name="diqp",
    help=(
        "Dataset Intelligence & Quality Platform (DIQP) — read-only computer-vision "
        "dataset analysis and reporting tool."
    ),
    no_args_is_help=True,
    add_completion=False,
)

console = Console()
err_console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"diqp {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the installed diqp version and exit.",
    ),
) -> None:
    """Dataset Intelligence & Quality Platform (read-only informational tool)."""


def _load_or_build_config(
    dataset_root: Path,
    workspace: Path | None,
    config_path: Path | None,
    fmt: str | None,
) -> tuple[Path, DiqpConfig]:
    resolved_ws = resolve_workspace(dataset_root, workspace)
    candidate_cfg = config_path if config_path is not None else (resolved_ws / "diqp.yaml")

    if config_path is not None and not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: '{config_path}'.")

    if candidate_cfg.is_file():
        cfg = load_config(candidate_cfg)
        # Keep dataset_root / output_dir aligned with explicit CLI args
        cfg.project.dataset_root = dataset_root.resolve()
        cfg.project.output_dir = resolved_ws
        _, resolved_ws = resolve_workspace(cfg.project.dataset_root, resolved_ws), resolved_ws
    else:
        cfg = DiqpConfig(
            project=ProjectConfig(
                name=dataset_root.resolve().name or "dataset_project",
                dataset_root=dataset_root.resolve(),
                output_dir=resolved_ws,
            ),
            input=InputConfig(),
        )

    if fmt is not None:
        if fmt != "auto" and fmt not in list_supported_formats():
            raise ValueError(
                f"Unknown format '{fmt}'. Supported: auto, {', '.join(list_supported_formats())}"
            )
        cfg.input.format = fmt  # type: ignore[assignment]

    return resolved_ws, cfg


@app.command()
def init(
    dataset_root: Path = typer.Argument(..., exists=True, file_okay=False, help="Path to source dataset (read-only)."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Separate DIQ workspace path outside dataset_root."),
    name: str | None = typer.Option(None, "--name", help="Project name."),
    fmt: str = typer.Option("auto", "--format", "-f", help="Input annotation format (or 'auto')."),
    force: bool = typer.Option(False, "--force", help="Overwrite existing diqp.yaml in workspace."),
) -> None:
    """Initialize a diqp.yaml project configuration inside a separate DIQ workspace."""
    try:
        resolved_ds = dataset_root.resolve()
        proj_name = name or resolved_ds.name or "dataset_project"
        resolved_ws = resolve_workspace(resolved_ds, workspace, project_name=proj_name)
    except WorkspaceSafetyError as exc:
        err_console.print(f"[red]Workspace safety error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    cfg_file = resolved_ws / "diqp.yaml"
    if cfg_file.exists() and not force:
        err_console.print(
            f"[red]Refusing to overwrite existing config:[/red] '{cfg_file}'. Use --force to overwrite."
        )
        raise typer.Exit(code=1)

    if fmt != "auto" and fmt not in list_supported_formats():
        err_console.print(f"[red]Unsupported format:[/red] {fmt}")
        raise typer.Exit(code=2)

    cfg = DiqpConfig(
        project=ProjectConfig(
            name=proj_name,
            dataset_root=resolved_ds,
            output_dir=resolved_ws,
        ),
        input=InputConfig(format=fmt),  # type: ignore[arg-type]
    )

    try:
        inspect_res = run_inspect(resolved_ds, cfg)
        if fmt == "auto" and inspect_res.detection.selected_format:
            cfg.input.format = inspect_res.detection.selected_format  # type: ignore[assignment]
        save_config(cfg, cfg_file)
    except Exception as exc:
        err_console.print(f"[red]Initialization failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Initialized DIQP workspace:[/green] {resolved_ws}")
    console.print(f"Configuration saved to: [bold]{cfg_file}[/bold]")
    console.print(f"Source dataset (read-only): {resolved_ds}")
    console.print(
        f"Detected format: [bold]{inspect_res.detection.selected_format or 'unknown'}[/bold] "
        f"(status={inspect_res.detection.status}, conf={inspect_res.detection.selected_confidence:.2f})"
    )
    if inspect_res.detection.status == "requires_mapping":
        console.print(
            "[yellow]Custom XML detected:[/yellow] Run `diqp inspect` with `--xml-sample` "
            "and add `input.xml_mapping` to your diqp.yaml."
        )


@app.command()
def inspect(
    dataset_root: Path = typer.Argument(..., exists=True, file_okay=False, help="Path to source dataset (read-only)."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Optional DIQ workspace containing diqp.yaml."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional path to diqp.yaml."),
    fmt: str | None = typer.Option(None, "--format", "-f", help="Override format detection."),
    xml_sample: bool = typer.Option(False, "--xml-sample", help="Print sanitized XML schema structure and starter mapping."),
    xml_max_files: int = typer.Option(20, "--xml-max-files", min=1, max=200, help="Max XML files to sample for schema discovery."),
    json_output: bool = typer.Option(False, "--json", help="Print inspection summary as JSON."),
) -> None:
    """Inspect a dataset folder read-only: files, pairs, format, XML schema, and splits."""
    try:
        resolved_ds = dataset_root.resolve()
        _, cfg = _load_or_build_config(resolved_ds, workspace, config, fmt)
        res = run_inspect(resolved_ds, cfg, xml_max_files=xml_max_files)
    except WorkspaceSafetyError as exc:
        err_console.print(f"[red]Workspace safety error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        err_console.print(f"[red]Inspect failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    det = res.detection
    man = res.manifest
    disc = res.discovery

    if json_output:
        payload = {
            "dataset_root": str(resolved_ds),
            "images_found": len(disc.images),
            "xml_files_found": len(disc.xml_files),
            "json_files_found": len(disc.json_files),
            "txt_files_found": len(disc.txt_files),
            "layout_type": disc.layout_type,
            "nested_directories": len(disc.directories),
            "skipped_external_symlinks": disc.skipped_external_symlinks,
            "detection": det.model_dump(mode="json"),
            "manifest": man.model_dump(mode="json") if man else None,
            "ready_analyses": res.ready_analyses,
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    ann_count = len(disc.xml_files) + len(disc.json_files) + len(disc.txt_files)
    console.print(f"[bold]Dataset:[/bold] {resolved_ds}")
    console.print(f"Images found: {len(disc.images)}")
    console.print(
        f"Annotation files found: {ann_count} "
        f"(xml={len(disc.xml_files)}, json={len(disc.json_files)}, txt={len(disc.txt_files)})"
    )
    if man is not None:
        p = man.pairing
        console.print(f"Matched image/annotation pairs: {p.matched_pairs} (mode={p.pairing_mode})")
        console.print(f"Images without annotation: {p.images_without_annotation}")
        console.print(f"Annotations without image: {p.annotations_without_image}")
        console.print(f"Ambiguous pairs: {p.ambiguous_pairs}")
        console.print(f"Layout: {man.layout_type} | Nested directories: {len(man.nested_directories)} | Source groups: {len(man.source_groups)}")
        console.print(f"Train/val/test metadata: {man.split_status.value}")
        if man.split_warnings:
            for warn in man.split_warnings:
                console.print(f"[yellow]Split note:[/yellow] {warn}")
        if man.classes_detected:
            preview = ", ".join(man.classes_detected[:15])
            suffix = f" (+{len(man.classes_detected) - 15} more)" if len(man.classes_detected) > 15 else ""
            console.print(f"Classes preview ({len(man.classes_detected)}): {preview}{suffix}")
    else:
        console.print(f"Layout: {disc.layout_type} | Nested directories: {len(disc.directories)}")

    if disc.skipped_external_symlinks:
        console.print(
            f"[yellow]Skipped external symlinks ({len(disc.skipped_external_symlinks)}):[/yellow] "
            + ", ".join(disc.skipped_external_symlinks[:5])
        )

    console.print(
        f"Detected annotation schema: [bold]{det.selected_format or det.status}[/bold] "
        f"(status={det.status}, confidence={det.selected_confidence:.2f})"
    )
    if det.message:
        console.print(f"Details: {det.message}")

    if len(det.candidates) > 1:
        table = Table(title="Format Candidates")
        table.add_column("Format")
        table.add_column("Confidence", justify="right")
        table.add_column("Support")
        table.add_column("Reason")
        for cand in det.candidates:
            table.add_row(
                cand.format_name,
                f"{cand.confidence:.2f}",
                cand.support_level.value,
                cand.reason,
            )
        console.print(table)

    console.print(f"Ready analyses: {', '.join(res.ready_analyses)}")

    if (xml_sample or det.status == "requires_mapping") and det.xml_schema_summary:
        schema = det.xml_schema_summary
        console.print("\n[bold]Sanitized XML Structure Preview:[/bold]")
        console.print(schema.get("compact_tree_preview", ""))
        if schema.get("suggested_mapping_yaml"):
            console.print("\n[bold]Starter xml_mapping YAML:[/bold]")
            console.print(schema["suggested_mapping_yaml"])


@app.command()
def scan(
    dataset_root: Path = typer.Argument(..., exists=True, file_okay=False, help="Path to source dataset (read-only)."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Separate DIQ workspace path outside dataset_root."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional path to diqp.yaml."),
    fmt: str | None = typer.Option(None, "--format", "-f", help="Override format detection."),
    max_images: int | None = typer.Option(None, "--max-images", min=1, help="Limit scan to first N discovered images."),
    classes: list[str] | None = typer.Option(None, "--class", help="Filter objects to specific class name(s)."),
    split: str | None = typer.Option(None, "--split", help="Filter images to a specific split (requires existing splits)."),
    report: bool = typer.Option(False, "--report/--no-report", help="Also generate HTML report."),
    no_thumbnails: bool = typer.Option(False, "--no-thumbnails", help="Disable thumbnail generation."),
    no_debug_visuals: bool = typer.Option(False, "--no-debug-visuals", help="Disable annotated debug images under debug_visuals/."),
    fail_on_parse_error: bool = typer.Option(False, "--fail-on-parse-error", help="Abort if any critical parse error occurs."),
) -> None:
    """Parse dataset and run Module A structural validation only."""
    try:
        resolved_ds = dataset_root.resolve()
        resolved_ws, cfg = _load_or_build_config(resolved_ds, workspace, config, fmt)
        if no_thumbnails:
            cfg.privacy.store_thumbnails = False
        if no_debug_visuals:
            cfg.privacy.store_debug_visuals = False
        if fail_on_parse_error:
            cfg.input.fail_on_parse_error = True
        res = run_scan(
            resolved_ds,
            resolved_ws,
            cfg,
            max_images=max_images,
            classes=classes,
            split=split,
            generate_report=report,
        )
    except (WorkspaceSafetyError, FileNotFoundError, ValueError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except FormatSelectionError as exc:
        err_console.print(f"[red]Format error:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        err_console.print(f"[red]Scan failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    sev = res.summary["findings_summary"]["by_severity"]
    console.print(f"[green]Scan complete:[/green] run_id={res.run_id}")
    console.print(f"Workspace run directory: {res.run_dir}")
    console.print(
        f"Findings: total={res.summary['findings_summary']['total']} | "
        f"critical={sev['critical']}, high={sev['high']}, medium={sev['medium']}, low={sev['low']}, info={sev['info']}"
    )
    if res.report_path:
        console.print(f"HTML report: {res.report_path}")


def _apply_common_cli_overrides(
    cfg: DiqpConfig,
    *,
    no_thumbnails: bool = False,
    no_debug_visuals: bool = False,
    no_sha256: bool = False,
    no_embeddings: bool = False,
    device: str | None = None,
    embedding_model: str | None = None,
    batch_size: int | None = None,
    bbox_padding: float | None = None,
    metadata_csv: Path | None = None,
    conf_threshold: float | None = None,
    iou_threshold: float | None = None,
    lang: str = "vi",
    fail_on_parse_error: bool = False,
) -> None:
    if lang not in {"vi", "en"}:
        raise ValueError(f"Invalid --lang '{lang}'. Expected 'vi' or 'en'.")
    if no_thumbnails:
        cfg.privacy.store_thumbnails = False
    if no_debug_visuals:
        cfg.privacy.store_debug_visuals = False
    if no_sha256:
        cfg.analysis.compute_sha256 = False
    if no_embeddings:
        cfg.analysis.embeddings = False
        cfg.analysis.clustering = False
    if device is not None:
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"Invalid --device '{device}'. Expected auto | cpu | cuda.")
        cfg.compute.device = device  # type: ignore[assignment]
    if embedding_model is not None:
        cfg.compute.embedding_model = embedding_model
    if batch_size is not None:
        cfg.compute.batch_size = batch_size
    if bbox_padding is not None:
        cfg.analysis.embeddings_config.object_padding_ratio = bbox_padding
    if metadata_csv is not None:
        cfg.input.metadata_csv = metadata_csv.resolve()
    if conf_threshold is not None:
        cfg.analysis.model_audit_config.conf_threshold = conf_threshold
    if iou_threshold is not None:
        cfg.analysis.model_audit_config.iou_threshold = iou_threshold
    cfg.reporting.language = lang  # type: ignore[assignment]
    if fail_on_parse_error:
        cfg.input.fail_on_parse_error = True


def _print_run_summary(res: RunResult, title: str = "Analysis complete") -> None:
    totals = res.summary["statistics"]["totals"]
    sev = res.summary["findings_summary"]["by_severity"]
    tr = res.summary.get("training_readiness") or {}
    dbg = res.summary.get("debug_visuals") or {}
    console.print(f"[green]{title}:[/green] run_id={res.run_id} (mode={res.summary.get('analysis_mode', 'full')})")
    console.print(f"Workspace run directory: {res.run_dir}")
    console.print(
        f"Images: {totals['total_images']} (readable={totals['readable_images']}) | "
        f"Objects: {totals['total_objects']} | Classes: {totals['num_classes']} | "
        f"Split status: {res.summary['dataset_manifest']['split_status']}"
    )
    console.print(
        f"Findings: total={res.summary['findings_summary']['total']} | "
        f"critical={sev['critical']}, high={sev['high']}, medium={sev['medium']}, low={sev['low']}, info={sev['info']}"
    )
    if tr:
        console.print(
            f"Training readiness: [bold]{tr.get('quality_score_pct')}%[/bold] "
            f"(grade={tr.get('grade')}, verdict={tr.get('verdict')}, can_train={tr.get('can_train')})"
        )
    if dbg.get("total_images_rendered"):
        console.print(
            f"Debug visuals: {dbg['total_images_rendered']} annotated image(s) -> {dbg.get('root_dir')}"
        )
    if res.report_path:
        console.print(f"HTML report: [bold]{res.report_path}[/bold]")


@app.command()
def analyze(
    dataset_root: Path = typer.Argument(..., exists=True, file_okay=False, help="Path to source dataset (read-only)."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Separate DIQ workspace path outside dataset_root."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional path to diqp.yaml."),
    fmt: str | None = typer.Option(None, "--format", "-f", help="Override format detection."),
    mode: str = typer.Option("full", "--mode", help="Analysis depth: quick|fast (light) | standard|medium (balanced CPU) | full|detailed (all modules + embeddings)."),
    max_images: int | None = typer.Option(None, "--max-images", min=1, help="Limit analysis to first N discovered images."),
    classes: list[str] | None = typer.Option(None, "--class", help="Filter objects to specific class name(s)."),
    split: str | None = typer.Option(None, "--split", help="Filter images to a specific split (requires existing splits)."),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report generation."),
    no_thumbnails: bool = typer.Option(False, "--no-thumbnails", help="Disable thumbnail generation."),
    no_debug_visuals: bool = typer.Option(False, "--no-debug-visuals", help="Disable annotated debug images under debug_visuals/."),
    no_sha256: bool = typer.Option(False, "--no-sha256", help="Skip image SHA-256 hashing for speed."),
    no_embeddings: bool = typer.Option(False, "--no-embeddings", help="Skip visual embeddings & clustering (Modules D/E/F)."),
    device: str | None = typer.Option(None, "--device", help="Compute device: auto | cpu | cuda."),
    embedding_model: str | None = typer.Option(None, "--embedding-model", help="Encoder: auto | local_stats_v1 | dinov2_vits14 | dinov2_vitb14."),
    batch_size: int | None = typer.Option(None, "--batch-size", min=1, help="Embedding inference batch size."),
    bbox_padding: float | None = typer.Option(None, "--bbox-padding", min=0.0, max=0.5, help="Per-BBox crop padding ratio for Modules D/E/F (0.0=tight BBox, default=0.10)."),
    metadata_csv: Path | None = typer.Option(None, "--metadata-csv", exists=True, dir_okay=False, help="Optional CSV mapping relative_path/image_id to external metadata columns."),
    predictions: Path | None = typer.Option(None, "--predictions", exists=True, help="Optional COCO/DIQP JSON or YOLO prediction folder for Module L audit."),
    eval_summary: Path | None = typer.Option(None, "--eval-summary", exists=True, dir_okay=False, help="Optional existing evaluation summary JSON for Module P."),
    compare_eval: Path | None = typer.Option(None, "--compare-eval", exists=True, dir_okay=False, help="Optional second evaluation summary JSON for compatible delta comparison."),
    model_name: str | None = typer.Option(None, "--model-name", help="Optional model name override for Module L provenance."),
    model_version: str | None = typer.Option(None, "--model-version", help="Optional model version override for Module L provenance."),
    conf_threshold: float | None = typer.Option(None, "--conf-threshold", min=0.0, max=1.0, help="Confidence threshold for Module L model audit."),
    iou_threshold: float | None = typer.Option(None, "--iou-threshold", min=0.01, max=1.0, help="IoU threshold for Module L model audit."),
    with_split_report: bool = typer.Option(False, "--with-split-report", help="Also generate informational split diagnostics in run artifacts."),
    lang: str = typer.Option("vi", "--lang", help="HTML report language: vi (Vietnamese, default) | en (English)."),
    fail_on_parse_error: bool = typer.Option(False, "--fail-on-parse-error", help="Abort if any critical parse error occurs."),
) -> None:
    """Run 3-tier analysis (quick | standard | full) and generate HTML quality report."""
    try:
        norm_mode = normalize_analysis_mode(mode)
    except ValueError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    if lang not in {"vi", "en"}:
        err_console.print(f"[red]Invalid --lang '{lang}'. Expected 'vi' or 'en'.[/red]")
        raise typer.Exit(code=2)

    try:
        resolved_ds = dataset_root.resolve()
        resolved_ws, cfg = _load_or_build_config(resolved_ds, workspace, config, fmt)
        _apply_common_cli_overrides(
            cfg,
            no_thumbnails=no_thumbnails,
            no_debug_visuals=no_debug_visuals,
            no_sha256=no_sha256,
            no_embeddings=no_embeddings,
            device=device,
            embedding_model=embedding_model,
            batch_size=batch_size,
            bbox_padding=bbox_padding,
            metadata_csv=metadata_csv,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            lang=lang,
            fail_on_parse_error=fail_on_parse_error,
        )
        res = run_analyze(
            resolved_ds,
            resolved_ws,
            cfg,
            mode=norm_mode,
            max_images=max_images,
            classes=classes,
            split=split,
            generate_report=not no_report,
            include_split_report=with_split_report,
            predictions_path=predictions.resolve() if predictions is not None else None,
            eval_summary_path=eval_summary.resolve() if eval_summary is not None else None,
            compare_eval_path=compare_eval.resolve() if compare_eval is not None else None,
            model_name=model_name,
            model_version=model_version,
            report_lang=lang,
        )
    except (WorkspaceSafetyError, FileNotFoundError, ValueError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except FormatSelectionError as exc:
        err_console.print(f"[red]Format error:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        err_console.print(f"[red]Analysis failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_run_summary(res)


@app.command()
def report(
    dataset_root: Path | None = typer.Argument(None, help="Optional dataset path (only used to resolve default workspace if --workspace is omitted)."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="DIQ workspace path containing runs/."),
    run: str | None = typer.Option(None, "--run", help="Specific run_id to rebuild (defaults to latest run)."),
    lang: str = typer.Option("vi", "--lang", help="HTML report language: vi (Vietnamese, default) | en (English)."),
) -> None:
    """Regenerate report/index.html strictly from stored run artifacts."""
    if lang not in {"vi", "en"}:
        err_console.print(f"[red]Invalid --lang '{lang}'. Expected 'vi' or 'en'.[/red]")
        raise typer.Exit(code=2)
    try:
        if workspace is not None:
            resolved_ws = workspace.resolve()
        elif dataset_root is not None:
            resolved_ws = resolve_workspace(dataset_root.resolve(), None)
        else:
            raise ValueError("Provide --workspace or DATASET_ROOT so DIQP can locate the workspace.")
        out_path = run_report(resolved_ws, run_id=run, lang=lang)
    except Exception as exc:
        err_console.print(f"[red]Report generation failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]HTML report generated:[/green] [bold]{out_path}[/bold]")


@app.command("split-report")
def split_report(
    dataset_root: Path = typer.Argument(..., exists=True, file_okay=False, help="Path to source dataset (read-only)."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Optional DIQ workspace outside dataset_root."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional path to diqp.yaml."),
    fmt: str | None = typer.Option(None, "--format", "-f", help="Override format detection."),
    json_output: bool = typer.Option(False, "--json", help="Output split report as JSON."),
) -> None:
    """Summarize existing split metadata and potential duplicate/burst leakage (informational only)."""
    try:
        resolved_ds = dataset_root.resolve()
        resolved_ws, cfg = _load_or_build_config(resolved_ds, workspace, config, fmt)
        rep = run_split_report(resolved_ds, resolved_ws, cfg)
    except (WorkspaceSafetyError, FileNotFoundError, ValueError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except FormatSelectionError as exc:
        err_console.print(f"[red]Format error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    if json_output:
        typer.echo(json.dumps(rep, indent=2))
        return

    console.print(f"[bold]Split Status:[/bold] {rep['split_status']} | Total images: {rep['total_images']}")
    for warn in rep["warnings"]:
        console.print(f"[yellow]Note:[/yellow] {warn}")
    if rep["per_split"]:
        tbl = Table(title="Existing Split Summary")
        tbl.add_column("Split")
        tbl.add_column("Images", justify="right")
        tbl.add_column("Objects", justify="right")
        tbl.add_column("Source Groups")
        for row in rep["per_split"]:
            tbl.add_row(
                row["split"],
                f"{row['image_count']} ({row['image_pct']}%)",
                f"{row['object_count']} ({row['object_pct']}%)",
                ", ".join(f"{k}:{v}" for k, v in row["source_groups"].items()),
            )
        console.print(tbl)
    console.print(f"Cross-split leakage groups: {len(rep['leakage_groups'])}")


@app.command("plan-splits")
def plan_splits(
    dataset_root: Path = typer.Argument(..., exists=True, file_okay=False, help="Path to source dataset (read-only)."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Separate DIQ workspace outside dataset_root."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional path to diqp.yaml."),
    fmt: str | None = typer.Option(None, "--format", "-f", help="Override format detection."),
    strategy: str = typer.Option("group_stratified", "--strategy", help="random | stratified | group | group_stratified | chronological | source_holdout"),
    group_by: str | None = typer.Option(None, "--group-by", help="Grouping key: source_group | capture_group | xml_folder | relative_dir | camera_id"),
    group_csv: Path | None = typer.Option(None, "--group-csv", exists=True, dir_okay=False, help="Optional CSV mapping relative_path/image_id to group_id."),
    train_ratio: float = typer.Option(0.70, "--train", min=0.0, max=1.0, help="Target train ratio."),
    val_ratio: float = typer.Option(0.20, "--val", min=0.0, max=1.0, help="Target val ratio."),
    test_ratio: float = typer.Option(0.10, "--test", min=0.0, max=1.0, help="Target test ratio."),
    seed: int = typer.Option(42, "--seed", help="Deterministic random seed."),
    no_near_duplicates: bool = typer.Option(False, "--no-near-duplicates", help="Do not enforce near-duplicate grouping."),
    no_burst_groups: bool = typer.Option(False, "--no-burst-groups", help="Do not enforce burst sequence grouping."),
) -> None:
    """Simulate a group-aware split proposal in the DIQ workspace (NEVER modifies source data)."""
    try:
        resolved_ds = dataset_root.resolve()
        resolved_ws, cfg = _load_or_build_config(resolved_ds, workspace, config, fmt)
        proposal, json_path, csv_path = run_plan_splits(
            resolved_ds,
            resolved_ws,
            cfg,
            strategy=strategy,
            group_by=group_by,
            group_csv=group_csv,
            ratios={"train": train_ratio, "val": val_ratio, "test": test_ratio},
            seed=seed,
            include_near_duplicates=not no_near_duplicates,
            include_burst_groups=not no_burst_groups,
        )
    except (WorkspaceSafetyError, FileNotFoundError, ValueError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except FormatSelectionError as exc:
        err_console.print(f"[red]Format error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    console.print("[cyan]Suggested split simulation — NOT APPLIED (source dataset untouched).[/cyan]")
    console.print(f"Status: [bold]{proposal['status']}[/bold] | Strategy: {proposal['strategy']} | Seed: {proposal['seed']}")
    if proposal["status"] == "impossible_constraints":
        console.print(f"[yellow]Impossible constraints:[/yellow] {proposal.get('reason')}")
    else:
        console.print(
            f"Indivisible groups: {proposal['group_count']} | "
            f"Forbidden group crossings: {proposal['forbidden_group_crossings']}"
        )
        for sp, info in proposal["per_split_summary"].items():
            console.print(
                f"  - {sp}: {info['images']} images ({info['ratio_achieved'] * 100:.1f}%), "
                f"{info['objects']} objects, classes={info['class_counts']}"
            )
    for warn in proposal.get("warnings", []):
        console.print(f"[yellow]Warning:[/yellow] {warn}")
    console.print(f"Saved proposal JSON: {json_path}")
    console.print(f"Saved proposal CSV:  {csv_path}")


@app.command()
def review(
    dataset_root: Path | None = typer.Argument(None, help="Optional dataset path to resolve default workspace if --workspace is omitted."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="DIQ workspace path."),
    run: str | None = typer.Option(None, "--run", help="Initial run_id to open."),
    port: int = typer.Option(8765, "--port", min=1024, max=65535, help="Localhost port."),
) -> None:
    """Launch the localhost interactive human-review UI (read-only on source data)."""
    try:
        if workspace is not None:
            resolved_ws = workspace.resolve()
        elif dataset_root is not None:
            resolved_ws = resolve_workspace(dataset_root.resolve(), None)
        else:
            raise ValueError("Provide --workspace or DATASET_ROOT.")
    except Exception as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Starting local DIQP review UI:[/green] http://127.0.0.1:{port}")
    console.print("Press Ctrl+C to stop. Review decisions are saved only inside workspace/diqp.sqlite.")
    serve_review_app(resolved_ws, run_id=run, host="127.0.0.1", port=port)


@app.command("export-review")
def export_review(
    dataset_root: Path | None = typer.Argument(None, help="Optional dataset path to resolve default workspace if --workspace is omitted."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="DIQ workspace path."),
    run: str | None = typer.Option(None, "--run", help="Specific run_id (defaults to latest)."),
    decisions: list[str] | None = typer.Option(None, "--decision", help="Filter by review decision."),
    severities: list[str] | None = typer.Option(None, "--severity", help="Filter by severity."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Custom export directory outside dataset_root."),
) -> None:
    """Export findings and DIQ review notes to JSONL/CSV without altering source data."""
    try:
        if workspace is not None:
            resolved_ws = workspace.resolve()
        elif dataset_root is not None:
            resolved_ws = resolve_workspace(dataset_root.resolve(), None)
        else:
            raise ValueError("Provide --workspace or DATASET_ROOT.")
        if dataset_root is not None and output is not None:
            resolve_workspace(dataset_root.resolve(), output)
        outputs = run_export_review(
            resolved_ws,
            run_id=run,
            decisions_filter=decisions,
            severities_filter=severities,
            output_dir=output.resolve() if output is not None else None,
        )
    except Exception as exc:
        err_console.print(f"[red]Export failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print("[green]Exported read-only review package:[/green]")
    for k, p in outputs.items():
        console.print(f"  - {k}: {p}")


@app.command()
def compare(
    run_a: str = typer.Argument(..., help="Baseline run_id or path to run directory."),
    run_b: str = typer.Argument(..., help="Newer run_id or path to run directory."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="DIQ workspace path."),
    json_output: bool = typer.Option(False, "--json", help="Print comparison diff as JSON."),
) -> None:
    """Compare two immutable runs (Module O versioning & regression alerts)."""
    try:
        diff, json_p, html_p = run_compare(run_a, run_b, workspace)
    except Exception as exc:
        err_console.print(f"[red]Compare failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(diff, indent=2))
        return

    console.print(f"[bold]Compare:[/bold] {diff['run_a']['run_id']} -> {diff['run_b']['run_id']}")
    console.print(
        f"Images: {diff['images_diff']['count_a']} -> {diff['images_diff']['count_b']} "
        f"(+{len(diff['images_diff']['added'])} / -{len(diff['images_diff']['removed'])} / changed={len(diff['images_diff']['changed_content'])})"
    )
    console.print(f"Objects: {diff['objects_diff']['count_a']} -> {diff['objects_diff']['count_b']} ({diff['objects_diff']['delta']:+d})")
    console.print(f"Regression alerts: {len(diff['regression_alerts'])}")
    for al in diff["regression_alerts"]:
        console.print(f"  [yellow]- [{al['severity']}][/yellow] {al['message_en']}")
    if html_p is not None:
        console.print(f"Comparison JSON: {json_p}")
        console.print(f"Comparison HTML: {html_p}")


@app.command(name="audit-predictions")
def audit_predictions(
    dataset_root: Path = typer.Argument(..., exists=True, file_okay=False, help="Path to source dataset (read-only)."),
    predictions: Path = typer.Option(..., "--predictions", "-p", exists=True, help="Path to COCO/DIQP predictions JSON or YOLO prediction txt directory."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Separate DIQ workspace path outside dataset_root."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional path to diqp.yaml."),
    fmt: str | None = typer.Option(None, "--format", "-f", help="Override format detection."),
    eval_summary: Path | None = typer.Option(None, "--eval-summary", exists=True, dir_okay=False, help="Optional existing evaluation summary JSON (Module P)."),
    compare_eval: Path | None = typer.Option(None, "--compare-eval", exists=True, dir_okay=False, help="Optional baseline/candidate evaluation summary JSON for comparison."),
    model_name: str | None = typer.Option(None, "--model-name", help="Model name recorded in findings provenance."),
    model_version: str | None = typer.Option(None, "--model-version", help="Model version recorded in findings provenance."),
    conf_threshold: float | None = typer.Option(None, "--conf-threshold", min=0.0, max=1.0, help="Confidence threshold for prediction filtering."),
    iou_threshold: float | None = typer.Option(None, "--iou-threshold", min=0.01, max=1.0, help="IoU threshold for matching predictions to GT."),
    lang: str = typer.Option("vi", "--lang", help="HTML report language: vi (Vietnamese, default) | en (English)."),
    no_debug_visuals: bool = typer.Option(False, "--no-debug-visuals", help="Disable annotated debug images under debug_visuals/."),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report generation."),
) -> None:
    """Audit existing model predictions & evaluation summaries (Modules L, M, P)."""
    if lang not in {"vi", "en"}:
        err_console.print(f"[red]Invalid --lang '{lang}'. Expected 'vi' or 'en'.[/red]")
        raise typer.Exit(code=2)
    try:
        resolved_ds = dataset_root.resolve()
        resolved_ws, cfg = _load_or_build_config(resolved_ds, workspace, config, fmt)
        if no_debug_visuals:
            cfg.privacy.store_debug_visuals = False
        if conf_threshold is not None:
            cfg.analysis.model_audit_config.conf_threshold = conf_threshold
        if iou_threshold is not None:
            cfg.analysis.model_audit_config.iou_threshold = iou_threshold
        cfg.reporting.language = lang  # type: ignore[assignment]
        res = run_audit_predictions(
            resolved_ds,
            predictions.resolve(),
            resolved_ws,
            cfg,
            eval_summary_path=eval_summary.resolve() if eval_summary is not None else None,
            compare_eval_path=compare_eval.resolve() if compare_eval is not None else None,
            model_name=model_name,
            model_version=model_version,
            generate_report=not no_report,
            report_lang=lang,
        )
    except Exception as exc:
        err_console.print(f"[red]Prediction audit failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    ma = res.summary.get("model_audit") or {}
    cnts = ma.get("counts") or {}
    cleanlab = ma.get("cleanlab") or {}
    console.print(f"[green]Model audit complete:[/green] run_id={res.run_id}")
    console.print(
        f"Matched TP: {cnts.get('matched_tp', 0)} | "
        f"Missing obj (FN): {cnts.get('model_missing_object_candidate', 0)} | "
        f"Extra GT (FP): {cnts.get('model_extra_annotation_candidate', 0)} | "
        f"Wrong class: {cnts.get('model_wrong_class_candidate', 0)} | "
        f"Poor loc: {cnts.get('model_poor_localization_candidate', 0)} | "
        f"Dup pred: {cnts.get('model_duplicate_prediction_candidate', 0)}"
    )
    console.print(f"Cleanlab status: {cleanlab.get('status', 'not_run')}")
    ev = res.summary.get("evaluation_evidence")
    if ev and ev.get("comparison"):
        comp = ev["comparison"]
        console.print(
            f"Evaluation comparison compatible: {comp.get('compatible')} "
            + (f"({'; '.join(comp.get('incompatibility_reasons', []))})" if not comp.get("compatible") else "")
        )
    if res.report_path:
        console.print(f"HTML report: [bold]{res.report_path}[/bold]")


@app.command(name="select-unlabeled")
def select_unlabeled(
    unlabeled_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Path to unlabeled image folder (read-only)."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="DIQ workspace path outside unlabeled_dir."),
    budget: int = typer.Option(100, "--budget", "-k", min=1, help="Number of unlabeled images to select."),
    strategy: str = typer.Option("hybrid", "--strategy", help="Selection strategy: hybrid | diversity | novelty | uncertainty | coverage."),
    run: str | None = typer.Option(None, "--run", help="Optional baseline labeled run_id for novelty against labeled embeddings."),
    uncertainty_json: Path | None = typer.Option(None, "--uncertainty-json", exists=True, dir_okay=False, help="Optional JSON mapping image paths to [0,1] uncertainty scores."),
    source_priority: list[str] | None = typer.Option(None, "--source-priority", help="Repeatable GROUP=WEIGHT weight override (e.g. cam_night=1.5)."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional path to diqp.yaml."),
    embedding_model: str | None = typer.Option(None, "--embedding-model", help="Encoder: auto | local_stats_v1 | dinov2_vits14 | dinov2_vitb14."),
    device: str | None = typer.Option(None, "--device", help="Compute device: auto | cpu | cuda."),
    batch_size: int | None = typer.Option(None, "--batch-size", min=1, help="Embedding inference batch size."),
    json_output: bool = typer.Option(False, "--json", help="Print shortlist payload as JSON."),
) -> None:
    """Rank unlabeled images for active-learning annotation shortlist (Module N, read-only)."""
    if strategy not in {"hybrid", "diversity", "novelty", "uncertainty", "coverage"}:
        err_console.print(f"[red]Invalid --strategy '{strategy}'.[/red]")
        raise typer.Exit(code=2)
    try:
        resolved_unlabeled = unlabeled_dir.resolve()
        resolved_ws, cfg = _load_or_build_config(resolved_unlabeled, workspace, config, None)
        if embedding_model is not None:
            cfg.compute.embedding_model = embedding_model
        if device is not None:
            if device not in {"auto", "cpu", "cuda"}:
                raise ValueError(f"Invalid --device '{device}'. Expected auto | cpu | cuda.")
            cfg.compute.device = device  # type: ignore[assignment]
        if batch_size is not None:
            cfg.compute.batch_size = batch_size
        prio_map: dict[str, float] = {}
        for item in source_priority or []:
            if "=" not in item:
                raise ValueError(f"Invalid --source-priority '{item}'; expected GROUP=WEIGHT.")
            grp, w_str = item.split("=", 1)
            prio_map[grp.strip()] = float(w_str.strip())
        res = run_select_unlabeled(
            resolved_unlabeled,
            resolved_ws,
            cfg,
            budget=budget,
            strategy=strategy,
            run_id=run,
            uncertainty_path=uncertainty_json.resolve() if uncertainty_json is not None else None,
            source_priorities=prio_map or None,
        )
    except (WorkspaceSafetyError, FileNotFoundError, ValueError, RuntimeError) as exc:
        err_console.print(f"[red]Active-learning selection failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(res, indent=2))
        return

    console.print(
        f"[green]Active-learning shortlist ready:[/green] selected={res['selected_count']}/{res['pool_size']} "
        f"(strategy={res['strategy']}, encoder={res['encoder_id']})"
    )
    if res.get("novelty_note"):
        console.print(f"[yellow]Note:[/yellow] {res['novelty_note']}")
    console.print(f"Shortlist directory: {res['export_dir']}")
    console.print(f"Image list file: {res['files']['image_paths']}")


@app.command(name="quick-check")
def quick_check(
    dataset_root: Path = typer.Argument(..., exists=True, file_okay=False, help="Path to source dataset (read-only)."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Separate DIQ workspace path outside dataset_root."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional path to diqp.yaml."),
    fmt: str | None = typer.Option(None, "--format", "-f", help="Override format detection."),
    max_images: int | None = typer.Option(None, "--max-images", min=1, help="Limit analysis to first N discovered images."),
    no_debug_visuals: bool = typer.Option(False, "--no-debug-visuals", help="Disable annotated debug images under debug_visuals/."),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report generation."),
    lang: str = typer.Option("vi", "--lang", help="HTML report language: vi (Vietnamese, default) | en (English)."),
) -> None:
    """Level 1 (Fast): Structural check, statistics, exact SHA-256 duplicates, training readiness & HTML report."""
    try:
        resolved_ds = dataset_root.resolve()
        resolved_ws, cfg = _load_or_build_config(resolved_ds, workspace, config, fmt)
        _apply_common_cli_overrides(cfg, no_debug_visuals=no_debug_visuals, lang=lang)
        comb = run_combined_check(
            resolved_ds,
            resolved_ws,
            cfg,
            mode="quick",
            command_name="quick-check",
            auto_init=True,
            include_split_report=False,
            max_images=max_images,
            generate_report=not no_report,
            report_lang=lang,
        )
    except (WorkspaceSafetyError, FileNotFoundError, ValueError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except FormatSelectionError as exc:
        err_console.print(f"[red]Format error:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        err_console.print(f"[red]Quick check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_run_summary(comb.run_result, "Quick check complete")


@app.command(name="standard-check")
def standard_check(
    dataset_root: Path = typer.Argument(..., exists=True, file_okay=False, help="Path to source dataset (read-only)."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Separate DIQ workspace path outside dataset_root."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional path to diqp.yaml."),
    fmt: str | None = typer.Option(None, "--format", "-f", help="Override format detection."),
    max_images: int | None = typer.Option(None, "--max-images", min=1, help="Limit analysis to first N discovered images."),
    metadata_csv: Path | None = typer.Option(None, "--metadata-csv", exists=True, dir_okay=False, help="Optional CSV mapping relative_path/image_id to metadata."),
    with_split_report: bool = typer.Option(True, "--with-split-report/--no-split-report", help="Include informational split report."),
    no_debug_visuals: bool = typer.Option(False, "--no-debug-visuals", help="Disable annotated debug images under debug_visuals/."),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report generation."),
    lang: str = typer.Option("vi", "--lang", help="HTML report language: vi (Vietnamese, default) | en (English)."),
) -> None:
    """Level 2 (Standard/CPU-friendly): Structure, stats, duplicates/bursts, geometry, seg, coverage, domain/policy, hard examples (skips embeddings)."""
    try:
        resolved_ds = dataset_root.resolve()
        resolved_ws, cfg = _load_or_build_config(resolved_ds, workspace, config, fmt)
        _apply_common_cli_overrides(cfg, no_debug_visuals=no_debug_visuals, metadata_csv=metadata_csv, lang=lang)
        comb = run_combined_check(
            resolved_ds,
            resolved_ws,
            cfg,
            mode="standard",
            command_name="standard-check",
            auto_init=True,
            include_split_report=with_split_report,
            max_images=max_images,
            generate_report=not no_report,
            report_lang=lang,
        )
    except (WorkspaceSafetyError, FileNotFoundError, ValueError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except FormatSelectionError as exc:
        err_console.print(f"[red]Format error:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        err_console.print(f"[red]Standard check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_run_summary(comb.run_result, "Standard check complete")


@app.command(name="full-check")
def full_check(
    dataset_root: Path = typer.Argument(..., exists=True, file_okay=False, help="Path to source dataset (read-only)."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Separate DIQ workspace path outside dataset_root."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional path to diqp.yaml."),
    fmt: str | None = typer.Option(None, "--format", "-f", help="Override format detection."),
    max_images: int | None = typer.Option(None, "--max-images", min=1, help="Limit analysis to first N discovered images."),
    metadata_csv: Path | None = typer.Option(None, "--metadata-csv", exists=True, dir_okay=False, help="Optional CSV mapping relative_path/image_id to metadata."),
    predictions: Path | None = typer.Option(None, "--predictions", "-p", exists=True, help="Optional predictions JSON or YOLO txt folder (Module L)."),
    eval_summary: Path | None = typer.Option(None, "--eval-summary", exists=True, dir_okay=False, help="Optional evaluation summary JSON (Module P)."),
    compare_eval: Path | None = typer.Option(None, "--compare-eval", exists=True, dir_okay=False, help="Optional comparison evaluation JSON (Module P)."),
    device: str | None = typer.Option(None, "--device", help="Compute device: auto | cpu | cuda."),
    embedding_model: str | None = typer.Option(None, "--embedding-model", help="Encoder: auto | local_stats_v1 | dinov2_vits14 | dinov2_vitb14."),
    batch_size: int | None = typer.Option(None, "--batch-size", min=1, help="Embedding inference batch size."),
    bbox_padding: float | None = typer.Option(None, "--bbox-padding", min=0.0, max=0.5, help="Per-BBox crop padding ratio for Modules D/E/F (0.0=tight BBox, default=0.10)."),
    plan_splits: bool = typer.Option(False, "--plan-splits", help="Also simulate split proposal in workspace/splits/ (never modifies dataset)."),
    split_strategy: str = typer.Option("group_stratified", "--split-strategy", help="Split strategy if --plan-splits is enabled."),
    unlabeled_dir: Path | None = typer.Option(None, "--unlabeled-dir", exists=True, file_okay=False, help="Optional unlabeled image folder for Module N active-learning shortlist."),
    budget: int = typer.Option(100, "--budget", "-k", min=1, help="Active-learning shortlist budget if --unlabeled-dir is provided."),
    no_debug_visuals: bool = typer.Option(False, "--no-debug-visuals", help="Disable annotated debug images under debug_visuals/."),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report generation."),
    lang: str = typer.Option("vi", "--lang", help="HTML report language: vi (Vietnamese, default) | en (English)."),
) -> None:
    """Level 3 (Detailed Combined): Auto-init, full analysis (Modules A-K, M + optional L/P), split report, optional split simulation & active learning."""
    try:
        resolved_ds = dataset_root.resolve()
        resolved_ws, cfg = _load_or_build_config(resolved_ds, workspace, config, fmt)
        _apply_common_cli_overrides(
            cfg,
            no_debug_visuals=no_debug_visuals,
            device=device,
            embedding_model=embedding_model,
            batch_size=batch_size,
            bbox_padding=bbox_padding,
            metadata_csv=metadata_csv,
            lang=lang,
        )
        comb = run_combined_check(
            resolved_ds,
            resolved_ws,
            cfg,
            mode="full",
            command_name="full-check",
            auto_init=True,
            include_split_report=True,
            plan_splits=plan_splits,
            split_strategy=split_strategy,
            unlabeled_dir=unlabeled_dir.resolve() if unlabeled_dir is not None else None,
            unlabeled_budget=budget,
            max_images=max_images,
            generate_report=not no_report,
            predictions_path=predictions.resolve() if predictions is not None else None,
            eval_summary_path=eval_summary.resolve() if eval_summary is not None else None,
            compare_eval_path=compare_eval.resolve() if compare_eval is not None else None,
            report_lang=lang,
        )
    except (WorkspaceSafetyError, FileNotFoundError, ValueError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except FormatSelectionError as exc:
        err_console.print(f"[red]Format error:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        err_console.print(f"[red]Full check failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_run_summary(comb.run_result, "Full check complete")
    if comb.config_initialized:
        console.print(f"Initialized workspace config: {resolved_ws / 'diqp.yaml'}")
    if comb.split_proposal is not None:
        console.print(
            f"Split simulation ({comb.split_proposal['strategy']}): status={comb.split_proposal['status']} | JSON={comb.split_json_path}"
        )
    if comb.active_learning_result is not None:
        al = comb.active_learning_result
        console.print(
            f"Active-learning shortlist: selected={al['selected_count']}/{al['pool_size']} | list={al['files']['image_paths']}"
        )


if __name__ == "__main__":
    app()
