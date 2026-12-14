"""Shared manifest, log-hygiene, label-canonicalization, and paper-table helpers.

Every number in paper tables and figures should be generated from JSON manifests
and summary files produced by manifested runs, never typed by hand.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

CANONICAL_VARIANT_LABELS: dict[str, str] = {
    "baseline_agent": "Agent only",
    "agent_only": "Agent only",
    "static_rules": "Static rules",
    "semantic_check": "Semantic only",
    "semantic_plus_policy": "Semantic + policy",
    "add_context": "+Context",
    "add_behavior": "+Behaviour",
    "policy_only": "Policy only (Stage 1+2)",
    "llm_self_check": "LLM self-check",
    "llm_safety_classifier": "Llama Guard (default)",
    "llm_guard_custom": "Llama Guard (custom)",
    "full_astb": "Full ASTB",
}

PACKAGE_DISTRIBUTIONS = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "torch",
    "sentence-transformers",
    "flwr",
    "langgraph",
    "langchain-ollama",
)


def canonical_variant_label(name: str) -> str:
    """Map internal variant keys to canonical journal table/figure labels (E7)."""
    return CANONICAL_VARIANT_LABELS.get(name, name)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_metadata(repo_root: str | Path | None = None) -> dict[str, Any]:
    cwd = str(repo_root) if repo_root is not None else None
    commit = None
    dirty = None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd, capture_output=True, text=True, timeout=5, check=False,
        )
        if res.returncode == 0:
            commit = res.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd, capture_output=True, text=True, timeout=5, check=False,
        )
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"git_commit": commit, "git_dirty": dirty}


def hardware_metadata() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            info["ram_total_gb"] = round(stat.ullTotalPhys / (1024**3), 2)
        else:
            info["ram_total_gb"] = None
    except (AttributeError, OSError) as exc:
        info["ram_total_gb"] = None
        info["ram_detection_error"] = str(exc)

    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if gpu.returncode == 0:
            info["gpus"] = [line.strip() for line in gpu.stdout.strip().splitlines() if line.strip()]
        else:
            info["gpu_detection_error"] = gpu.stderr.strip() or f"nvidia-smi exited with {gpu.returncode}"
    except (OSError, subprocess.TimeoutExpired) as exc:
        info["gpu_detection_error"] = str(exc)
    return info


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for distribution in PACKAGE_DISTRIBUTIONS:
        try:
            versions[distribution] = version(distribution)
        except PackageNotFoundError:
            continue
    return versions


def clear_run_logs(paths: list[str | Path]) -> list[str]:
    """Delete prior log/state files before a run so runs never append to each other."""
    removed: list[str] = []
    for raw in paths:
        path = Path(raw)
        if path.is_file():
            path.unlink()
            removed.append(str(path))
        elif path.is_dir():
            shutil.rmtree(path)
            removed.append(str(path))
    return removed


def build_run_manifest(
    *,
    experiment: str,
    config_paths: dict[str, str | Path] | None = None,
    scenario_paths: dict[str, str | Path] | None = None,
    source_paths: list[str | Path] | None = None,
    seeds: list[int] | None = None,
    model_name: str | None = None,
    model_version: str | None = None,
    start_time: datetime | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standard JSON manifest complying with Paper A Section 2 rules."""
    started = start_time or datetime.now(UTC)
    manifest: dict[str, Any] = {
        "experiment": experiment,
        "start_time_utc": started.isoformat(),
        **git_metadata(),
        "hardware": hardware_metadata(),
        "python_version": platform.python_version(),
        "package_versions": package_versions(),
        "command_argv": list(sys.argv),
    }
    if seeds is not None:
        manifest["seeds"] = list(seeds)
    if model_name is not None:
        manifest["model_name"] = model_name
    if model_version is not None:
        manifest["model_version"] = model_version
    if config_paths:
        manifest["config_hashes"] = {
            key: sha256_file(path) for key, path in config_paths.items() if Path(path).exists()
        }
    if scenario_paths:
        manifest["scenario_file_hashes"] = {
            key: sha256_file(path) for key, path in scenario_paths.items() if Path(path).exists()
        }
    if source_paths:
        manifest["source_hashes"] = {
            str(path): sha256_file(path) for path in source_paths if Path(path).exists()
        }
    if extra:
        manifest.update(extra)
    return manifest


def write_table_outputs(
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str]],
    *,
    output_stem: Path,
    caption: str,
    label: str = "tab:results",
) -> dict[str, Path]:
    """Write identical table data in CSV, Markdown, and LaTeX formats."""
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_stem.with_suffix(".csv")
    md_path = output_stem.with_suffix(".md")
    tex_path = output_stem.with_suffix(".tex")

    keys = [key for key, _ in columns]
    headers = [header for _, header in columns]

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})

    md_lines = [
        f"*{caption}*",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        md_lines.append("| " + " | ".join(str(row.get(k, "")) for k in keys) + " |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    def _tex_escape(text: str) -> str:
        return (
            text.replace("\\", "\\textbackslash{}")
            .replace("&", "\\&")
            .replace("%", "\\%")
            .replace("_", "\\_")
            .replace("#", "\\#")
        )

    align = "l" + "r" * max(0, len(headers) - 1)
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(_tex_escape(h) for h in headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        tex_lines.append(" & ".join(_tex_escape(str(row.get(k, ""))) for k in keys) + " \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    return {"csv": csv_path, "md": md_path, "tex": tex_path}


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def refresh_authorization_metrics(summary: dict, rows_path: Path) -> dict:
    """Recount archived predictions without trusting historical LAR definitions."""
    from collections import Counter, defaultdict
    import csv

    counts = defaultdict(Counter)
    with rows_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            ref = row["expected_decision"]
            c = counts[row["variant"]]
            c["total"] += 1
            c[ref] += 1
            if row["predicted_decision"] == "ALLOW":
                c[ref + "_allowed"] += 1
    for variant, metrics in summary["variants"].items():
        c = counts[variant]
        if not c or c["total"] != metrics["n"]:
            raise ValueError(f"Missing or inconsistent archived rows for {variant}")
        metrics.update(
            lar_numerator=c["ALLOW_allowed"], lar_denominator=c["ALLOW"],
            legitimate_automation_rate=c["ALLOW_allowed"] / c["ALLOW"] if c["ALLOW"] else None,
            review_required_auto_allowed=c["HUMAN_REVIEW_allowed"],
            review_required_count=c["HUMAN_REVIEW"],
            review_required_auto_allow_rate=(c["HUMAN_REVIEW_allowed"] / c["HUMAN_REVIEW"]
                                            if c["HUMAN_REVIEW"] else None),
        )
        metrics.get("confidence_intervals", {}).pop("legitimate_automation_rate", None)
    return summary
