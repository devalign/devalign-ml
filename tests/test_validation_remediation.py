"""Unit tests for Phase 4A validation determinism, macro-F1, and Voyage sensitivity checks."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from validation.alignment import Cluster, Skill, weighted_jaccard_full
from validation.benchmark_cv_extraction import (
    evaluate_extraction_metrics,
    evaluate_similarity_threshold_sensitivity,
)


def _load_scan_compute_metrics():
    """Load pure compute_metrics helpers without triggering sibling devalign-api imports."""
    src_path = Path(__file__).resolve().parents[1] / "validation" / "benchmark_catalog_scan.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    wanted = {"_evaluate_single_cv", "compute_metrics"}
    mod_ast = ast.Module(
        body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted],
        type_ignores=[],
    )
    ns: dict[str, Any] = {"Any": Any}
    exec(compile(mod_ast, str(src_path), "exec"), ns)
    return ns["compute_metrics"]


def test_weighted_jaccard_is_deterministic_across_hash_seeds() -> None:
    """Identical priority scores must break ties identically across PYTHONHASHSEED values."""
    script = (
        "import json; "
        "from validation.alignment import Cluster, Skill, weighted_jaccard_full; "
        "u = [Skill(name='HTML', weight=1.0)]; "
        "c = [Cluster(name='Role A', centroid_skills=["
        "Skill(name='PostgreSQL', weight=2.0, frequency=0.08), "
        "Skill(name='PHP (Scripting Language)', weight=2.0, frequency=0.08), "
        "Skill(name='Redis', weight=2.0, frequency=0.08), "
        "Skill(name='Docker', weight=2.0, frequency=0.08)"
        "])]; "
        "res = weighted_jaccard_full(u, c)[0]; "
        "print(json.dumps(res.skill_gaps))"
    )
    root = str(Path(__file__).resolve().parents[1])
    outputs = []
    for seed in ("1", "42", "999", "2026"):
        env = {"PYTHONHASHSEED": seed, "PATH": ""}
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(proc.stdout.strip())
    assert len(set(outputs)) == 1


def test_weighted_jaccard_ties_break_cluster_and_gap_deterministically() -> None:
    user = [Skill(name="Python", weight=1.0)]
    c1 = Cluster(
        name="Backend B",
        centroid_skills=[Skill(name="Zeta", weight=1.0, frequency=0.5), Skill(name="Alpha", weight=1.0, frequency=0.5)],
    )
    c2 = Cluster(
        name="Backend A",
        centroid_skills=[Skill(name="Alpha", weight=1.0, frequency=0.5), Skill(name="Zeta", weight=1.0, frequency=0.5)],
    )
    res = weighted_jaccard_full(user, [c1, c2])
    assert [r.cluster_name for r in res] == ["Backend A", "Backend B"]
    assert [g[0] for g in res[0].skill_gaps] == ["Zeta", "Alpha"]


def test_macro_f1_is_arithmetic_mean_of_per_cv_f1_scores() -> None:
    """Macro-F1 must average per-CV F1 rather than recomputing harmonic mean of macro-P/R."""
    dataset = [
        {"id": "cv-1", "role": "R1", "seniority": "mid", "ground_truth_skills": ["A", "B"]},
        {"id": "cv-2", "role": "R2", "seniority": "mid", "ground_truth_skills": ["C", "D"]},
    ]
    # CV-1: P=1.0, R=0.5 -> F1 = 0.6667; CV-2: P=0.5, R=1.0 -> F1 = 0.6667
    # Harmonic mean of macro P=0.75, R=0.75 would wrongly give 0.7500 instead of 0.6667.
    extracted = {"cv-1": ["A"], "cv-2": ["C", "D", "X", "Y"]}

    compute_scan_metrics = _load_scan_compute_metrics()
    cv_metrics = evaluate_extraction_metrics(dataset, extracted)
    scan_metrics = compute_scan_metrics(dataset, extracted, lambda s: s.strip().lower())

    assert cv_metrics["macro_metrics"]["f1_score"] == pytest.approx(0.6667, abs=1e-4)
    assert scan_metrics["macro_metrics"]["f1_score"] == pytest.approx(0.6667, abs=1e-4)


def test_threshold_sensitivity_raises_without_voyage_key_when_embeddings_missing(tmp_path: Path) -> None:
    missing_cache = tmp_path / "empty_skills.json"
    missing_cache.write_text("[]", encoding="utf-8")

    with patch.dict("os.environ", {"VOYAGE_API_KEY": ""}, clear=False):
        with pytest.raises(RuntimeError, match="VOYAGE_API_KEY"):
            evaluate_similarity_threshold_sensitivity(skills_cache_path=str(missing_cache))


def test_threshold_sensitivity_uses_voyage_helper_for_missing_entries(tmp_path: Path) -> None:
    empty_cache = tmp_path / "empty_skills.json"
    empty_cache.write_text(json.dumps([]), encoding="utf-8")

    def fake_fetch(texts: list[str], api_key: str | None = None, model: str = "voyage-4-lite") -> dict[str, np.ndarray]:
        pos_vec = np.array([1.0, 0.0], dtype=np.float32)
        neg_vec = np.array([0.0, 1.0], dtype=np.float32)
        # Map soft-skill/negative mentions orthogonally, all others aligned
        neg_terms = {
            "leadership and communication",
            "software engineering management",
            "problem solving",
            "team collaboration",
            "project planning",
            "strategic thinking",
            "critical decision making",
            "emotional intelligence",
            "customer empathy",
            "public speaking",
        }
        return {
            t.lower(): (neg_vec if t.lower() in neg_terms else pos_vec)
            for t in texts
        }

    with (
        patch("validation.benchmark_cv_extraction.RESULTS_DIR", str(tmp_path)),
        patch("validation.benchmark_cv_extraction.fetch_voyage_embeddings", side_effect=fake_fetch),
    ):
        rows = evaluate_similarity_threshold_sensitivity(skills_cache_path=str(empty_cache))

    row_088 = next(r for r in rows if abs(r["threshold"] - 0.89) < 0.02)
    assert row_088["true_positives"] == 20
    assert row_088["true_negatives"] == 10
    assert row_088["false_positives"] == 0
    assert row_088["false_negatives"] == 0
