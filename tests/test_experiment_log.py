import json

import pytest

from evaluation import failure_analysis, run_variants
from reporting import experiment_log
from tests.fakes import failure_rows, variant_state


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.setattr(run_variants, "VARIANTS_FOLDER", tmp_path / "variants")
    monkeypatch.setattr(failure_analysis, "DATA_FILE", tmp_path / "failure_analysis.json")
    monkeypatch.setattr(experiment_log, "LOG_FILE", tmp_path / "experiments.md")
    monkeypatch.setattr(experiment_log, "LOCK_FILE", tmp_path / "requirements-lock.txt")
    return tmp_path


def rows_of(text):
    return [line for line in text.splitlines() if line.startswith("| ") and line[2].isdigit()]


def test_the_saved_search_results_are_logged(log):
    experiments = experiment_log.main()
    assert len(experiments) == 7
    text = experiment_log.LOG_FILE.read_text(encoding="utf-8")
    rows = rows_of(text)
    assert len(rows) == 7
    assert "hit rate @3: BM25 6/10, vector 8/10" in rows[0]
    assert "at weight 0.5" in rows[1]
    assert "hit rate 8/10 -> 10/10, avg rank 2.0 -> 1.1" in rows[2]
    assert all("not run yet" in row for row in rows[3:])
    assert "`python -m evaluation.run_variants A`" in rows[3]


def test_variants_and_the_failure_fix_are_logged(log):
    for name in "ABC":
        run_variants.save_state(variant_state(name))
    failure_analysis.DATA_FILE.write_text(json.dumps({"variant": "C", "rows": failure_rows()}), encoding="utf-8")

    experiment_log.main()
    rows = rows_of(experiment_log.LOG_FILE.read_text(encoding="utf-8"))
    variant_a, variant_b, variant_c, fix = rows[3:]
    assert "Faith 0.70, Rel 0.80, Prec 0.60, Recall 0.70" in variant_a
    assert "The weakest metric was Prec (0.60)" in variant_a
    assert "vs A: average 0.70 -> 0.79 (+0.09)" in variant_b
    assert "not chosen (C is better)" in variant_b
    assert "chosen: highest average of the 4 metrics" in variant_c
    assert "the biggest change was Prec (+0.15)" in variant_c
    assert "variant C, 3 worst questions" in fix
    assert "retrieval (2) 0.45 -> 0.75; generation (1) 0.30 -> 0.50" in fix
    assert "The retrieval fix gave the larger gain (+0.30)" in fix
    assert "not run yet" not in "".join(rows)


def test_versions_data_hashes_and_lock_file(log, monkeypatch):
    monkeypatch.setattr(experiment_log, "package_version", lambda name: "9.9" if name != "torch" else None)
    monkeypatch.setattr(experiment_log, "git", lambda *arguments: "abc1234" if arguments[0] == "rev-parse" else "")
    experiment_log.main()
    text = experiment_log.LOG_FILE.read_text(encoding="utf-8")
    assert "| Code (git commit) | abc1234 |" in text
    assert "| ragas | 9.9 |" in text
    assert "| torch | not installed |" in text
    assert "| golden/golden_30.jsonl |" in text
    assert "| data/pdfs/employee_handbook.pdf |" in text
    lock = experiment_log.LOCK_FILE.read_text(encoding="utf-8").splitlines()
    assert "ragas==9.9" in lock
    assert not any(line.startswith("torch") for line in lock)


def test_uncommitted_code_is_marked(log, monkeypatch):
    monkeypatch.setattr(experiment_log, "git", lambda *arguments: "abc1234" if arguments[0] == "rev-parse" else " M llm.py")
    experiment_log.main()
    assert "abc1234 (with uncommitted code changes)" in experiment_log.LOG_FILE.read_text(encoding="utf-8")


def test_result_date_uses_git_or_the_file_date(tmp_path, monkeypatch):
    path = tmp_path / "result.md"
    path.write_text("x", encoding="utf-8")
    monkeypatch.setattr(experiment_log, "git", lambda *arguments: "")
    assert len(experiment_log.result_date(path)) == 10
    monkeypatch.setattr(experiment_log, "git", lambda *arguments: "2026-11-26")
    assert experiment_log.result_date(path) == "2026-11-26"


def test_the_lock_file_covers_every_requirement(tmp_path, monkeypatch):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("pandas\npsycopg[binary]\nragas==0.4.4\n\nreportlab\n", encoding="utf-8")
    monkeypatch.setattr(experiment_log, "REQUIREMENTS_FILE", requirements)
    assert experiment_log.required_packages() == [
        "pandas", "psycopg", "psycopg-binary", "ragas", "reportlab", "torch", "instructor", "huggingface-hub"]
