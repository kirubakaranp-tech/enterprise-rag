import json
import re

import pymupdf
import pytest

from assistant import llm
from evaluation import failure_analysis, run_variants
from reporting import client_report
from tests.fakes import failure_rows, variant_state


@pytest.fixture
def report(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(run_variants, "VARIANTS_FOLDER", tmp_path / "variants")
    monkeypatch.setattr(failure_analysis, "DATA_FILE", tmp_path / "failure_analysis.json")
    monkeypatch.setattr(client_report, "REPORT_FILE", tmp_path / "client_report.pdf")
    monkeypatch.setattr(client_report, "CHART_FILE", tmp_path / "client_chart.png")
    monkeypatch.setattr(client_report, "NOTES_FILE", tmp_path / "notes.md")
    return tmp_path


def save_variants():
    for name in "ABC":
        state = variant_state(name)
        for row in state["answers"]:
            row["prompt_tokens"], row["completion_tokens"] = 1500, 400
        run_variants.save_state(state)


def pdf_text():
    with pymupdf.open(client_report.REPORT_FILE) as document:
        return document.page_count, " ".join(" ".join(page.get_text().split()) for page in document)


def test_plain_words():
    assert client_report.out_of_ten(0.89) == "about 9 out of 10"
    assert client_report.out_of_ten(0.74) == "about 7 out of 10"
    assert client_report.money_text(0.004) == "less than $0.01"
    assert client_report.money_text(0.47) == "about $0.47"


def test_the_answer_to_trust_follows_the_score():
    assert client_report.trust_opening(0.9).startswith("Mostly")
    assert client_report.trust_opening(0.75).startswith("Partly")
    assert client_report.trust_opening(0.5).startswith("Not on its own yet")
    assert "pilot with the HR team" in client_report.recommendation(0.85)
    assert "more improvement" in client_report.recommendation(0.6)


def test_no_results_yet(report, capsys):
    assert client_report.main() is None
    assert "Run python -m evaluation.run_variants first" in capsys.readouterr().out
    assert not client_report.REPORT_FILE.exists()


def test_a_two_page_report_with_everything_asked_for(report):
    save_variants()
    failure_analysis.DATA_FILE.write_text(json.dumps({"variant": "C", "rows": failure_rows()}), encoding="utf-8")

    facts = client_report.main()

    assert facts["best"] == "C"
    pages, text = pdf_text()
    assert pages == 2
    for heading in ("Summary", "What we measured, in plain words", "Retrieval precision in simple words",
                    "Recommended configuration", "Can we trust it?", "What if it is wrong?",
                    "Known limitations", "Next steps"):
        assert heading in text
    assert "about 9 out of 10 answers are fully supported by company documents" in text
    assert "set-up A: 0.60" in text and "set-up B: 0.70" in text and "set-up C: 0.85" in text
    assert "the double check raised it to 10 of 10" in text
    assert "about $0.47 per 1,000 questions" in text
    assert "raised the 3 weakest test answers from an average of 0.40 to 0.67" in text
    assert client_report.CHART_FILE.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    notes = client_report.NOTES_FILE.read_text(encoding="utf-8")
    assert "**Can we trust it?**" in notes and "**What if it is wrong?**" in notes
    assert len(re.findall(r"^\| \d:\d\d - \d:\d\d \|", notes, re.MULTILINE)) == 6


def test_without_the_failure_analysis(report):
    save_variants()
    client_report.main()
    pages, text = pdf_text()
    assert pages == 2
    assert "We have a method to find and fix weak answers" in text
