import json
import re

import pytest

from assistant import pipeline
from evaluation import ragas_eval
from ingestion.ingest import ingest_all
from search import rerank, search_baselines
from tests.fakes import FakeCrossEncoder, FakeEmbeddings, FakeJudge, fake_chat


@pytest.fixture
def project(data, tmp_path, monkeypatch):
    ingest_all(300)
    monkeypatch.setattr(search_baselines, "_index", None)
    monkeypatch.setattr(rerank, "_model", FakeCrossEncoder())
    monkeypatch.setattr(pipeline, "chat", fake_chat)
    monkeypatch.setattr(pipeline, "run_tool", lambda name, arguments: {"emp_id": "E001", "days_left": 13})
    monkeypatch.setattr(ragas_eval, "RUN_FILE", tmp_path / "ragas_run.jsonl")
    monkeypatch.setattr(ragas_eval, "RESULTS_FILE", tmp_path / "ragas_results.md")


def test_is_no_answer():
    assert ragas_eval.is_no_answer("I don't know.")
    assert ragas_eval.is_no_answer("I don’t know")
    assert not ragas_eval.is_no_answer("I don't know the exact date, but it is 2026.")


def test_run_pipeline_for_dataset_saves_the_four_fields(project):
    items = [
        {"question": "How many earned leave days does E001 have left?", "ground_truth": "13 days", "source": "x", "page": None},
        {"question": "How many days of earned leave per year?", "ground_truth": "18 days", "source": "y", "page": 3},
    ]
    rows = ragas_eval.run_pipeline_for_dataset(items, pipeline.load_config())
    saved = [json.loads(line) for line in ragas_eval.RUN_FILE.read_text(encoding="utf-8").splitlines()]
    assert saved == rows
    assert list(rows[0]) == ["question", "answer", "contexts", "ground_truth"]
    assert rows[0]["contexts"][-1].startswith("Result of get_leave_balance(E001):")
    assert len(rows[1]["contexts"]) == 3


def test_main_scores_with_the_four_metrics(project, judge):
    averages = ragas_eval.main(limit=5, llm=judge, embeddings=FakeEmbeddings())
    assert set(averages) == set(ragas_eval.METRICS)
    assert all(0 <= value <= 1 for value in averages.values())
    report = ragas_eval.RESULTS_FILE.read_text(encoding="utf-8")
    assert "faithfulness:" in report and "context_recall:" in report
    assert len([line for line in report.splitlines() if re.match(r"\| \d+ \|", line)]) == 5
    assert all(call["response_format"] == {"type": "json_object"} for call in FakeJudge.calls)


def test_not_answerable_questions_are_not_sent_to_the_judge(project, judge):
    rows = [{"question": "What is the company dress code?", "answer": "I don’t know.", "contexts": ["x"], "ground_truth": "I don't know"}]
    metrics = ragas_eval.make_metrics(judge, FakeEmbeddings())
    results = ragas_eval.asyncio.run(ragas_eval.score_rows(metrics, rows))
    assert results == [{"no_answer_expected": True, "said_i_dont_know": True}]
    assert FakeJudge.calls == []


def test_a_failing_metric_is_reported_not_crashing(project, judge, monkeypatch):
    async def broken(**kwargs):
        raise ValueError("bad JSON from the judge")

    metrics = ragas_eval.make_metrics(judge, FakeEmbeddings())
    monkeypatch.setattr(metrics["faithfulness"], "ascore", broken)
    row = {"question": "Leave?", "answer": "18 days.", "contexts": ["18 days of earned leave"], "ground_truth": "18 days"}
    scores = ragas_eval.asyncio.run(ragas_eval.score_row(metrics, row))
    assert scores["faithfulness"] is None
    assert scores["context_recall"] is not None
