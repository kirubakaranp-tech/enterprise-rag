from types import SimpleNamespace

import pytest

from assistant import pipeline
from assistant.config import check_config, describe, load_config
from evaluation import compare_pipeline
from ingestion import registry
from ingestion.ingest import ingest_all
from search import rerank, retrieval, search_baselines
from tests.fakes import FakeCrossEncoder

CONFIG = {
    "use_bm25": True,
    "use_vector": True,
    "use_reranker": False,
    "top_k": 3,
    "candidates": 20,
    "bm25_weight": 0.5,
    "chunk_size": 300,
}


def settings(**changes):
    return dict(CONFIG, **changes)


def fake_chat(messages, tools=None):
    return SimpleNamespace(content="Earned leave can be carried forward up to 30 days.", tool_calls=None)


@pytest.fixture
def index(data, monkeypatch):
    ingest_all(300)
    monkeypatch.setattr(search_baselines, "_index", None)
    monkeypatch.setattr(rerank, "_model", FakeCrossEncoder())
    monkeypatch.setattr(pipeline, "chat", fake_chat)


def test_the_project_config_file_is_valid():
    config = load_config()
    assert config["use_bm25"] or config["use_vector"]


def test_load_config_from_a_yaml_file(tmp_path):
    path = tmp_path / "config.yaml"
    lines = [f"{name}: {str(value).lower()}" for name, value in settings(top_k=5).items()]
    path.write_text("\n".join(lines), encoding="utf-8")
    assert load_config(path)["top_k"] == 5


def test_missing_config_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nothing.yaml")


@pytest.mark.parametrize(
    "bad",
    [
        settings(use_bm25=False, use_vector=False),
        settings(use_reranker="yes"),
        settings(top_k=0),
        settings(top_k=True),
        settings(candidates=2),
        settings(bm25_weight=1.5),
        settings(chunk_size=50),
        settings(colour="blue"),
        {"use_bm25": True},
    ],
)
def test_bad_configs_are_rejected(bad):
    with pytest.raises(ValueError):
        check_config(bad)


def test_describe():
    assert describe(CONFIG) == "BM25 + vector | reranker off | top_k 3 | chunk_size 300"
    assert describe(settings(use_bm25=False, use_reranker=True)) == "vector | reranker on | top_k 3 | chunk_size 300"


def test_bm25_only_and_vector_only(index):
    question = "What is policy HR-204 about?"
    assert retrieval.retrieve(question, settings(use_vector=False)) == search_baselines.bm25_search(question, 3)
    assert retrieval.retrieve(question, settings(use_bm25=False)) == search_baselines.vector_search(question, 3)


@pytest.mark.parametrize("use_reranker", [False, True])
@pytest.mark.parametrize("top_k", [1, 3, 5])
def test_retrieve_returns_top_k(index, use_reranker, top_k):
    results = retrieval.retrieve("Do company laptops use BitLocker?", settings(use_reranker=use_reranker, top_k=top_k))
    assert len(results) == top_k


def test_the_reranker_only_runs_when_turned_on(index, monkeypatch):
    calls = []
    monkeypatch.setattr(retrieval, "rerank", lambda question, chunks, k: calls.append(len(chunks)) or chunks[:k])
    retrieval.retrieve("BitLocker", settings(use_reranker=False))
    assert calls == []
    retrieval.retrieve("BitLocker", settings(use_reranker=True))
    assert calls == [20]


def test_answer_question(index):
    result = pipeline.answer_question("Can I keep my unused vacation days?", settings())
    assert result["answer"] == "Earned leave can be carried forward up to 30 days."
    assert len(result["chunks"]) == 3
    assert result["sources"]
    assert len(result["sources"]) == len(set(result["sources"]))


def test_changing_chunk_size_reindexes_the_pdfs(data):
    ingest_all(300)
    _, skipped = ingest_all(300)
    assert skipped == 6
    summary, skipped = ingest_all(150)
    assert skipped == 0
    assert summary["PDF"]["files"] == 4
    assert all(entry["chunk_size"] == 150 for entry in registry.load_registry().values())


def test_compare_pipeline_writes_ten_rows(index, tmp_path, monkeypatch):
    monkeypatch.setattr(compare_pipeline, "load_config", lambda: settings(use_reranker=True))
    monkeypatch.setattr(compare_pipeline, "RESULTS_FILE", tmp_path / "pipeline_comparison.md")
    compare_pipeline.main()
    report = (tmp_path / "pipeline_comparison.md").read_text(encoding="utf-8")
    rows = [line for line in report.splitlines() if line.startswith("| ") and not line.startswith("| #")]
    assert len(rows) == 10
    assert sum(" | off | " in row for row in rows) == 5
    assert sum(" | on | " in row for row in rows) == 5
    assert all(row.endswith("| ? |") for row in rows)
