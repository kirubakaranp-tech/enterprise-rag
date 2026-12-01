import threading
from http.server import HTTPServer

import pytest
from openai import AsyncOpenAI
from ragas.llms import llm_factory

import llm
import pipeline
import ragas_eval
import rerank
import run_variants
import search_baselines
from config import check_config
from tests.test_ragas_eval import FakeEmbeddings, FakeJudge, fake_chat
from tests.test_rerank import FakeCrossEncoder
from validate_golden import load_golden

QUESTION_NUMBERS = [1, 2, 14, 24, 29]
calls = []


def counted_chat(messages, tools=None):
    calls.append(messages[-1]["content"])
    llm.usage["prompt_tokens"] += 100
    llm.usage["completion_tokens"] += 20
    return fake_chat(messages, tools)


@pytest.fixture
def counted_judge():
    server = HTTPServer(("127.0.0.1", 0), FakeJudge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = AsyncOpenAI(api_key="test", base_url=f"http://127.0.0.1:{server.server_port}/v1", max_retries=0)
    yield llm_factory("openai/gpt-oss-20b", client=ragas_eval.count_judge_tokens(client), max_tokens=4096)
    server.shutdown()


@pytest.fixture
def project(data, tmp_path, monkeypatch, counted_judge):
    golden = load_golden()
    calls.clear()
    monkeypatch.setattr(run_variants, "load_golden", lambda: [golden[number - 1] for number in QUESTION_NUMBERS])
    monkeypatch.setattr(search_baselines, "_index", None)
    monkeypatch.setattr(rerank, "_model", FakeCrossEncoder())
    monkeypatch.setattr(pipeline, "chat", counted_chat)
    monkeypatch.setattr(pipeline, "run_tool", lambda name, arguments: {"emp_id": "E001", "days_left": 13})
    monkeypatch.setattr(llm, "MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(ragas_eval, "JUDGE_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(ragas_eval, "make_judge", lambda: counted_judge)
    monkeypatch.setattr(ragas_eval, "HuggingFaceEmbeddings", lambda model: FakeEmbeddings())
    monkeypatch.setattr(run_variants, "VARIANTS_FOLDER", tmp_path / "variants")
    monkeypatch.setattr(run_variants, "REPORT_FILE", tmp_path / "variants_comparison.md")
    monkeypatch.setattr(run_variants, "CHART_FILE", tmp_path / "variants_chart.png")


def test_the_three_variants_are_valid_settings():
    for name in run_variants.VARIANTS:
        check_config(run_variants.settings_for(name))
    assert run_variants.settings_for("A")["use_bm25"] is False
    assert run_variants.settings_for("A")["chunk_size"] == 256
    assert run_variants.settings_for("C")["use_reranker"] is True


def test_only_the_variant_settings_change():
    a, b, c = (run_variants.settings_for(name) for name in "ABC")
    assert {key for key in b if b[key] != c[key]} == {"use_reranker"}
    for key in ("top_k", "candidates", "bm25_weight"):
        assert a[key] == b[key] == c[key]


def test_cost():
    tokens = {"prompt_tokens": 1_000_000, "completion_tokens": 100_000}
    assert run_variants.cost(tokens, "openai/gpt-oss-120b") == pytest.approx(0.21)
    assert run_variants.cost(tokens, "some-other-model") is None


def test_pick_best_prefers_the_faster_variant_on_a_tie():
    def summary(value, seconds):
        return {"metrics": {name: value for name in run_variants.METRIC_NAMES}, "median_seconds": seconds}

    assert run_variants.pick_best({"B": summary(0.80, 1.5), "C": summary(0.801, 2.0)}) == "B"
    assert run_variants.pick_best({"B": summary(0.80, 1.5), "C": summary(0.86, 2.0)}) == "C"


def test_all_three_variants(project):
    summaries = run_variants.main([])

    assert list(summaries) == ["A", "B", "C"]
    assert len(calls) == 3 * (len(QUESTION_NUMBERS) + 2)
    for summary in summaries.values():
        assert all(0 <= value <= 1 for value in summary["metrics"].values())
        assert summary["not_answerable"] == 2
        assert summary["answer_tokens"]["prompt_tokens"] > 0
        assert summary["judge_tokens"]["prompt_tokens"] > 0
        assert summary["answer_cost"] > 0
    report = run_variants.REPORT_FILE.read_text(encoding="utf-8")
    assert "| Variant | Settings | Faith | Relevancy | Ctx-Prec | Ctx-Recall |" in report
    assert sum(line.startswith(("| A |", "| B |", "| C |")) for line in report.splitlines()) == 6
    assert run_variants.CHART_FILE.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_daily_limit_stop_continues_later(project, monkeypatch):
    score_row = ragas_eval.score_row
    scored = []

    async def stop_on_the_second_question(metrics, row):
        if scored:
            raise ragas_eval.DailyLimitReached("tokens per day (TPD): Limit 200000")
        scored.append(row["question"])
        return await score_row(metrics, row)

    monkeypatch.setattr(ragas_eval, "score_row", stop_on_the_second_question)
    assert run_variants.main(["a"]) is None
    state = run_variants.load_state("A")
    assert len(state["answers"]) == len(QUESTION_NUMBERS)
    assert len(state["scores"]) == 1
    answered = len(calls)

    monkeypatch.setattr(ragas_eval, "score_row", score_row)
    summaries = run_variants.main(["A"])
    assert len(calls) == answered
    assert list(summaries) == ["A"]
    assert len(run_variants.load_state("A")["scores"]) == len(QUESTION_NUMBERS)


def test_unknown_variant(project, capsys):
    assert run_variants.main(["D"]) is None
    assert "Unknown variant(s): D" in capsys.readouterr().out
