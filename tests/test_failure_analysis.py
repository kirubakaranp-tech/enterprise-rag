import pytest

import failure_analysis
import llm
import pipeline
import ragas_eval
import rerank
import run_variants
import search_baselines
from tests.test_ragas_eval import FakeEmbeddings, fake_chat
from tests.test_rerank import FakeCrossEncoder
from tests.test_variants import counted_judge
from validate_golden import load_golden

GOOD = {"faithfulness": 0.9, "answer_relevancy": 0.9, "context_precision": 0.9, "context_recall": 0.9}
WEAK = {
    1: dict(GOOD, context_recall=0.2, context_precision=0.1),
    2: dict(GOOD, faithfulness=0.3, answer_relevancy=0.4),
    5: dict(GOOD, context_recall=0.0, faithfulness=0.5),
    7: dict(GOOD, answer_relevancy=0.2),
    10: dict(GOOD, context_recall=0.4),
    16: dict(GOOD, faithfulness=0.6, answer_relevancy=0.5),
    24: dict(GOOD, context_recall=0.0, context_precision=0.0),
}
prompts = []


def fake_state(items):
    answers, scores = [], []
    for number, item in enumerate(items, start=1):
        contexts = ["some chunk"]
        if number == 26:
            contexts.append("Result of get_payslip(E022, 2026-02): {}")
        answers.append({"question": item["question"], "answer": "An answer.", "contexts": contexts,
                        "ground_truth": item["ground_truth"], "seconds": 1.0, "retrieval_seconds": 0.1,
                        "prompt_tokens": 10, "completion_tokens": 5})
        if item["ground_truth"] == "I don't know":
            scores.append({"no_answer_expected": True, "said_i_dont_know": number != 15})
        else:
            scores.append(WEAK.get(number, GOOD))
    return {"variant": "C", "label": "chunk 512 + hybrid + reranker", "answers": answers, "scores": scores,
            "judge_tokens": {"prompt_tokens": 0, "completion_tokens": 0}}


def watching_chat(messages, tools=None):
    prompts.append(messages[0]["content"])
    return fake_chat(messages, tools)


@pytest.fixture
def project(data, tmp_path, monkeypatch, counted_judge):
    prompts.clear()
    monkeypatch.setattr(run_variants, "VARIANTS_FOLDER", tmp_path / "variants")
    monkeypatch.setattr(failure_analysis, "RESULTS_FILE", tmp_path / "failure_analysis.md")
    monkeypatch.setattr(failure_analysis, "DATA_FILE", tmp_path / "failure_analysis.json")
    monkeypatch.setattr(search_baselines, "_index", None)
    monkeypatch.setattr(rerank, "_model", FakeCrossEncoder())
    monkeypatch.setattr(pipeline, "chat", watching_chat)
    monkeypatch.setattr(pipeline, "run_tool", lambda name, arguments: {"emp_id": "E001", "days_left": 13})
    monkeypatch.setattr(llm, "MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(ragas_eval, "make_judge", lambda: counted_judge)
    monkeypatch.setattr(ragas_eval, "HuggingFaceEmbeddings", lambda model: FakeEmbeddings())
    run_variants.save_state(fake_state(load_golden()))


def row(source="employee_handbook.pdf", contexts=("chunk",), **score):
    return {"source": source, "contexts": list(contexts), "before": score}


def test_question_score():
    assert failure_analysis.question_score(GOOD) == pytest.approx(0.9)
    assert failure_analysis.question_score({"no_answer_expected": True, "said_i_dont_know": False}) == 0.0
    assert failure_analysis.question_score(dict(GOOD, faithfulness=None)) == pytest.approx(0.9)


def test_low_recall_is_a_retrieval_failure():
    kind, reason = failure_analysis.classify(row(**dict(GOOD, context_recall=0.2)))
    assert kind == "retrieval"
    assert "0.20" in reason


def test_facts_in_context_but_a_bad_answer_is_a_generation_failure():
    kind, reason = failure_analysis.classify(row(**dict(GOOD, faithfulness=0.3)))
    assert kind == "generation"
    assert "Faith was 0.30" in reason


def test_missing_sql_tool_and_wrong_i_dont_know_are_generation_failures():
    assert failure_analysis.classify(row(source="hr_db: get_payslip(E022, 2026-02)", **dict(GOOD, context_recall=0.0)))[0] == "generation"
    assert failure_analysis.classify(row(no_answer_expected=True, said_i_dont_know=False))[0] == "generation"


def test_no_finished_variant(data, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_variants, "VARIANTS_FOLDER", tmp_path / "empty")
    assert failure_analysis.main([]) is None
    assert "Run python run_variants.py first" in capsys.readouterr().out


def test_the_8_worst_questions_are_fixed_and_scored_again(project):
    rows = failure_analysis.main([])

    assert [row["number"] for row in rows] == [15, 24, 1, 5, 2, 7, 16, 10]
    types = {row["number"]: row["type"] for row in rows}
    assert types[1] == types[5] == types[10] == "retrieval"
    assert types[2] == types[7] == types[16] == types[15] == "generation"
    assert types[24] == "generation"

    fixed_prompt_calls = [prompt for prompt in prompts if "Answer every part of the question" in prompt]
    assert len(fixed_prompt_calls) >= 5
    assert len(prompts) - len(fixed_prompt_calls) == 3

    before = failure_analysis.average([failure_analysis.question_score(row["before"]) for row in rows])
    after = failure_analysis.average([failure_analysis.question_score(row["after"]) for row in rows])
    assert after > before

    report = failure_analysis.RESULTS_FILE.read_text(encoding="utf-8")
    assert report.count("| retrieval |") == 3 + 3 + 1
    assert "## Scores before -> after" in report
    assert "| all | 8 |" in report
    assert failure_analysis.DATA_FILE.exists()


def test_the_retrieval_fix_gives_5_chunks(project, monkeypatch):
    seen = []
    answer_question = pipeline.answer_question

    def watch(question, config, **options):
        seen.append(config["top_k"])
        return answer_question(question, config, **options)

    monkeypatch.setattr(failure_analysis, "answer_question", watch)
    failure_analysis.main(["C"])
    assert seen.count(5) == 3
    assert seen.count(3) == 5


def test_a_rate_limit_stops_cleanly(project, monkeypatch, capsys):
    async def stop(metrics, row):
        raise ragas_eval.DailyLimitReached("tokens per day (TPD)")

    monkeypatch.setattr(ragas_eval, "score_row", stop)
    assert failure_analysis.main([]) is None
    assert "Stopped by Groq's rate limit" in capsys.readouterr().out
