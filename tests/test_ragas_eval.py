import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from openai import AsyncOpenAI
from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import llm_factory

import pipeline
import ragas_eval
import rerank
import search_baselines
from ingest import ingest_all
from tests.test_rerank import FakeCrossEncoder


def example_value(schema, definitions, name=""):
    if "$ref" in schema:
        return example_value(definitions[schema["$ref"].split("/")[-1]], definitions, name)
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object":
        properties = schema.get("properties", {})
        return {key: example_value(value, definitions, key) for key, value in properties.items()}
    if kind == "array":
        return [example_value(schema["items"], definitions, name)]
    if kind == "integer":
        return 0 if name == "noncommittal" else 1
    if kind == "number":
        return 1.0
    if kind == "boolean":
        return False
    return "The policy gives 18 days of earned leave."


class FakeJudge(BaseHTTPRequestHandler):
    calls = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeJudge.calls.append(body)
        system = body["messages"][0]["content"]
        schema = json.loads(re.search(r"json_schema:\s*(\{.*\})\s*Make sure", system, re.DOTALL).group(1))
        content = json.dumps(example_value(schema, schema.get("$defs", {})))
        reply = json.dumps({
            "id": "test", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


class FakeEmbeddings(BaseRagasEmbedding):
    def embed_text(self, text, **kwargs):
        return [1.0, float(len(text) % 7), 0.5]

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)


@pytest.fixture
def judge():
    server = HTTPServer(("127.0.0.1", 0), FakeJudge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    FakeJudge.calls = []
    client = AsyncOpenAI(api_key="test", base_url=f"http://127.0.0.1:{server.server_port}/v1", max_retries=0)
    yield llm_factory("openai/gpt-oss-20b", client=client, max_tokens=4096, reasoning_effort="low")
    server.shutdown()


def fake_chat(messages, tools=None):
    question = messages[-1]["content"]
    if tools and "E001" in question and not any(message["role"] == "tool" for message in messages):
        call = SimpleNamespace(id="call1", function=SimpleNamespace(name="get_leave_balance", arguments='{"emp_id": "E001"}'))
        return SimpleNamespace(content="", tool_calls=[call])
    if "dress code" in question:
        return SimpleNamespace(content="I don’t know.", tool_calls=None)
    return SimpleNamespace(content="Employees get 18 days of earned leave.", tool_calls=None)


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
