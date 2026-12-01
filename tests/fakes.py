import json
import re
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace

import chromadb
from ragas.embeddings import BaseRagasEmbedding

from evaluation.validate_golden import load_golden


class FakeEmbedding(chromadb.EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input):
        return [[float(len(text) % 11), float(text.count("leave")), 1.0] for text in input]

    @staticmethod
    def name():
        return "fake"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return FakeEmbedding()


class FakeCrossEncoder:
    def predict(self, pairs):
        scores = []
        for query, text in pairs:
            query_words = set(query.lower().split())
            scores.append(sum(1 for word in text.lower().split() if word in query_words))
        return scores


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


def fake_chat(messages, tools=None):
    question = messages[-1]["content"]
    if tools and "E001" in question and not any(message["role"] == "tool" for message in messages):
        call = SimpleNamespace(id="call1", function=SimpleNamespace(name="get_leave_balance", arguments='{"emp_id": "E001"}'))
        return SimpleNamespace(content="", tool_calls=[call])
    if "dress code" in question:
        return SimpleNamespace(content="I don’t know.", tool_calls=None)
    return SimpleNamespace(content="Employees get 18 days of earned leave.", tool_calls=None)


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
SCORES = {
    "A": {"faithfulness": 0.70, "answer_relevancy": 0.80, "context_precision": 0.60, "context_recall": 0.70},
    "B": {"faithfulness": 0.80, "answer_relevancy": 0.85, "context_precision": 0.70, "context_recall": 0.80},
    "C": {"faithfulness": 0.90, "answer_relevancy": 0.90, "context_precision": 0.85, "context_recall": 0.85},
}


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


def variant_state(name):
    state = fake_state(load_golden())
    state["variant"] = name
    state["scores"] = [score if score.get("no_answer_expected") else dict(SCORES[name]) for score in state["scores"]]
    return state


def failure_rows():
    def row(kind, before, after):
        return {"type": kind, "before": dict.fromkeys(SCORES["A"], before), "after": dict.fromkeys(SCORES["A"], after)}

    return [row("retrieval", 0.4, 0.8), row("retrieval", 0.5, 0.7), row("generation", 0.3, 0.5)]
