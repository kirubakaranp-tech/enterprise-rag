import shutil
import threading
from http.server import HTTPServer

import pytest
from openai import AsyncOpenAI
from ragas.llms import llm_factory

from evaluation import ragas_eval
from ingestion import ingest, registry, vector_store
from tests.fakes import FakeEmbedding, FakeJudge


@pytest.fixture
def data(tmp_path, monkeypatch):
    shutil.copytree("data", tmp_path / "data")
    monkeypatch.setattr(ingest, "SOURCES", {"PDF": tmp_path / "data" / "pdfs", "CSV": tmp_path / "data" / "csv"})
    monkeypatch.setattr(registry, "REGISTRY_FILE", tmp_path / "index_registry.json")
    monkeypatch.setattr(vector_store, "CHROMA_FOLDER", tmp_path / "chroma_db")
    monkeypatch.setattr(vector_store, "embedding_function", FakeEmbedding())
    return tmp_path / "data"


@pytest.fixture
def judge():
    server = HTTPServer(("127.0.0.1", 0), FakeJudge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    FakeJudge.calls = []
    client = AsyncOpenAI(api_key="test", base_url=f"http://127.0.0.1:{server.server_port}/v1", max_retries=0)
    yield llm_factory("openai/gpt-oss-20b", client=ragas_eval.count_judge_tokens(client), max_tokens=4096,
                      reasoning_effort="low")
    server.shutdown()
