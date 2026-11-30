import rerank
import search_baselines
from ingest import ingest_all


class FakeCrossEncoder:
    def predict(self, pairs):
        scores = []
        for query, text in pairs:
            query_words = set(query.lower().split())
            scores.append(sum(1 for word in text.lower().split() if word in query_words))
        return scores


def chunk(chunk_id, text, source="test"):
    return {"id": chunk_id, "text": text, "source": source}


CHUNKS = [
    chunk("a", "office opens at nine"),
    chunk("b", "laptops use bitlocker encryption"),
    chunk("c", "bitlocker keys are stored by IT, bitlocker is required"),
]


def test_rerank_puts_the_best_match_first(monkeypatch):
    monkeypatch.setattr(rerank, "_model", FakeCrossEncoder())
    results = rerank.rerank("bitlocker", CHUNKS, k=3)
    assert [result["id"] for result in results] == ["c", "b", "a"]


def test_rerank_keeps_only_k(monkeypatch):
    monkeypatch.setattr(rerank, "_model", FakeCrossEncoder())
    assert len(rerank.rerank("bitlocker", CHUNKS, k=2)) == 2


def test_find_rank():
    assert rerank.find_rank(CHUNKS, "test", "encryption") == 2
    assert rerank.find_rank(CHUNKS, "other.pdf", "encryption") is None
    assert rerank.find_rank(CHUNKS, "test", "holiday") is None


def test_average_of_nothing_is_zero():
    assert rerank.average([]) == 0.0
    assert rerank.average([1, 2, 6]) == 3.0


def test_main_writes_the_report(data, tmp_path, monkeypatch, capsys):
    ingest_all()
    monkeypatch.setattr(search_baselines, "_index", None)
    monkeypatch.setattr(rerank, "_model", FakeCrossEncoder())
    monkeypatch.setattr(rerank, "RESULTS_FILE", tmp_path / "rerank_comparison.md")
    rerank.main()
    output = capsys.readouterr().out
    assert "Correct chunk rank: before reranking avg" in output
    assert "Extra latency: +" in output
    report = (tmp_path / "rerank_comparison.md").read_text(encoding="utf-8")
    rows = [line for line in report.splitlines() if line.startswith("| ") and not line.startswith("| Question")]
    assert len(rows) == len(search_baselines.QUESTIONS)
