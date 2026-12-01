import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
from datetime import date
from pathlib import Path

from assistant import llm
from assistant.config import CONFIG_FILE, load_config
from evaluation import failure_analysis, ragas_eval, run_variants
from search import rerank

LOG_FILE = Path("experiments.md")
LOCK_FILE = Path("requirements-lock.txt")
RETRIEVAL_FILE = Path("results") / "search" / "retrieval_comparison.md"
HYBRID_FILE = Path("results") / "search" / "hybrid_comparison.md"
RERANK_FILE = Path("results") / "search" / "rerank_comparison.md"
DATA_FILES = [Path("golden") / "golden_30.jsonl", *sorted(Path("data").glob("*/*.*"))]
REQUIREMENTS_FILE = Path("requirements.txt")
INDIRECT_PACKAGES = ["torch", "instructor", "huggingface-hub"]
SHORT_NAMES = {"faithfulness": "Faith", "answer_relevancy": "Rel", "context_precision": "Prec", "context_recall": "Recall"}


def required_packages():
    names = []
    for line in REQUIREMENTS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = re.split(r"[\[<>=!~; ]", line, maxsplit=1)[0]
        names.append(name)
        extras = re.search(r"\[(.+)\]", line)
        if extras:
            names += [f"{name}-{extra.strip()}" for extra in extras.group(1).split(",")]
    return names + [name for name in INDIRECT_PACKAGES if name not in names]


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git(*arguments):
    try:
        return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def result_date(path):
    committed = git("log", "-1", "--format=%cs", "--", str(path))
    if committed:
        return committed
    return date.fromtimestamp(Path(path).stat().st_mtime).isoformat()


def short_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def model_revision(repo_id):
    try:
        from huggingface_hub import scan_cache_dir
        for repo in scan_cache_dir().repos:
            if repo.repo_id == repo_id and repo.revisions:
                newest = max(repo.revisions, key=lambda revision: revision.last_modified)
                return f"revision {newest.commit_hash[:12]}"
    except Exception:
        pass
    return "not downloaded on this PC yet"


def find(pattern, path):
    if not Path(path).exists():
        return None
    return re.search(pattern, Path(path).read_text(encoding="utf-8"))


def pending(name, change, command):
    return {"date": "-", "name": name, "change": change, "metrics": f"not run yet: `{command}`",
            "what_changed": "", "decision": "", "learning": ""}


def search_experiments():
    rows = []
    found = find(r"BM25: (\d+)/(\d+) \| Vector: (\d+)/\d+", RETRIEVAL_FILE)
    if found:
        bm25, total, vector = found.groups()
        rows.append({
            "date": result_date(RETRIEVAL_FILE), "name": "BM25 vs vector search",
            "change": "BM25 only vs vector only (chunk 300, top 3, 10 test questions)",
            "metrics": f"hit rate @3: BM25 {bm25}/{total}, vector {vector}/{total}",
            "what_changed": "first baseline",
            "decision": "keep both methods and combine them",
            "learning": "BM25 wins on exact codes and employee IDs, vectors win on reworded questions."})
    else:
        rows.append(pending("BM25 vs vector search", "BM25 only vs vector only", "python -m search.search_baselines"))

    found = find(r"BM25: (\d+)/(\d+) \| Vector: (\d+)/\d+ \| Hybrid: (\d+)/\d+", HYBRID_FILE)
    weight = find(r"Best weight: ([\d.]+)", HYBRID_FILE)
    if found and weight:
        _, total, vector, hybrid = found.groups()
        rows.append({
            "date": result_date(HYBRID_FILE), "name": "Hybrid search (RRF)",
            "change": "BM25 + vector with reciprocal rank fusion (k = 60), BM25 weight 0.0 to 1.0",
            "metrics": f"hit rate @3: hybrid {hybrid}/{total} at weight {weight.group(1)}",
            "what_changed": f"hybrid {hybrid}/{total} vs vector {vector}/{total} ({int(hybrid) - int(vector):+d})",
            "decision": f"keep BM25 weight {weight.group(1)}",
            "learning": "With k = 60 rank 1 and rank 3 score almost the same, so chunks found by both "
                        "methods push out a top hit found by only one."})
    else:
        rows.append(pending("Hybrid search (RRF)", "BM25 + vector with rank fusion", "python -m search.hybrid_search"))

    ranks = find(r"before reranking avg ([\d.]+) -> after reranking avg ([\d.]+)", RERANK_FILE)
    latency = find(r"Extra latency: \+(\d+) ms", RERANK_FILE)
    hits = find(r"Hybrid: (\d+)/(\d+) \| Hybrid \+ rerank: (\d+)/\d+", RERANK_FILE)
    if ranks and latency and hits:
        hybrid, total, reranked = hits.groups()
        rows.append({
            "date": result_date(RERANK_FILE), "name": "Cross-encoder reranker",
            "change": f"{rerank.MODEL_NAME} reranks the hybrid top 20",
            "metrics": f"hit rate @3: {reranked}/{total}, correct chunk avg rank {ranks.group(2)}, "
                       f"+{latency.group(1)} ms per question",
            "what_changed": f"hit rate {hybrid}/{total} -> {reranked}/{total}, "
                            f"avg rank {ranks.group(1)} -> {ranks.group(2)}",
            "decision": "reranker on by default",
            "learning": "Reading the question and the chunk together fixes the order RRF got wrong, "
                        "for about a quarter of a second."})
    else:
        rows.append(pending("Cross-encoder reranker", "rerank the hybrid top 20", "python -m search.rerank"))
    return rows


def metric_text(summary):
    metrics = ", ".join(f"{SHORT_NAMES[name]} {ragas_eval.show(value)}" for name, value in summary["metrics"].items())
    return (f"{metrics}; I don't know {summary['said_i_dont_know']}/{summary['not_answerable']}; "
            f"{summary['median_seconds']:.1f} s per question; {run_variants.money(summary['answer_cost'])} per run")


def biggest_change(old, new):
    changes = {name: new["metrics"][name] - old["metrics"][name] for name in SHORT_NAMES
               if new["metrics"][name] is not None and old["metrics"][name] is not None}
    if not changes:
        return "no metric could be compared"
    name = max(changes, key=lambda key: abs(changes[key]))
    return f"the biggest change was {SHORT_NAMES[name]} ({changes[name]:+.2f})"


def variant_experiments():
    finished = failure_analysis.finished_variants()
    best = run_variants.pick_best(finished) if finished else None
    rows = []
    previous = None
    for name, variant in run_variants.VARIANTS.items():
        title = f"Variant {name}"
        if name not in finished:
            rows.append(pending(title, variant["label"], f"python -m evaluation.run_variants {name}"))
            previous = None
            continue
        summary = finished[name]
        quality = run_variants.quality(summary)
        if previous is None:
            what_changed = f"average of the 4 metrics {quality:.2f}"
            weakest = min((key for key in SHORT_NAMES if summary["metrics"][key] is not None),
                          key=lambda key: summary["metrics"][key], default=None)
            learning = (f"The weakest metric was {SHORT_NAMES[weakest]} ({summary['metrics'][weakest]:.2f})."
                        if weakest else "No metric was scored.")
        else:
            old_name, old = previous
            old_quality = run_variants.quality(old)
            what_changed = (f"vs {old_name}: average {old_quality:.2f} -> {quality:.2f} ({quality - old_quality:+.2f}), "
                            f"time {old['median_seconds']:.1f} -> {summary['median_seconds']:.1f} s")
            learning = f"Compared with {old_name}, {biggest_change(old, summary)}."
        rows.append({
            "date": result_date(run_variants.state_file(name)), "name": title, "change": variant["label"],
            "metrics": metric_text(summary), "what_changed": what_changed,
            "decision": "chosen: highest average of the 4 metrics" if name == best else f"not chosen ({best} is better)",
            "learning": learning})
        previous = (name, summary)
    return rows


def failure_experiment():
    path = failure_analysis.DATA_FILE
    if not path.exists():
        return pending("Failure-fix re-run", "fixes for the 8 worst questions of the best variant",
                       "python -m evaluation.failure_analysis")
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    groups = {}
    for kind in ("retrieval", "generation"):
        chosen = [row for row in rows if row["type"] == kind]
        if chosen:
            before = failure_analysis.average([failure_analysis.question_score(row["before"]) for row in chosen])
            after = failure_analysis.average([failure_analysis.question_score(row["after"]) for row in chosen])
            groups[kind] = (len(chosen), before, after)
    before = failure_analysis.average([failure_analysis.question_score(row["before"]) for row in rows])
    after = failure_analysis.average([failure_analysis.question_score(row["after"]) for row in rows])
    details = "; ".join(f"{kind} ({count}) {old:.2f} -> {new:.2f}" for kind, (count, old, new) in groups.items())
    larger = max(groups, key=lambda kind: groups[kind][2] - groups[kind][1]) if groups else None
    return {
        "date": result_date(path), "name": "Failure-fix re-run",
        "change": f"variant {data['variant']}, {len(rows)} worst questions: retrieval failures get top_k 3 -> 5, "
                  "generation failures get the stricter answer prompt",
        "metrics": f"average {before:.2f} -> {after:.2f}; {details}",
        "what_changed": f"{after - before:+.2f} on the {len(rows)} worst questions",
        "decision": "test both fixes on all 30 questions before making them the default",
        "learning": (f"The {larger} fix gave the larger gain ({groups[larger][2] - groups[larger][1]:+.2f})."
                     if larger else "No question was re-run.")}


def versions():
    commit = git("rev-parse", "--short", "HEAD") or "unknown"
    if git("status", "--porcelain", "--", "*.py", "config.yaml", "requirements.txt"):
        commit += " (with uncommitted code changes)"
    rows = [
        ("Code (git commit)", commit),
        ("Python", platform.python_version()),
        ("Operating system", platform.platform()),
        ("Answer LLM", f"{llm.MODEL} on Groq"),
        ("Judge LLM (RAGAS)", f"{ragas_eval.JUDGE_MODEL} on Groq"),
        ("Embedding model (Chroma)", f"all-MiniLM-L6-v2, ONNX model of chromadb {package_version('chromadb')}"),
        ("Cross-encoder", f"{rerank.MODEL_NAME}, {model_revision(rerank.MODEL_NAME)}"),
        ("Embeddings for answer relevancy", f"{ragas_eval.EMBEDDING_MODEL}, {model_revision(ragas_eval.EMBEDDING_MODEL)}"),
    ]
    packages = [(name, package_version(name) or "not installed") for name in required_packages()]
    data = [(str(path).replace("\\", "/"), short_hash(path)) for path in DATA_FILES if path.exists()]
    return rows, packages, data


def write_lock_file(packages):
    lines = [f"{name}=={version}" for name, version in packages if version != "not installed"]
    LOCK_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cell(text):
    return str(text).replace("|", "/")


def main():
    experiments = search_experiments() + variant_experiments() + [failure_experiment()]
    rows, packages, data = versions()
    config = load_config()

    lines = ["# Experiment log", "",
             "One row per experiment. This file is written by `python -m reporting.experiment_log` from the saved",
             "results in `results/`, so run it again after every new experiment and commit it with the code.", "",
             "| # | Date | Experiment | Configuration change | Metrics | What changed | Decision | Learning |",
             "|---|---|---|---|---|---|---|---|"]
    for number, row in enumerate(experiments, start=1):
        lines.append(f"| {number} | {row['date']} | {cell(row['name'])} | {cell(row['change'])} | {cell(row['metrics'])} | "
                     f"{cell(row['what_changed'])} | {cell(row['decision'])} | {cell(row['learning'])} |")

    lines += ["", "## Versions", "", "| Item | Version |", "|---|---|"]
    lines += [f"| {name} | {cell(value)} |" for name, value in rows]
    lines += ["", "| Library | Version |", "|---|---|"]
    lines += [f"| {name} | {version} |" for name, version in packages]
    lines += ["", f"The same library versions are in `{LOCK_FILE}`: `pip install -r {LOCK_FILE}` installs them exactly.", "",
              "## Default settings", "", f"From `{CONFIG_FILE}`:", "", "```"]
    lines += [f"{name}: {str(value).lower() if isinstance(value, bool) else value}" for name, value in config.items()]
    lines += ["```", "", "## Data", "", "sha256 (first 12 characters) of every input file. A different value means the data changed.", "",
              "| File | sha256 |", "|---|---|"]
    lines += [f"| {path} | {value} |" for path, value in data]

    LOG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_lock_file(packages)
    done = sum(1 for row in experiments if row["date"] != "-")
    print(f"{len(experiments)} experiments in the log ({done} with results, {len(experiments) - done} not run yet)")
    print(f"Saved {LOG_FILE} and {LOCK_FILE}")
    return experiments


if __name__ == "__main__":
    main()
