import time
from datetime import datetime
from pathlib import Path

from assistant.config import load_config
from ingestion import registry, vector_store
from ingestion.chunking import split_into_chunks
from ingestion.csv_loader import load_csv
from ingestion.pdf_loader import load_pdf

SOURCES = {
    "PDF": Path("data") / "pdfs",
    "CSV": Path("data") / "csv",
}


def pdf_chunks(path, created, chunk_size):
    chunks = []
    for page in load_pdf(path):
        for text in split_into_chunks(page["text"], chunk_size):
            chunks.append({
                "id": f"{path.name}-{len(chunks)}",
                "text": text,
                "metadata": {
                    "source": path.name,
                    "source_type": "pdf",
                    "page": page["page"],
                    "section": page["section"] or "",
                    "created": created,
                },
            })
    return chunks


def csv_chunks(path, created):
    chunks = []
    for row in load_csv(path):
        chunks.append({
            "id": f"{path.name}-row{row['row']}",
            "text": row["text"],
            "metadata": {"source": path.name, "source_type": "csv", "row": row["row"], "created": created},
        })
    return chunks


def ingest_file(path, source_name, chunk_size):
    created = datetime.fromtimestamp(path.stat().st_ctime).strftime("%Y-%m-%d")
    if source_name == "PDF":
        return pdf_chunks(path, created, chunk_size)
    return csv_chunks(path, created)


def format_time(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}m {seconds}s" if minutes else f"{seconds}s"


def ingest_all(chunk_size=None):
    if chunk_size is None:
        chunk_size = load_config()["chunk_size"]
    start = time.perf_counter()
    entries = registry.load_registry()
    now = datetime.now().isoformat(timespec="seconds")
    summary = {}
    skipped = 0

    for source_name, folder in SOURCES.items():
        extension = f".{source_name.lower()}"
        files = sorted(path for path in folder.iterdir() if path.suffix.lower() == extension)
        summary[source_name] = {"files": 0, "chunks": 0}

        for path in files:
            same_chunk_size = entries.get(path.name, {}).get("chunk_size") == chunk_size
            in_vector_store = vector_store.count_chunks(path.name) > 0
            if same_chunk_size and in_vector_store and not registry.needs_reindex(path, entries):
                entries[path.name]["last_synced_at"] = now
                skipped += 1
                print(f"  {path.name}: unchanged -> skipped")
                continue

            chunks = ingest_file(path, source_name, chunk_size)
            vector_store.replace_chunks(path.name, chunks)
            entries[path.name] = {
                "hash": registry.file_hash(path),
                "file_name": path.name,
                "source_type": source_name.lower(),
                "chunks": len(chunks),
                "chunk_size": chunk_size,
                "last_synced_at": now,
            }
            summary[source_name]["files"] += 1
            summary[source_name]["chunks"] += len(chunks)
            print(f"  {path.name}: indexed {len(chunks)} chunks")

    registry.save_registry(entries)
    seconds = time.perf_counter() - start

    print()
    for source_name, counts in summary.items():
        print(f"{source_name}: {counts['files']} files, {counts['chunks']} chunks")
    print(f"Skipped (unchanged): {skipped} | Time: {format_time(seconds)}")
    return summary, skipped


if __name__ == "__main__":
    ingest_all()
