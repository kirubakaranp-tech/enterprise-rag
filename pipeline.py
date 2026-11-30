import sys

from config import describe, load_config
from ingest import ingest_all
from llm import chat
from retrieval import retrieve

ANSWER_PROMPT = """You are the HR assistant of Northwind Software.
Answer the question only from the context below.
If the context does not contain the answer, reply with exactly: I don't know.
Answer in one to three short sentences.

Context:
{context}"""


def answer_question(question, config):
    chunks = retrieve(question, config)
    context = "\n\n".join(f"[{chunk['source']}]\n{chunk['text']}" for chunk in chunks)
    messages = [
        {"role": "system", "content": ANSWER_PROMPT.format(context=context)},
        {"role": "user", "content": question},
    ]
    answer = " ".join((chat(messages).content or "").split()) or "I don't know."

    sources = []
    for chunk in chunks:
        if chunk["source"] not in sources:
            sources.append(chunk["source"])
    return {"answer": answer, "sources": sources, "chunks": chunks}


def main():
    config = load_config()
    question = " ".join(sys.argv[1:]) or "Can I keep my unused vacation days for next year?"
    ingest_all(config["chunk_size"])
    result = answer_question(question, config)
    print()
    print(f"Settings: {describe(config)}")
    print(f"Question: {question}")
    print(f"Answer: {result['answer']}")
    print(f"Sources: {', '.join(result['sources'])}")


if __name__ == "__main__":
    main()
