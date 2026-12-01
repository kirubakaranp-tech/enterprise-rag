import json
import sys
import time

from assistant.config import describe, load_config
from assistant.llm import chat
from assistant.router import describe_call
from database.sql_tools import TOOL_SCHEMAS, run_tool
from ingestion.ingest import ingest_all
from search.retrieval import retrieve

MAX_TOOL_ROUNDS = 4

ANSWER_PROMPT = """You are the HR assistant of Northwind Software.
Answer the question only from the context below and from the results of the database tools.
If they do not contain the answer, reply with exactly: I don't know.
Answer in one to three short sentences.

Context:
{context}"""


def answer_question(question, config, use_sql_tools=False, prompt=ANSWER_PROMPT):
    start = time.perf_counter()
    chunks = retrieve(question, config)
    retrieval_seconds = time.perf_counter() - start
    contexts = [chunk["text"] for chunk in chunks]
    sources = []
    for chunk in chunks:
        if chunk["source"] not in sources:
            sources.append(chunk["source"])

    context = "\n\n".join(f"[{chunk['source']}]\n{chunk['text']}" for chunk in chunks)
    messages = [
        {"role": "system", "content": prompt.format(context=context)},
        {"role": "user", "content": question},
    ]
    tools = TOOL_SCHEMAS if use_sql_tools else None

    for _ in range(MAX_TOOL_ROUNDS):
        message = chat(messages, tools)
        if not message.tool_calls:
            answer = " ".join((message.content or "").split()) or "I don't know."
            return {"answer": answer, "sources": sources, "chunks": chunks, "contexts": contexts,
                    "retrieval_seconds": retrieval_seconds}

        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {"id": call.id, "type": "function",
                 "function": {"name": call.function.name, "arguments": call.function.arguments}}
                for call in message.tool_calls
            ],
        })
        for call in message.tool_calls:
            result = json.dumps(run_tool(call.function.name, call.function.arguments), default=str)
            tool_call = describe_call(call.function.name, call.function.arguments)
            sources.append(f"hr_db: {tool_call}")
            contexts.append(f"Result of {tool_call}: {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return {"answer": "Sorry, I could not finish the answer.", "sources": sources, "chunks": chunks, "contexts": contexts,
            "retrieval_seconds": retrieval_seconds}


def main():
    config = load_config()
    question = " ".join(sys.argv[1:]) or "Can I keep my unused vacation days for next year?"
    ingest_all(config["chunk_size"])
    result = answer_question(question, config, use_sql_tools=True)
    print()
    print(f"Settings: {describe(config)}")
    print(f"Question: {question}")
    print(f"Answer: {result['answer']}")
    print(f"Sources: {', '.join(result['sources'])}")


if __name__ == "__main__":
    main()
