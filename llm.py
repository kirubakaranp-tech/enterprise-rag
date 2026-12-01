import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

usage = {"prompt_tokens": 0, "completion_tokens": 0}


def chat(messages, tools=None):
    client = OpenAI(max_retries=5)
    options = {"model": MODEL, "messages": messages, "temperature": 0}
    if tools:
        options["tools"] = tools
    response = client.chat.completions.create(**options)
    if response.usage:
        usage["prompt_tokens"] += response.usage.prompt_tokens
        usage["completion_tokens"] += response.usage.completion_tokens
    return response.choices[0].message
