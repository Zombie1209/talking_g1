"""Streaming client for llama-server (OpenAI-compatible)."""
import json
import re
import urllib.request

from . import config as C

_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")


def stream_chat(messages):
    body = json.dumps({"messages": messages, "stream": True, "max_tokens": C.MAX_TOKENS,
                       "temperature": 0.7, "top_p": 0.9}).encode()
    req = urllib.request.Request(C.LLM_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            delta = json.loads(line[5:])["choices"][0].get("delta", {}).get("content")
            if delta:
                yield delta


def sentences(token_iter):
    """Group streamed tokens into speakable chunks (sentence ends, or long clauses)."""
    buf = ""
    for tok in token_iter:
        buf += tok
        parts = _SPLIT.split(buf)
        for p in parts[:-1]:
            if p.strip():
                yield p.strip()
        buf = parts[-1]
        if len(buf) > 160 and "," in buf:
            head, _, buf = buf.rpartition(",")
            yield head.strip() + ","
    if buf.strip():
        yield buf.strip()
