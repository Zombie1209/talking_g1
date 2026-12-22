"""Streaming client for llama-server (OpenAI-compatible)."""
import json
import re
import urllib.request

from . import config as C

_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")


def build_messages(history, lang):
    """System prompt plus recent turns. The latest one names the reply language, because the
    model otherwise tends to keep the language of earlier turns."""
    tail = history[-(2 * C.HISTORY_TURNS - 1):]
    while tail and tail[0]["role"] != "user":
        tail = tail[1:]
    msgs = [{"role": "system", "content": C.SYSTEM_PROMPT}] + tail
    msgs[-1] = {"role": "user", "content": f"{msgs[-1]['content']} {C.REPLY_TAG[lang]}"}
    return msgs


def stream_chat(messages):
    body = json.dumps({"messages": messages, "stream": True, "max_tokens": C.MAX_TOKENS,
                       "temperature": 0.45, "top_p": 0.9}).encode()
    req = urllib.request.Request(C.LLM_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            choices = json.loads(line[5:]).get("choices") or [{}]
            delta = choices[0].get("delta", {}).get("content")
            if delta:
                yield delta


def sentences(token_iter):
    """Group streamed tokens into speakable chunks (sentence ends, or long clauses).
    The first chunk may end at a comma much sooner, so that speech starts early."""
    buf, first = "", True
    for tok in token_iter:
        buf += tok
        parts = _SPLIT.split(buf)
        for p in parts[:-1]:
            if p.strip():
                yield p.strip()
                first = False
        buf = parts[-1]
        # ", " rather than "," so that decimals like 2,7 stay whole
        if len(buf) > (50 if first else 160) and ", " in buf:
            head, _, buf = buf.rpartition(", ")
            if head.strip():
                yield head.strip() + ","
                first = False
    if buf.strip():
        yield buf.strip()
