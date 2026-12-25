"""Probe the two authenticated loopback routes from the Mac without sending private data."""
import argparse
import http.client
import json
from pathlib import Path


def request(port, path, key, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    conn.request("POST" if payload else "GET", path, json.dumps(payload) if payload else None, headers)
    res = conn.getresponse()
    if res.status not in ((200,) if key else (401, 403)):
        raise RuntimeError(f"Unexpected HTTP {res.status} on {port}{path}")
    return res


def stream(port, key, model, question, retrieval=False):
    payload = {"model": model, "stream": True, "temperature": 0, "max_tokens": 200,
               "chat_template_kwargs": {"thinking": False},
               "messages": [{"role": "user", "content": question}]}
    with request(port, "/v1/chat/completions", key, payload) as response:
        if retrieval and int(response.getheader("X-Retrieved-Chunks", "0")) < 1:
            raise RuntimeError("No retrieved passages")
        result = []
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                return "".join(result).strip()
            event = json.loads(line[5:])
            if event.get("model") != model:
                raise RuntimeError("Wrong model in stream")
            for choice in event.get("choices", []):
                result.append(choice.get("delta", {}).get("content") or "")
    raise RuntimeError("Incomplete event stream")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("home", type=Path)
    args = p.parse_args()
    key = next(line.partition("=")[2].strip() for line in (args.home / ".env").read_text().splitlines()
               if line.startswith("XIAOBOTS_DEEPSEEK_API_KEY="))
    for port in (18081, 18083):
        request(port, "/v1/models", None).close()
    if stream(18081, key, args.model, "Reply with only the integer result of 13 times 17.") != "221":
        raise RuntimeError("Unexpected direct completion")
    question = ("From the local DeepSeek deployment document, give the exact model ID served on "
                "blackwells1 and cite the Markdown source filename.")
    result = stream(18083, key, "deepseek-rag", question, True)
    if args.model not in result or "deepseek-deployment.md" not in result:
        raise RuntimeError("Missing model ID or document citation")
    print("Authenticated direct chat and grounded RAG streams passed")


if __name__ == "__main__":
    main()
