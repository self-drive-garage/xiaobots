"""The examples that both models learn from. Standard library only, so the controller can check them.

A dataset is a folder with train.jsonl, validation.jsonl and test.jsonl. Each line is one example:

    {"incident": "2026-12-27-gear-command", "messages": [...], "tools": [...]}

incident   The real event behind the example. Every variant of one incident belongs in one file.
messages   OpenAI chat messages, including tool calls and their results. An assistant message may carry
           "reasoning_content", and "learn": false when it is only context. The last message is learned.
tools      The function definitions available in this example, if any.
notes      Optional and never shown to a model. Keep the eventual diagnosis here, not in the prompt.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

SPLITS = ("train", "validation", "test")
KEYS = {
    "system": {"role", "content"},
    "user": {"role", "content"},
    "assistant": {"role", "content", "reasoning_content", "tool_calls", "learn"},
    "tool": {"role", "content", "tool_call_id"},
}
SECRETS = {
    "a private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "an API key": r"\b(?:sk-|nvapi-|glpat-|hf_|gh[pousr]_|github_pat_|xox[abprs]-|AIza)[A-Za-z0-9_-]{16,}",
    "an AWS key": r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "a signed token": r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    "a bearer token": r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}",
    "a password": r"(?i)(?:password|passwd|secret|api_?key|token)[\"']?\s*[:=]\s*[\"'][^\s\"'<${][^\s\"']{7,}[\"']",
    "a password in a URL": r"://[^/\s:@]+:[^/\s:@<${][^/\s:@]*@",
}


class DataError(ValueError):
    """The dataset cannot be used as it is."""


def need(condition, message):
    if not condition:
        raise DataError(message)


def text(value, what, empty=False):
    need(isinstance(value, str), f"{what} must be text")
    need(empty or value.strip(), f"{what} is empty")


def check_calls(calls, tools, where):
    """Return the ids that tool messages must answer."""
    need(isinstance(calls, list) and calls, f"{where}: tool_calls must be a non-empty list")
    ids = []
    for call in calls:
        need(isinstance(call, dict) and isinstance(call.get("function"), dict), f"{where}: malformed tool call")
        name, arguments = call["function"].get("name"), call["function"].get("arguments")
        need(name in tools, f"{where}: calls {name!r}, which is not in tools")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                raise DataError(f"{where}: the arguments of {name} are not valid JSON") from None
        need(isinstance(arguments, dict), f"{where}: the arguments of {name} must be a JSON object")
        text(call.get("id"), f"{where}: the id of a tool call")
        ids.append(call["id"])
    need(len(set(ids)) == len(ids), f"{where}: two tool calls share an id")
    return set(ids)


def check_example(row):
    need(isinstance(row, dict), "each line must be a JSON object")
    unknown = set(row) - {"incident", "messages", "tools", "notes"}
    need(not unknown, f"unknown keys {sorted(unknown)}")
    text(row.get("incident"), "incident")
    text(row.get("notes", ""), "notes", empty=True)
    tools = row.get("tools", [])
    need(isinstance(tools, list) and all(isinstance(t, dict) and isinstance(t.get("function"), dict) for t in tools),
         "tools must be a list of function definitions")
    names = [t["function"].get("name") for t in tools]
    need(all(isinstance(n, str) and n for n in names) and len(set(names)) == len(names), "each tool needs its own name")

    messages = row.get("messages")
    need(isinstance(messages, list) and messages, "messages must be a non-empty list")
    expected, unanswered = ("system", "user"), set()
    for number, message in enumerate(messages, 1):
        where = f"message {number}"
        need(isinstance(message, dict), f"{where} must be a JSON object")
        role = message.get("role")
        need(role in expected, f"{where} is from {role!r}, expected {' or '.join(expected)}")
        need(set(message) <= KEYS[role], f"{where}: unknown keys {sorted(set(message) - KEYS[role])}")
        content = message.get("content")
        if role == "assistant":
            calls = message.get("tool_calls")
            unanswered = check_calls(calls, names, where) if calls is not None else set()
            text(content if content is not None or not calls else "", where, empty=bool(calls))
            if "reasoning_content" in message:
                text(message["reasoning_content"], f"{where}: reasoning_content")
            need(isinstance(message.get("learn", True), bool), f"{where}: learn must be true or false")
            expected = ("tool",) if unanswered else ("user",)
        elif role == "tool":
            text(content, where, empty=True)
            need(message.get("tool_call_id") in unanswered, f"{where} does not answer an open tool call")
            unanswered.remove(message["tool_call_id"])
            expected = ("tool",) if unanswered else ("assistant",)
        else:
            text(content, where)
            expected = ("user",) if role == "system" else ("assistant",)
    need(len(messages) - 1 in learned(row), "the last message must be a learned assistant message")
    reasoned = {"reasoning_content" in m for m in learned(row).values()}
    need(len(reasoned) == 1, "either every learned message has reasoning_content or none does")


def learned(row):
    """The assistant messages to learn, by position."""
    return {i: m for i, m in enumerate(row["messages"]) if m["role"] == "assistant" and m.get("learn", True)}


def prompt_key(row):
    """The last prompt without its layout, to spot the same question in two splits."""
    words = json.dumps(row["messages"][:-1], ensure_ascii=False).lower().split()
    return hashlib.sha256(" ".join(words).encode()).hexdigest()


def load(folder):
    """Return the checked examples of each split. Report every problem at once."""
    folder, splits, problems, home = Path(folder), {}, [], {}
    for split in SPLITS:
        path, splits[split] = folder / f"{split}.jsonl", []
        if not path.is_file():
            problems.append(f"{path.name} is missing")
            continue
        with path.open(encoding="utf-8") as file:
            lines = list(file)
        for number, line in enumerate(lines, 1):
            where = f"{path.name} line {number}"
            try:
                try:
                    row = json.loads(line)
                except ValueError:
                    raise DataError("not valid JSON") from None
                plain = json.dumps(row, ensure_ascii=False).replace('\\"', '"')
                for kind, pattern in SECRETS.items():
                    need(not re.search(pattern, plain), f"looks like it contains {kind}; replace it with <removed>")
                check_example(row)
                for key, what in ((row["incident"].strip().lower(), "incident"), (prompt_key(row), "prompt")):
                    first = home.setdefault((what, key), split)
                    need(first == split, f"the same {what} is already in {first}.jsonl")
            except DataError as error:
                problems.append(f"{where}: {error}")
                continue
            for message in row["messages"]:
                if message["role"] == "assistant":
                    message["content"] = (message.get("content") or "").strip()
            splits[split].append(row)
        if not splits[split] and not problems:
            problems.append(f"{path.name} has no examples")
    if problems:
        more = [f"... and {len(problems) - 20} more problems"] if len(problems) > 20 else []
        raise DataError("\n".join(problems[:20] + more))
    return splits


def digest(folder):
    """Identify the exact dataset."""
    total = hashlib.sha256()
    for split in SPLITS:
        total.update(hashlib.sha256((Path(folder) / f"{split}.jsonl").read_bytes()).digest())
    return total.hexdigest()


def main(folder):
    try:
        splits = load(folder)
    except DataError as error:
        raise SystemExit(str(error)) from None
    print(json.dumps({
        "sha256": digest(folder),
        "examples": {split: len(rows) for split, rows in splits.items()},
        "incidents": {split: len({r["incident"] for r in rows}) for split, rows in splits.items()},
    }))


if __name__ == "__main__":
    main(sys.argv[1])
