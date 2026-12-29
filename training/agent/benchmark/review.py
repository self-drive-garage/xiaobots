"""Read-only tools for an independent review. No model-supplied paths touch the OS."""

import hashlib
import json
from pathlib import Path
from types import MappingProxyType


def schema(name, desc, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


PATH = {"type": "string", "description": "Relative file or folder in this review."}
NUM = {"type": "integer", "minimum": 1}
TOOLS = [
    schema(
        "list_files",
        "List files recursively below a directory. Default is the root.",
        {"path": PATH},
        [],
    ),
    schema(
        "search",
        "Case-insensitive literal text search with paths and line numbers. Optional path prefix.",
        {"query": {"type": "string"}, "path": PATH},
        ["query"],
    ),
    schema(
        "read_file",
        "Read one UTF-8 file with line numbers. Optional 1-based range, inclusive.",
        {"path": PATH, "start_line": NUM, "end_line": NUM},
        ["path"],
    ),
]
for tool in TOOLS:
    tool["function"]["description"] += (
        " You have at most six tool rounds and 18 operations, then one final answer without tools."
    )


def load_case(folder):
    folder = Path(folder)
    if folder.is_symlink():
        raise ValueError("case symlink")
    raw = {}
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise ValueError("case symlink")
        if p.is_file():
            raw[p.relative_to(folder).as_posix()] = p.read_bytes().decode()
    return raw.pop("TASK.md"), MappingProxyType(raw)


def operate(files, name, args):
    if not isinstance(args, dict):
        return "Expected object"
    path = str(args.get("path", "")).removeprefix("./").strip("/")
    if path == ".":
        path = ""
    matches = [p for p in files if not path or p == path or p.startswith(path + "/")]
    if name == "list_files":
        return "\n".join(matches) or "No files"
    if name == "read_file":
        if path not in files:
            return "No such file"
        try:
            start = max(1, int(args.get("start_line", 1)))
            end = min(start + 239, int(args.get("end_line", start + 159)))
        except (TypeError, ValueError, OverflowError):
            return "Invalid range"
        return (
            "\n".join(
                f"{n}: {line}"
                for n, line in enumerate(files[path].splitlines(), 1)
                if start <= n <= end
            )
            or "Empty range"
        )
    if name == "search":
        q = str(args.get("query", "")).casefold()
        if not q or len(q) > 200:
            return "Use 1-200 literal characters"
        rows = []
        for p in matches:
            for i, s in enumerate(files[p].splitlines(), 1):
                if q in s.casefold():
                    rows.append(f"{p}:{i}: {s[:300]}")
                if len(rows) == 80:
                    return "\n".join(rows) + "\n[80 matches, refine query]"
        return "\n".join(rows) or "No matches"
    return "Unknown operation"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def review(client, prompt, files, end, record, checkpoint):
    # Text plus per-operation overhead, the task, schemas and 12,288 generated
    # tokens fit in 65,536 even at one token/byte on these checkpoint tokenizers.
    budget = 40000
    spent = ops = 0
    record["files_sha256"] = digest(json.dumps(dict(files), sort_keys=True))
    messages = [{"role": "user", "content": prompt}]
    for round_no in range(7):
        browse = round_no < 6 and ops < 18 and budget > 0 and spent < 4096
        cap = 4096 - spent if browse else 8192
        if not browse:
            instruction = (
                "File access is now closed. Submit your final review based on the evidence "
                "already available. Do not request more tools. Keep the original word limit."
            )
            if messages[-1]["role"] == "user":
                # An empty first turn can use the whole exploration allowance.
                messages[-1]["content"] += "\n\n" + instruction
            else:
                messages.append({"role": "user", "content": instruction})
        msg, s = client.request(messages, TOOLS if browse else None, cap, end)
        s.update(tools_enabled=browse, operations=[])
        record["rounds"].append(s)
        spent += s["generated"]
        if s["input"] + s["generated"] > 65536:
            record["status"] = "context_limit"
            return
        if s["finish"] == "length":
            if browse and not msg["content"].strip() and not msg.get("tool_calls"):
                # No submitted answer and no new tool results. Use the single final slot.
                spent = 4096
                checkpoint()
                continue
            record.update(status="generation_limit", answer=msg["content"])
            return
        if any(
            mark in msg["content"]
            for mark in (
                "<｜DSML｜",
                "<tool_call>",
                "<|tool_call",
                "[TOOL_CALLS]",
                "<|tool_calls_section_begin|>",
            )
        ):
            record.update(status="unparsed_tool_request", answer=msg["content"])
            return
        if not msg.get("tool_calls"):
            record.update(
                status="complete" if msg["content"].strip() and s["finish"] == "stop" else "empty",
                answer=msg["content"],
            )
            return
        if not browse:
            record["status"] = "unexpected_tools"
            return
        messages.append(msg)
        for t in msg["tool_calls"]:
            f = t["function"]
            if ops >= 18 or budget <= 0:
                reply = ""
            else:
                ops += 1
                try:
                    reply = operate(files, f["name"], json.loads(f["arguments"] or "{}"))
                except json.JSONDecodeError:
                    reply = "Invalid JSON arguments"
                limit = min(budget, 9500 if f["name"] == "list_files" else 7800)
                if len(reply.encode()) > limit:
                    reply = (
                        (
                            reply.encode()[: max(0, limit - 24)].decode(errors="ignore")
                            + "\n[excerpt truncated]"
                        )
                        if limit >= 24
                        else ""
                    )
                budget -= len(reply.encode())
            s["operations"].append(
                {
                    "name": f["name"],
                    "arguments": f["arguments"],
                    "sha256": digest(reply),
                    "bytes": len(reply.encode()),
                }
            )
            messages.append({"role": "tool", "tool_call_id": t["id"], "content": reply})
        record.update(operations=ops, tool_bytes=40000 - budget)
        checkpoint()
