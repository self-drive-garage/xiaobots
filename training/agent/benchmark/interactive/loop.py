"""Bounded debugging sessions. A model only sees in-memory case files and public test feedback."""
import hashlib
import json
import time

from bench import ServiceError, atomic, now
import review
from vision import need, read

LIMITS = dict(rounds=10, calls=18, generated=8192, per_turn=3072, seconds=1200,
              tool_bytes=14500, source_bytes=8000, context=32768)
TOOLS = [
    review.schema("list_files", "List available case files.", {}, []),
    review.schema("read_file", "Read a file with line numbers.", {"path": review.PATH}, ["path"]),
    review.schema("search", "Find literal text across files.", {"query": {"type": "string"}}, ["query"]),
    review.schema("write_solution", "Replace solution.py with complete Python source, without markdown.",
                  {"source": {"type": "string"}}, ["source"]),
    review.schema("run_tests", "Execute the current solution against the public checks in isolation.", {}, []),
]
ARGS = {tool["function"]["name"]: set(tool["function"]["parameters"]["required"]) for tool in TOOLS}
INSTRUCTIONS = """Repair the marine robotics defect below using the available tools.
Use read_file to inspect solution.py and the case evidence. Reproduce the failure with run_tests on the original
before writing a fix in a later turn. Only solution.py can change. Keep the public API.
The public checks are available as public_tests.py. Additional regression tests are private.
The runner calls pure functions. There is no network or repository access. Do not hardcode examples.
After an edit, run_tests, inspect feedback and revise as needed. End with a short explanation of
the defect, the fix, and what you verified. No source code is needed in your final response.
You have 10 tool rounds, 18 calls in total and 8192 generated tokens including the final answer.
Operations within a single turn run in order. Use the tools to make the change.

"""


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def normalize(msg, turn):
    """Keep only public text and actions. Generate legal, unique Mistral call IDs for replay."""
    result = dict(role="assistant", content=msg.get("content") or "")
    if msg.get("tool_calls"):
        result["tool_calls"] = [dict(id=f"M{turn:04d}{n:04d}", type="function",
                                     function={k: tc["function"][k] for k in ("name", "arguments")})
                                for n, tc in enumerate(msg["tool_calls"])]
    return result


def probe(client):
    # The random-looking response is supplied only by the tool. No case data in this probe.
    messages = [dict(role="user", content="Call list_files exactly once. Then return just the listed filename.")]
    msg, first = client.request(messages, TOOLS[:1], 1024, now() + 240)
    action = normalize(msg, 1)
    calls = action.get("tool_calls", [])
    need(len(calls) == 1 and calls[0]["function"]["name"] == "list_files"
         and json.loads(calls[0]["function"]["arguments"] or "{}") == {}
         and first["finish"] in ("stop", "tool_calls"), "tool probe failed")
    value = "depth_38172.csv"
    messages.extend([action, dict(role="tool", content=value, tool_call_id=calls[0]["id"])])
    msg, last = client.request(messages, TOOLS[:1], 1024, now() + 240)
    need(last["finish"] == "stop" and not msg.get("tool_calls") and
         (msg.get("content") or "").strip().strip("~" + chr(96) + "\"' ") == value, "tool feedback probe failed")
    return [first, last]


def perform(case, s, name, args, runner):
    turn = len(s["turns"])
    files = dict(case["files"], **{"solution.py": s["source"], "public_tests.py": case["public"]})
    if name not in ARGS or set(args) != ARGS[name] or not all(isinstance(v, str) for v in args.values()):
        return "Invalid tool or arguments."
    if name == "write_solution":
        src = args["source"]
        if not src.strip() or len(src.encode()) > LIMITS["source_bytes"] or "\x00" in src:
            return "Use nonempty Python source up to 8000 UTF-8 bytes."
        if src == s["source"]:
            return "Unchanged."
        s["edits"].append(turn)
        s["source"] = src
        s["tested"] = False
        return "Updated solution.py."
    if name == "run_tests":
        result = runner({"solution.py": s["source"]}, case["public"], hidden=False)
        passed = result["passed"]
        s["public"].append(dict(turn=turn, edit=len(s["edits"]), status=result["status"], passed=passed))
        s["tested"] = True
        return ("PASS" if passed else "FAIL") + "\n" + result["output"]
    reply = review.operate(files, name, args)
    if name == "read_file" and reply != "No such file":
        path = args["path"].removeprefix("./").strip("/")
        if path in files:
            s["reads"].setdefault(path, turn)
    return reply


def receive(client, s):
    enabled = (len(s["turns"]) < LIMITS["rounds"] and s["calls"] < LIMITS["calls"]
               and s["bytes"] < LIMITS["tool_bytes"])
    cap = min(LIMITS["per_turn"], LIMITS["generated"] - s["tokens"])
    try:
        msg, stats = client.request(s["messages"], TOOLS if enabled else None, cap,
                                    now() + LIMITS["seconds"] - s["seconds"])
    except TimeoutError:
        s["status"] = "timeout"
        return
    if (type(stats.get("input")) is not int or stats["input"] < 0
            or type(stats.get("generated")) is not int or not 0 <= stats["generated"] <= cap):
        raise ServiceError("invalid usage accounting")
    action = normalize(msg, len(s["turns"]) + 1)
    s["turns"].append(stats)
    s["tokens"] += stats["generated"]
    s["messages"].append(action)
    calls = action.get("tool_calls", [])
    if stats["input"] + stats["generated"] > LIMITS["context"]:
        s["status"] = "context_limit"
    elif stats["finish"] == "length" or s["tokens"] > LIMITS["generated"]:
        s["status"] = "generation_limit"
    elif stats["finish"] not in ("stop", "tool_calls"):
        s["status"] = "unexpected_finish"
    elif not calls:
        answer = action["content"].strip()
        s["status"] = "submitted" if answer and stats["finish"] == "stop" else "empty"
        if any(marker in answer for marker in ("[TOOL_CALLS]", "<tool_call>", "<|tool_call")):
            s["status"] = "unparsed_call"
    elif not enabled or len(calls) + s["calls"] > LIMITS["calls"]:
        s["status"] = "tool_limit"
    else:
        try:
            for call in calls:
                f = call["function"]
                args = json.loads(f["arguments"] or "{}")
                json.dumps(args, ensure_ascii=False, allow_nan=False).encode()
                if not isinstance(args, dict) or f["name"] not in ARGS:
                    raise ValueError()
                f["arguments"] = json.dumps(args, ensure_ascii=False)
        except (ValueError, RecursionError):
            s["status"] = "malformed_call"
            return
        s["pending"] = list(calls)


def operation(case, s, runner):
    call = s["pending"][0]
    f = call["function"]
    reply = perform(case, s, f["name"], json.loads(f["arguments"]), runner)
    s["calls"] += 1
    s["pending"].pop(0)
    limit = min(4000, LIMITS["tool_bytes"] - s["bytes"])
    if len(reply.encode()) > limit:
        reply = (reply.encode()[:max(0, limit - 15)].decode(errors="ignore") + "\n[truncated]") if limit >= 15 else ""
    s["bytes"] += len(reply.encode())
    if not s["pending"] and (len(s["turns"]) >= LIMITS["rounds"] or s["calls"] >= LIMITS["calls"]
                             or s["bytes"] >= LIMITS["tool_bytes"]):
        reply += "\nTool access has ended. Give your final answer now."
    s["messages"].append(dict(role="tool", tool_call_id=call["id"], content=reply))


def metrics(case, s):
    edits, public = s["edits"], s["public"]
    changed = s["source"] != case["files"]["solution.py"]
    first = edits[0] if edits else 0
    inspected = s["reads"].get("solution.py", first) < first
    reproduced = any(not t["passed"] and t["turn"] < first for t in public)
    retested = bool(edits and s["tested"] and public[-1]["passed"])
    revised = any(0 < t["edit"] < len(edits) and not t["passed"] and
                  t["turn"] < edits[t["edit"]] for t in public)
    functional = changed and s["final_public"] and s["hidden"]["passed"]
    verified = functional and s["status"] == "submitted" and inspected and reproduced and retested
    return dict(case=case["id"], domain=case["domain"], status=s["status"], verified=verified,
                functional=functional, inspected=inspected, reproduced=reproduced, retested=retested,
                revised=revised, edits=len(edits), public=s["final_public"], hidden=s["hidden"]["status"],
                calls=s["calls"], turns=len(s["turns"]), tokens=s["tokens"], seconds=round(s["seconds"], 3))


def episode(client, case, path, identity, runner):
    """Commit each response before executing it, and each tool result before the next request."""
    binding = dict(identity=identity, fixture=fingerprint(case))
    if path.exists() or path.is_symlink():
        s = read(path)
        need(s["binding"] == binding and not path.is_symlink(), "session identity changed")
    else:
        s = dict(binding=binding, messages=[dict(role="user", content=INSTRUCTIONS + case["task"])],
                 turns=[], tokens=0, seconds=0, calls=0, bytes=0, pending=[], source=case["files"]["solution.py"],
                 edits=[], reads={}, public=[], tested=False, status="active")
        atomic(path, s)
    while s["status"] == "active":
        start = now()
        if s["seconds"] >= LIMITS["seconds"]:
            s["status"] = "timeout"
        elif s["pending"]:
            operation(case, s, runner)
        elif s["tokens"] >= LIMITS["generated"]:
            s["status"] = "generation_limit"
        else:
            receive(client, s)
        s["seconds"] += now() - start
        if s["seconds"] > LIMITS["seconds"]:
            s["status"] = "timeout"
        atomic(path, s)
    files = {"solution.py": s["source"]}
    if "final_public" not in s:
        s["final_public"] = (s["public"][-1]["passed"] if s["tested"] else
                             runner(files, case["public"], hidden=False)["passed"])
        atomic(path, s)
    if "hidden" not in s:
        result = runner(files, case["hidden"], hidden=True)
        s["hidden"] = {k: result[k] for k in ("status", "passed")}
        s["finished"] = int(time.time())
        atomic(path, s)
    return metrics(case, s)
