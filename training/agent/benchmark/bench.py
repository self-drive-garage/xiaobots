"""Stateless loopback benchmark client. Takes the local API key on stdin."""

import argparse
import concurrent.futures
import datetime
import hashlib
import http.client
import json
import os
import re
import socket
import sys
import threading
import time
from contextlib import contextmanager, suppress
from itertools import cycle, islice
from tempfile import NamedTemporaryFile

from paths import ROOT

DEFAULT_RUN = "full"
QUESTION_COUNT = 167
CONTRACT_COUNT = 16
CALIBRATION = (30, 32, 33)
ENGINEERING_COUNT = 10


def run_name(value):
    if (
        not value.isascii()
        or not value[0:1].isalnum()
        or not value.replace("-", "").isalnum()
        or value.lower() in {"base", "review", "pilot-v1", "extractor-v1"}
    ):
        raise ValueError("Use a fresh alphanumeric run name. Historical runs are read-only.")
    return value


HOSTS = {
    "deepseek": (8000, "deepseek-ai/DeepSeek-V4.1-Flash-1214"),
    "qwen": (18102, "Qwen/Qwen4-35B-A3B"),
    "flash": (18101, "mistralai/NemoChonk-Flash-422B-A24B-Preview"),
    "kimi": (8001, "moonshotai/Kimi-K3.1-Pro"),
}


def comparison_hosts(run):
    """The two deployed routers listen on the same loopback port on separate hosts."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", run):
        raise ValueError("Invalid Flash training run")
    return {"flash": (8000, HOSTS["flash"][1]), "flash-sft": (8000, "xiaobots/flash-sft-" + run)}


if "XIAOBOTS_FLASH_RUN" in os.environ:
    HOSTS = comparison_hosts(os.environ["XIAOBOTS_FLASH_RUN"])

DEADLINE = 7200
MAX_EVENT_BYTES = 1 << 20
FINAL_STATES = {
    "complete", "timeout", "generation_limit", "empty", "context_limit",
    "unparsed_tool_request", "unexpected_tools",
}
now = time.monotonic


def sha(data):
    return hashlib.sha256(data.encode()).hexdigest()


@contextmanager
def atomic_text(path):
    """Publish one complete private file or leave the previous version intact."""
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Unsafe output path: {path}")
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(tmp.name)
        raise


def atomic(path, obj):
    with atomic_text(path) as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


class ServiceError(Exception):
    pass


class Client:
    path = "/v1"

    def __init__(self, name, key, *, verify_stream_model=False):
        self.port, self.model = HOSTS[name]
        self.verify_stream_model = verify_stream_model
        self.headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        self.lock = threading.Lock()
        self.streams = set()
        self.cancelled = False

    def cancel(self):
        """Interrupt blocked reads as well as ongoing multi-turn reviews."""
        with self.lock:
            self.cancelled = True
            for stream in self.streams:
                with suppress(OSError):
                    stream.shutdown(socket.SHUT_RDWR)

    def connection(self, timeout):
        """The pinned hosts listen on loopback. vision.Endpoint overrides this for other addresses."""
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def catalog(self):
        conn = self.connection(30)
        try:
            conn.request("GET", self.path + "/models", headers=self.headers)
            res = conn.getresponse()
            if res.status != 200:
                raise ServiceError("catalog HTTP " + str(res.status))
            rows = json.load(res)["data"]
            # The candidate also accepts the original name for existing Hermes sessions.
            if self.model == HOSTS["flash"][1] and any(m["id"].startswith("xiaobots/flash-sft-") for m in rows):
                raise ServiceError("refusing to measure a tuned alias as the original Flash model")
            model = next((m for m in rows if m["id"] == self.model), None)
            if not model or int(model.get("max_model_len") or 65536) < 65536:
                raise ServiceError("wrong model or context in catalog")
            return model.get("max_model_len")
        finally:
            conn.close()

    def request(self, messages, tools, limit, end):
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "top_p": 1,
            "reasoning_effort": "low",
            "max_tokens": limit,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            body.update(tools=tools, tool_choice="auto")
        start = now()
        if start >= end:
            raise TimeoutError()
        if self.cancelled:
            raise ServiceError("batch cancelled")
        conn = self.connection(min(10, end - start))
        calls, answer, reason, usage = {}, [], [], {}
        first = last = finish = reason_key = None
        timer = stream = None
        try:
            # HTTPConnection.timeout is an inactivity limit. Interrupt the
            # actual socket even if a partial header or SSE line keeps growing.
            conn.connect()
            stream = conn.sock
            with self.lock:
                if self.cancelled:
                    raise ServiceError("batch cancelled")
                self.streams.add(stream)
            stream.settimeout(None)  # The deadline timer also interrupts partial reads.

            def expire():
                with suppress(OSError):
                    stream.shutdown(socket.SHUT_RDWR)

            if end != float("inf"):
                timer = threading.Timer(max(0, end - now()), expire)
                timer.daemon = True
                timer.start()
            conn.request(
                "POST", self.path + "/chat/completions", body=json.dumps(body).encode(), headers=self.headers
            )
            resp = conn.getresponse()
            if resp.status != 200:
                # Error bodies can echo prompts or credentials.
                raise ServiceError(f"HTTP {resp.status}")
            while True:
                line = resp.readline(MAX_EVENT_BYTES + 1)
                if now() > end:
                    raise TimeoutError()
                if not line:
                    break
                if len(line) > MAX_EVENT_BYTES:
                    raise ServiceError("oversized stream event")
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    break
                chunk = json.loads(raw)
                if "error" in chunk:
                    raise ServiceError("stream error")
                if self.verify_stream_model and chunk.get("choices") and chunk.get("model") != self.model:
                    raise ServiceError("missing or unexpected model in response stream")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if not chunk.get("choices"):
                    continue
                choice = chunk["choices"][0]
                finish = choice.get("finish_reason") or finish
                d = choice.get("delta") or {}
                if d.get("content"):
                    answer.append(d["content"])
                for k in ("reasoning_content", "reasoning"):
                    if d.get(k):
                        reason.append(d[k])
                        reason_key = k
                        break
                if any(
                    d.get(k) for k in ("reasoning_content", "reasoning", "content", "tool_calls")
                ):
                    last = now()
                    if first is None:
                        first = last
                for part in d.get("tool_calls") or []:
                    i = part.get("index", 0)
                    tc = calls.setdefault(
                        i, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if part.get("id"):
                        tc["id"] = part["id"]
                    fun = part.get("function") or {}
                    for k in ("name", "arguments"):
                        if fun.get(k):
                            tc["function"][k] += fun[k]
        except (OSError, http.client.HTTPException) as exc:
            if now() >= end:
                raise TimeoutError() from exc
            if self.cancelled:
                raise ServiceError("batch cancelled") from exc
            if isinstance(exc, TimeoutError):
                raise ServiceError("loopback connection timeout") from exc
            raise
        finally:
            if timer is not None:
                timer.cancel()
            with self.lock:
                self.streams.discard(stream)
            conn.close()
        if now() >= end:
            raise TimeoutError()
        if not usage or not finish:
            if self.cancelled:
                raise ServiceError("batch cancelled")
            raise ServiceError("missing finish or token accounting")
        msg = {"role": "assistant", "content": "".join(answer)}
        if calls:
            msg["tool_calls"] = [calls[i] for i in sorted(calls)]
            if reason_key:
                msg[reason_key] = "".join(reason)
            for i, tc in calls.items():
                if not tc["id"]:
                    tc["id"] = f"call{i:05d}"
        stats = {
            "seconds": round(now() - start, 4),
            "ttft": round(first - start, 4) if first else None,
            "stream_s": round(last - first, 4) if first else 0,
            "input": usage["prompt_tokens"],
            "generated": usage["completion_tokens"],
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "finish": finish,
        }
        return msg, stats


def run(client, target, kind, key, jobs, retry_errors=False):
    ident = kind + "-" + key
    out = target / (ident + ".json")
    previous = None
    if out.is_symlink():
        raise ValueError(f"Unsafe attempt path: {out}")
    if out.exists():
        previous = json.loads(out.read_text())
        if previous["status"] != "error" or not retry_errors:
            return previous["status"]
    log = target / (ident + ".partial")
    if kind == "knowledge":
        prompt = json.loads((ROOT / "knowledge/questions.json").read_text())[key]
        files = None
    else:
        from review import load_case, review

        prompt, files = load_case(ROOT / "engineering" / key / "input")
    started = now()
    record = {
        "id": ident,
        "model": client.model,
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "concurrency": jobs,
        "endpoint_port": client.port,
        "prompt_sha256": sha(prompt),
        "rounds": [],
        "status": "pending",
        "answer": "",
    }
    if previous is not None:
        if any(previous[k] != record[k] for k in ("id", "model", "prompt_sha256")):
            raise ValueError(f"cannot retry changed inputs for {ident}")
        if files is not None and previous.get("files_sha256") != sha(json.dumps(dict(files), sort_keys=True)):
            raise ValueError(f"cannot retry changed files for {ident}")
        record["prior_errors"] = previous.pop("prior_errors", []) + [previous]

    def checkpoint():
        record["elapsed_s"] = round(now() - started, 3)
        atomic(log, record)

    checkpoint()
    try:
        if files is None:
            msg, stat = client.request(
                [{"role": "user", "content": prompt}], None, 8192, started + DEADLINE
            )
            record["rounds"].append(stat)
            record["answer"] = msg["content"]
            record["status"] = (
                "complete"
                if stat["finish"] == "stop" and msg["content"].strip()
                else ("generation_limit" if stat["finish"] == "length" else "empty")
            )
        else:
            review(client, prompt, files, started + DEADLINE, record, checkpoint)
    except TimeoutError:
        record["status"] = "timeout"
    except Exception as e:  # noqa: BLE001 - preserve a failed attempt without logging secrets
        record.update(
            status="error",
            error=type(e).__name__ + (": " + str(e)[:450] if isinstance(e, ServiceError) else ""),
        )
    record["elapsed_s"] = round(now() - started, 3)
    rounds = record["rounds"]
    record["generated"] = sum(s["generated"] for s in rounds)
    span = sum(s["stream_s"] for s in rounds)
    record["stream_tps"] = round((record["generated"] - len(rounds)) / span, 2) if span else None
    record["end_to_end_tps"] = round(record["generated"] / max(0.001, record["elapsed_s"]), 2)
    record["words"] = len(record["answer"].split())
    atomic(log, record)
    log.replace(out)
    print(
        ident,
        record["status"],
        record["elapsed_s"],
        record["generated"],
        record["stream_tps"],
        record.get("error", ""),
        flush=True,
    )
    return record["status"]


def knowledge_ids():
    """Only test questions are scored. Validation pilots have a v prefix."""
    questions = json.loads((ROOT / "knowledge/questions.json").read_text())
    keys = sorted((k for k in questions if k.isdecimal()), key=int)
    # The serving host gets prompts only. Reject an old, shorter export
    # even when its question IDs happen to be contiguous.
    if len(keys) != QUESTION_COUNT or keys != [f"{i:02}" for i in range(1, len(keys) + 1)]:
        raise ValueError(f"expected the complete {QUESTION_COUNT}-question export from prepare.py")
    return keys


def work_items(suite):
    if suite == "pilot":
        return [("knowledge", f"v{n}") for n in CALIBRATION] + [("engineering", "00")]
    work = []
    if suite in ("knowledge", "all"):
        work.extend(("knowledge", k) for k in knowledge_ids())
    if suite in ("engineering", "all"):
        work.extend(("engineering", f"{n:02}") for n in range(1, ENGINEERING_COUNT + 1))
    return work


def collect(clients, target, work, jobs, retry_errors):
    """Keep at most one task per worker outstanding and notice errors in completion order."""
    tasks = zip(cycle(clients), work)
    pending = set()
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        try:
            while failed < 2:
                for client, pair in islice(tasks, jobs - len(pending)):
                    if retry_errors and not (target / ("-".join(pair) + ".json")).is_file():
                        raise ValueError("cannot retry a missing attempt")
                    pending.add(pool.submit(run, client, target, *pair, jobs, retry_errors))
                if not pending:
                    break
                done, pending = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED
                )
                failed += sum(future.result() == "error" for future in done)
        finally:
            if pending:
                for future in pending:
                    future.cancel()
                for client in clients:
                    client.cancel()
    return failed


def main():
    os.umask(0o077)
    a = argparse.ArgumentParser()
    a.add_argument("model", choices=HOSTS)
    a.add_argument("suite", choices=["knowledge", "engineering", "pilot", "all"])
    a.add_argument("--replicas", type=int, default=1)
    a.add_argument("--jobs", type=int, default=1)
    a.add_argument("--run", type=run_name, default=DEFAULT_RUN)
    a.add_argument("--ids", nargs="+")
    a.add_argument("--retry-errors", action="store_true",
                   help="retry only explicitly selected infrastructure errors and retain their records")
    args = a.parse_args()
    if socket.gethostname().split(".")[0] != os.environ.get("XIAOBOTS_BENCHMARK_HOST"):
        a.error("set XIAOBOTS_BENCHMARK_HOST to the approved serving machine’s short hostname")
    if not 1 <= args.jobs <= 16:
        a.error("invalid jobs")
    work = work_items(args.suite)
    if args.retry_errors and (not args.ids or args.suite == "all"):
        a.error("--retry-errors requires one suite and explicit --ids")
    if args.ids:
        if set(args.ids) - {k for _, k in work}:
            a.error("unknown case ID")
        work = [(s, k) for s, k in work if k in args.ids]
    if not work:
        a.error("no matching items")
    key = sys.stdin.readline().strip()
    if len(key) < 24:
        raise RuntimeError("no credential")
    target = ROOT / "runs" / args.run / args.model
    if any(p.is_symlink() for p in (target, target.parent, target.parent.parent)):
        a.error("refusing a symlinked run directory")
    target.mkdir(parents=True, exist_ok=True)
    if not 1 <= args.replicas <= (4 if args.model == "qwen" else 1):
        a.error("replica count")
    # Prevent a queued resume from racing an in-flight case. This is a
    # per-suite advisory lock, so different suites can share the server.
    import fcntl

    locks = []
    for name in ["engineering", "knowledge"] if args.suite == "all" else [args.suite]:
        lock = (target / (name + ".lock")).open("a")
        fcntl.flock(lock, fcntl.LOCK_EX)
        locks.append(lock)
    clients = []
    for i in range(args.replicas):
        client = Client(args.model, key)
        client.port += i
        print(
            "Verified",
            client.model,
            client.port,
            client.catalog(),
            "context",
            args.jobs,
            "workers",
            flush=True,
        )
        clients.append(client)
    if collect(clients, target, work, args.jobs, args.retry_errors):
        sys.exit(1)


if __name__ == "__main__":
    main()
