"""Bounded two-container checker for the supplemental debugging tasks.

Only the checker receives trusted test code. It calls functions on a proxy
'module' over line-delimited JSON. The solution sees each call, never the
assertions, expected values, or checker stdout. Both containers have fresh
writable /tmp directories and no host mounts, network, or GPUs.

Use a POSIX host with a local Linux Docker engine and a trusted, credential-free
image containing Python 3.12 at /opt/venv/bin/python3 and NumPy. Pin the local
image ID. Only use sudo=True if the operator explicitly chooses sudo -n docker.

The interface is by value: finite JSON arguments and results, including
lists for tuples and NumPy arrays. No object handles, pickle, callbacks, or
in-place mutation. An exception in the solution always fails the suite.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import selectors
import subprocess
import sys
import time


class SandboxError(RuntimeError):
    """Infrastructure failed. Do not score or cache this as a candidate error."""


_SECONDS = 12
_MAX_FILES = 32
_INPUT = 256 * 1024
_WIRE = 1024 * 1024
_DIAGNOSTIC = 16 * 1024
_CALLS = 128
_PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY")

_BOOT = r'''
import json, os, sys, tempfile, traceback
import numpy as np

if sys.version_info[:2] != (3, 12) or not __debug__ or os.getuid() == 0:
    raise RuntimeError("expected non-root Python 3.12 with assertions")
os.umask(0o077)
os.chdir(tempfile.mkdtemp(dir="/tmp"))
stream = sys.stdout
sys.stdout = sys.stderr

def emit(text):
    print(text, file=stream, flush=True)

def as_json(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError("solution interface requires JSON values")

def send(value):
    emit(json.dumps(value, default=as_json, allow_nan=False, separators=(",", ":")))

payload = json.loads(sys.stdin.buffer.readline())
emit("READY")
'''

_CANDIDATE = _BOOT + r'''
from pathlib import Path
import importlib.util

for filename, body in payload.items():
    with open(filename, "x", encoding="utf-8") as f:
        f.write(body)
del payload
sys.path.append(os.getcwd())
spec = importlib.util.spec_from_file_location("solution", Path("solution.py"))
module = importlib.util.module_from_spec(spec)
sys.modules["solution"] = module
spec.loader.exec_module(module)
for line in sys.stdin.buffer:
    nonce, name, args, kwargs = json.loads(line)
    result = getattr(module, name)(*args, **kwargs)
    send({"call": nonce, "result": result})
'''

_CHECKER = _BOOT + r'''
import linecache, secrets, types

def invalid(value):
    raise ValueError("nonfinite result")

def finite_float(text):
    value = float(text)
    if not np.isfinite(value):
        invalid(text)
    return value

calls = 0
broken = False
def proxy(name):
    if name.startswith("_"):
        raise AttributeError(name)
    def call(*args, **kwargs):
        global calls, broken
        calls += 1
        try:
            nonce = secrets.token_hex(16)
            send([nonce, name, args, kwargs])
            line = sys.stdin.buffer.readline()
            if not line:
                raise RuntimeError("solution exited without a result")
            obj = json.loads(line, parse_constant=invalid, parse_float=finite_float)
            if type(obj) is not dict or obj.keys() != {"call", "result"} or obj["call"] != nonce:
                raise RuntimeError("invalid solution response")
            return obj["result"]
        except BaseException:
            broken = True
            raise
    return call

mod = types.ModuleType("solution")
mod.__getattr__ = proxy
sys.modules["solution"] = mod
linecache.cache["tests.py"] = (len(payload), None, payload.splitlines(True), "tests.py")
program = compile(payload, "tests.py", "exec")
try:
    exec(program, {"__name__": "__main__"})
    if not calls or broken:
        raise AssertionError("suite did not complete a valid solution call")
except BaseException:
    traceback.print_exc()
    emit("FAIL")
else:
    emit("PASS")
'''


def _payloads(files, tests, image):
    if not isinstance(image, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("expected a pinned Docker image ID")
    if type(files) is not dict or not 1 <= len(files) <= _MAX_FILES or "solution.py" not in files:
        raise ValueError("expected a small file map with solution.py")
    for name, value in files.items():
        if (type(name) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,96}\.(py|md|txt|csv|json)", name)
                or type(value) is not str or "\0" in value):
            raise ValueError("expected flat text files with safe names")
        if name.endswith(".py") and name != "solution.py":
            reserved = getattr(sys, "stdlib_module_names", set()) | {
                "numpy", "json", "os", "sys", "sitecustomize", "usercustomize", "tests", "test", "sandbox",
            }
            if name[:-3] in reserved:
                raise ValueError("reserved Python module name")
    if type(tests) is not str or not tests.strip():
        raise ValueError("expected trusted Python tests")
    data = [json.dumps(item, ensure_ascii=False).encode() + b"\n" for item in (files, tests)]
    if max(map(len, data)) > _INPUT:
        raise ValueError("oversized sandbox payload")
    return data


def _command(docker, image, name, script):
    # Docker may inject proxy URLs with credentials from the CLI's config.
    # Disable both spellings even on hosts with no outbound container network.
    proxies = [f"--env={key}=" for name in _PROXIES for key in (name, name.lower())]
    return [*docker, "run", "--rm", "-i", "--pull=never", "--name", name,
            "--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--no-healthcheck", "--log-driver=none",
            "--cpus=1", "--memory=256m", "--memory-swap=256m", "--pids-limit=16",
            "--ulimit", "nofile=64:64", "--ulimit", "core=0:0", "--ulimit", "fsize=4194304:4194304",
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=16m,mode=1777", "--shm-size=8m",
            "--workdir=/tmp", *proxies, "-e", "HOME=/tmp", "-e", "NVIDIA_VISIBLE_DEVICES=void",
            "-e", "CUDA_VISIBLE_DEVICES=", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "OMP_NUM_THREADS=1",
            "--entrypoint=/opt/venv/bin/python3", image, "-I", "-B", "-u", "-c", script]


def _exchange(workers, data, log):
    """Relay bounded frames without decoding any candidate data on the host."""
    deadline = time.monotonic() + _SECONDS
    ready = [False, False]
    pending = [bytearray(d) for d in data]
    buffers = [bytearray(), bytearray()]
    ended = [False, False]
    verdict = None
    calls = replies = 0
    wire_bytes = 0
    with selectors.DefaultSelector() as events:
        for i, p in enumerate(workers):
            for stream in (p.stdin, p.stdout, p.stderr):
                os.set_blocking(stream.fileno(), False)
                flag = selectors.EVENT_WRITE if stream is p.stdin else selectors.EVENT_READ
                events.register(stream, flag, i)

        def schedule(i):
            stream = workers[i].stdin
            if stream.closed:
                return
            if pending[i]:
                if stream not in events.get_map():
                    events.register(stream, selectors.EVENT_WRITE, i)
            elif ended[1-i]:
                stream.close()

        while events.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if not all(ready):
                    raise SandboxError("grading image startup timed out")
                return "timeout"
            for key, _ in events.select(remaining):
                i, stream = key.data, key.fileobj
                p = workers[i]
                if stream is p.stdin:
                    try:
                        n = os.write(stream.fileno(), pending[i])
                    except BrokenPipeError:
                        events.unregister(stream)
                        stream.close()
                        continue
                    del pending[i][:n]
                    if not pending[i]:
                        events.unregister(stream)
                        schedule(i)
                    continue

                chunk = os.read(stream.fileno(), 16384)
                if not chunk:
                    events.unregister(stream)
                    if stream is p.stdout:
                        if not ready[i]:
                            raise SandboxError("grading container failed before startup")
                        if buffers[i]:
                            return "fail"
                        ended[i] = True
                        schedule(1-i)
                    continue
                if stream is p.stderr:
                    log.extend(chunk)
                    if len(log) > _DIAGNOSTIC:
                        return "output_limit"
                    continue
                wire_bytes += len(chunk)
                if wire_bytes > _WIRE:
                    return "output_limit"
                buffers[i].extend(chunk)
                while b"\n" in buffers[i]:
                    frame, _, buffers[i] = buffers[i].partition(b"\n")
                    if not ready[i]:
                        if frame != b"READY":
                            raise SandboxError("unexpected grading image startup output")
                        ready[i] = True
                        continue
                    if i == 1:
                        if frame in (b"PASS", b"FAIL"):
                            verdict = "pass" if frame == b"PASS" else "fail"
                            continue
                        calls += 1
                        if calls > _CALLS:
                            return "output_limit"
                    else:
                        replies += 1
                        if replies > calls:
                            return "fail"
                    pending[1-i].extend(frame + b"\n")
                    schedule(1-i)

    try:
        codes = [p.wait(timeout=max(0, deadline - time.monotonic())) for p in workers]
    except subprocess.TimeoutExpired:
        return "timeout"
    if codes[1] or verdict is None:
        raise SandboxError("trusted checker ended without a valid verdict")
    return "pass" if verdict == "pass" and codes[0] == 0 else "fail"


def _cleanup(docker, processes, *, interrupted):
    # An attached CLI can die before its container. Reconcile both unique
    # names on any abnormal exit, including when both clients have exited.
    names = [name for name, _ in processes]
    problem = False
    if names and (interrupted or any(p.poll() != 0 for _, p in processes)):
        # A flooded stdout/stderr pipe can otherwise block the Docker CLI
        # while it tries to drain the container's last log messages.
        for _, p in processes:
            for stream in (p.stdin, p.stdout, p.stderr):
                stream.close()
        try:
            result = subprocess.run([*docker, "rm", "-f", *names], stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=8)
            if result.returncode:
                # --rm can win the race with rm -f. Verify disappearance
                # rather than accepting a daemon error as confirmation.
                until = time.monotonic() + 3
                for name in names:
                    while True:
                        check = subprocess.run([*docker, "inspect", "--format", "{{.Name}}", name],
                                               capture_output=True, timeout=3)
                        if check.returncode and any(message in check.stderr.lower()
                                                    for message in (b"no such object", b"no such container")):
                            break
                        if time.monotonic() > until:
                            problem = True
                            break
                        time.sleep(.1)
        except (OSError, subprocess.TimeoutExpired):
            problem = True
    for _, p in processes:
        try:
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                problem = True
                p.kill()
                p.wait(timeout=3)
        except (OSError, subprocess.SubprocessError):
            problem = True
        finally:
            for stream in (p.stdin, p.stdout, p.stderr):
                stream.close()
    if problem:
        raise SandboxError("could not confirm grading container cleanup")


def run_tests(files: dict[str, str], tests: str, image: str, *, hidden: bool, sudo: bool = False) -> dict:
    """Run a trusted import-solution assertion suite against an isolated candidate.

    Return a verdict, redacting all hidden diagnostics. Infrastructure errors
    raise SandboxError. Bad file maps and unpinned images raise ValueError.
    """
    data = _payloads(files, tests, image)
    docker = ["sudo", "-n", "docker"] if sudo else ["docker"]
    token = secrets.token_hex(16)
    processes = []
    status = None
    log = bytearray()
    try:
        for i, script in enumerate((_CANDIDATE, _CHECKER)):
            name = f"marine-interactive-{token}-{i}"
            p = subprocess.Popen(_command(docker, image, name, script), bufsize=0,
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            processes.append((name, p))
        status = _exchange([p for _, p in processes], data, log)
    except (OSError, subprocess.SubprocessError) as error:
        raise SandboxError("could not communicate with the grading runtime") from error
    finally:
        _cleanup(docker, processes, interrupted=status not in ("pass", "fail"))
    output = "" if hidden else log[:_DIAGNOSTIC].decode("utf-8", "replace")
    return {"passed": status == "pass", "status": status, "output": output}
