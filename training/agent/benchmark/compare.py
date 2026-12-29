"""Compare one prompt on the original Flash checkpoint and the deployed adapter."""

import argparse
import json
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from bench import DEADLINE, HOSTS


# Only this fixed program goes on the SSH command line. The prompt travels on stdin.
REMOTE = r"""
import http.client, json, re, secrets, sys, time
from pathlib import Path

def fail(message):
    print(json.dumps({"error": message}))
    sys.exit(1)

job = json.load(sys.stdin)
key = Path("/etc/mistral/api-key").read_text().strip()
if len(key) < 24 or not key.isascii() or not key.isprintable():
    fail("invalid server credential")
headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json",
           "X-Hermes-Affinity": secrets.token_hex(16)}

def request(path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=job["timeout"] if body else 15)
    try:
        conn.request("POST" if body else "GET", path, body, headers)
        response = conn.getresponse()
        if response.status != 200:
            fail("model server HTTP " + str(response.status))
        return json.load(response), response.getheader("X-Mistral-Replica")
    finally:
        conn.close()

catalog, replica = request("/v1/models")
ids = [row["id"] for row in catalog["data"]]
model = job["base"]
if job["candidate"]:
    aliases = [s for s in ids if re.fullmatch(r"xiaobots/flash-sft-[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", s)]
    if len(ids) != 2 or model not in ids or len(aliases) != 1:
        fail("unexpected adapter catalog")
    model = aliases[0]
elif ids != [model]:
    fail("unexpected base catalog")

body = json.dumps(dict(job["request"], model=model)).encode()
start = time.monotonic()
result, served = request("/v1/chat/completions", body)
elapsed = time.monotonic() - start
if served != replica or result["model"] != model:
    fail("model or replica mismatch")
choice = result["choices"][0]
answer = choice["message"]["content"]
if (choice["finish_reason"] != "stop" or not isinstance(answer, str) or not answer.strip()
        or re.search(r"\[/?THINK\]|</?think>", answer, re.I)):
    fail("missing or incomplete final answer")
if key in answer or key in model:
    fail("unsafe response")
print(json.dumps({"model": model, "seconds": elapsed, "answer": answer}))
"""


def ask(host, request):
    command = [
        "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "UpdateHostKeys=no", "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10",
        host, "sudo -n python3 -IB -c " + shlex.quote(REMOTE),
    ]
    job = dict(base=HOSTS["flash"][1], candidate=host == "blackwells1", request=request, timeout=DEADLINE)
    try:
        result = subprocess.run(
            command, input=json.dumps(job), capture_output=True, text=True, timeout=DEADLINE + 60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"{host} comparison failed ({type(exc).__name__})") from None
    try:
        row = json.loads(result.stdout)
    except ValueError:
        raise SystemExit(f"{host} SSH or server error (exit {result.returncode})") from None
    if result.returncode or "error" in row:
        raise SystemExit(f"{host} failed with {row.get('error', 'server error')}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="Question, or pipe it on stdin")
    prompt = parser.parse_args().prompt
    if prompt is None:
        prompt = sys.stdin.read()
    if not prompt.strip():
        parser.error("Provide a nonempty prompt")
    request = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "top_p": 1, "reasoning_effort": "low", "max_tokens": 8192,
    }
    with ThreadPoolExecutor(2) as pool:
        trials = [(host, pool.submit(ask, host, request)) for host in ("blackwells0", "blackwells1")]
        results = [(host, future.result()) for host, future in trials]
    for host, row in results:
        print(f"\n{host}  {row['model']}  {row['seconds']:.2f} s\n\n{row['answer']}")


if __name__ == "__main__":
    main()
