"""Exit 1 while starting and 2 on a dead service or unexpected endpoint."""
import http.client
import json
from pathlib import Path
import subprocess
import sys


def check(port, model, key_file, context, node_rank="0"):
    if subprocess.call(["systemctl", "is-active", "--quiet", "glm54.service"]):
        return 2
    if not Path("/run/glm54/id").exists():
        return 1

    def get(path, headers):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
        try:
            client.request("GET", path, headers=headers)
            response = client.getresponse()
            return response.status, response.read()
        finally:
            client.close()

    try:
        if node_rank == "1":
            # SGLang runs only a local health listener on the follower.
            status, _ = get("/health", {})
            return 0 if status == 200 else 1
        key = Path(key_file).read_text().strip()
        status, _ = get("/v1/models", {})
        if status == 503:
            return 1
        if status not in (401, 403):
            return 2
        status, body = get("/v1/models", {"Authorization": "Bearer " + key})
        if status == 503:
            return 1
        if status != 200 or not any(
            entry["id"] == model and int(entry["max_model_len"]) == int(context)
            for entry in json.loads(body)["data"]
        ):
            return 2
    except (OSError, http.client.HTTPException):
        return 1
    except (ValueError, TypeError, KeyError):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(check(*sys.argv[1:]))
