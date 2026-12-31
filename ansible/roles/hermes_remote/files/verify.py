"""Read-only authentication and model checks; never prints credentials or response bodies."""
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def get(url, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    request = urllib.request.Request(url, headers=headers)
    # Loopback requests must never send deployment credentials through a proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""


def model(url, key_file, expected, context):
    key = key_file.read_text().strip()
    if not key:
        raise ValueError("Empty model credential")
    status, body = get(url, key)
    if status != 200:
        raise ValueError("Model authentication failed")
    found = next((m for m in json.loads(body)["data"] if m["id"] == expected), None)
    if found is None or int(found.get("max_model_len", 0)) < int(context):
        raise ValueError("Model ID or advertised context does not match the requested configuration")


def idle(url, token_file):
    token = token_file.read_text().strip()
    status, body = get(url.rstrip("/") + "/api/hermes/update/active-work", token)
    if not token or status != 200 or json.loads(body)["count"] != 0:
        raise ValueError("Cannot establish that the Hermes gateway is idle")


def gateway(url, token_file):
    token = token_file.read_text().strip()
    if not token:
        raise ValueError("Empty deployment credential")
    endpoint = url.rstrip("/") + "/api/auth/me"
    status, body = get(endpoint, token)
    if status != 200 or json.loads(body).get("provider") != "session-token":
        raise ValueError("Deployment token was not authenticated")
    for invalid in (None, "invalid-deployment-token"):
        if get(endpoint, invalid)[0] not in (401, 403):
            raise ValueError("Gateway accepted an unauthorized request")


if __name__ == "__main__":
    try:
        if sys.argv[1] == "model":
            model(sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5])
        elif sys.argv[1] == "idle":
            idle(sys.argv[2], Path(sys.argv[3]))
        elif sys.argv[1] == "gateway":
            gateway(sys.argv[2], Path(sys.argv[3]))
        else:
            raise ValueError("Unknown check")
        print("ok")
    except Exception as exc:
        sys.exit(f"Read-only Hermes verification failed ({type(exc).__name__})")
