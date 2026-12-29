"""Probe the same route as chat without creating a chat or generating tokens."""
import http.client
import json
from pathlib import Path
import secrets
import sys


def probe(port, header, model):
    key = Path("/etc/mistral/api-key").read_text().strip()
    prefix = secrets.token_hex(16)
    client = http.client.HTTPConnection("127.0.0.1", int(port), timeout=5)

    def catalog(session):
        headers = {"Authorization": f"Bearer {key}"}
        if session:
            headers[header] = prefix + session
        client.request("GET", "/v1/models", headers=headers)
        response = client.getresponse()
        if response.status != 200 or model not in [m["id"] for m in json.load(response)["data"]]:
            raise RuntimeError("Model unavailable")
        return response.getheader("X-Mistral-Replica")

    try:
        first = catalog("a")
        again = catalog("a")
        catalog(None)
        second = catalog("b")
        third = catalog("c")
        fourth = catalog("d")
        if ({first, second} != {"flash-0", "flash-1"} or first != again
                or third != first or fourth != second or catalog("a") != first or catalog("b") != second):
            raise RuntimeError("Sessions did not alternate or lost their assigned replica")
        print(first, second, third, fourth)
    finally:
        client.close()


if __name__ == "__main__":
    probe(*sys.argv[1:])
