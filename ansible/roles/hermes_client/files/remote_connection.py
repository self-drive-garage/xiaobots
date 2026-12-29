"""Register the gateway using the Hermes registry API while preserving other connections."""
from pathlib import Path
import json
import sys


def register(source, connection_id, label, url, token, *, activate=False):
    if not token:
        raise ValueError("A deployment token is required")
    sys.path.insert(0, str(source))
    from hermes_cli.gateway_connections import find_connection, read_registry, save_connection, store_path

    if store_path().is_symlink():
        raise ValueError("Refusing a redirected connection registry")
    if store_path().exists():
        document = json.loads(store_path().read_text())
        if not isinstance(document, dict) or document.get("version") != 2:
            raise ValueError("Refusing an unrecognized connection registry")
    existing = find_connection(connection_id)
    if existing and (existing.get("kind") != "remote" or existing.get("url") != url):
        raise ValueError("Connection ID belongs to a different endpoint")
    before = read_registry()
    save_connection({"id": connection_id, "kind": "remote", "label": label,
                     "url": url, "authMode": "token", "token": token})
    if activate:
        from hermes_cli.gateway_connections import set_last_used, set_launch_mode, set_primary
        set_primary(connection_id)
        set_last_used(connection_id)
        set_launch_mode("primary")
    return read_registry() != before


if __name__ == "__main__":
    try:
        print("changed" if register(Path(sys.argv[1]), *sys.argv[2:5], sys.stdin.read().strip(),
                                    activate="--activate" in sys.argv[5:]) else "ok")
    except Exception as exc:
        sys.exit(f"Remote connection registration refused ({type(exc).__name__})")
