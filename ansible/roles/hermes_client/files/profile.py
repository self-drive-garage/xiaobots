"""Update local Hermes routes without sending existing credentials through Ansible."""
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile

from ruamel.yaml import YAML


def merge(config, patch, path=()):
    """Only the model catalogs of the requested endpoints are replaced."""
    if not isinstance(config, dict) or not isinstance(patch, dict):
        raise ValueError("Expected a YAML mapping for the managed configuration")
    if path and path[0] == "providers" and len(path) == 2:
        # Hermes accepts these aliases and prefers them over base_url.
        if any(config.get(field) and config[field].rstrip("/") != patch["base_url"]
               for field in ("api", "url", "base_url")):
            raise ValueError("A managed provider name already belongs to a different endpoint")
        if config.get("key_cmd") or config.get("enabled") is False:
            raise ValueError("A managed provider has a conflicting authentication or enable setting")
    changed = False
    for key, value in patch.items():
        if (isinstance(value, dict) and key in config and config[key] is not None
                and not (len(path) == 2 and path[0] == "providers" and key == "models")):
            changed |= merge(config[key], value, (*path, key))
        elif key not in config or config[key] != value:
            config[key] = value
            changed = True
    return changed


def update(path, patch):
    if path.is_symlink():
        raise ValueError("Refusing to update a symlink")
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096
    before = path.read_text() if path.exists() else ""
    config = yaml.load(before)
    if config is None:
        config = {}
    if not merge(config, yaml.load(patch)):
        if path.stat().st_mode & 0o777 != 0o600:
            path.chmod(0o600)
            return True
        return False
    output = StringIO()
    yaml.dump(config, output)
    if yaml.load(output.getvalue()) != config:
        raise ValueError("Configuration did not round-trip safely")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".hermes-profile-")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(output.getvalue())
        if path.is_symlink() or (path.read_text() if path.exists() else "") != before:
            raise ValueError("Hermes configuration changed during provisioning")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    try:
        print("changed" if update(Path(sys.argv[1]), sys.stdin.read()) else "ok")
    except Exception as exc:
        # YAML errors can include source lines and secrets.
        sys.exit(f"Could not safely merge the Hermes profile ({type(exc).__name__})")
