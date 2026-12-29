"""Merge remote-only settings without importing or starting Hermes."""
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile

from ruamel.yaml import YAML


def merge(document, patch):
    # Replace the complete routing tables. Merging nested model keys leaves
    # obsolete credentials, aliases and picker entries reachable.
    for key in ("custom_providers", "model_aliases", "fallback_model", "fallback_providers"):
        document.pop(key, None)
    for key, value in patch.items():
        if key in {"model", "providers"} or not isinstance(document.get(key), dict):
            document[key] = value
        else:
            document[key].update(value)
    model = document["model"]
    for settings in (document.get("auxiliary") or {}).values():
        if not isinstance(settings, dict):
            continue
        settings.pop("api_key", None)
        settings.update({name: model[name] for name in ("provider", "base_url", "key_env", "api_mode")})
        settings.update(model=model["default"], fallback_chain=[])


def configure(home, patch):
    path = home / "config.yaml"
    if home.is_symlink() or path.is_symlink():
        raise ValueError("Refusing redirected Hermes state")
    yaml = YAML()
    yaml.preserve_quotes = True
    before = path.read_text() if path.exists() else ""
    document = yaml.load(before) or {}
    original = StringIO()
    yaml.dump(document, original)
    merge(document, yaml.load(patch))
    output = StringIO()
    yaml.dump(document, output)
    if original.getvalue() == output.getvalue():
        if path.stat().st_mode & 0o777 != 0o600:
            path.chmod(0o600)
            return True
        return False
    if path.is_symlink() or (path.read_text() if path.exists() else "") != before:
        raise ValueError("Configuration changed during provisioning")
    fd, temporary = tempfile.mkstemp(dir=home, prefix=".ansible-config-")
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(output.getvalue())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    try:
        print("changed" if configure(Path(sys.argv[1]), os.environ["HERMES_CONFIG_PATCH"]) else "ok")
    except Exception as exc:
        # YAML errors can quote unrelated secrets from existing config files.
        sys.exit(f"Remote configuration refused ({type(exc).__name__})")
