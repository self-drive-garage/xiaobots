"""Merge remote-only settings without importing or starting Hermes."""
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile

from ruamel.yaml import YAML


def select_model(document, patch):
    """Switch an existing profile without provisioning the gateway or workspace."""
    previous = document["model"]
    providers = document.setdefault("providers", {})
    model = patch["model"]
    target = model["default"]
    # Retire the superseded picker entry at this endpoint, keeping unrelated providers.
    if providers.get("kimi", {}).get("base_url") == model["base_url"]:
        providers.pop("kimi")
    providers.update(patch["providers"])
    document["model"] = model
    efforts = document.setdefault("agent", {}).setdefault("reasoning_overrides", {})
    efforts.setdefault(target, "low")
    # Hermes looks up model-specific timeouts on the resolved provider ("custom").
    # Preserve explicit settings for this target on subsequent runs.
    overrides = providers.get("custom", {}).get("models", {})
    source = overrides.get(previous["default"], {})
    for key in ("stale_timeout_seconds", "timeout_seconds"):
        if key in source:
            overrides.setdefault(target, {}).setdefault(key, source[key])


def merge(document, patch, *, route_only=False):
    if route_only:
        select_model(document, patch)
    else:
        # A full installation replaces routing tables, including obsolete aliases.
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
        if route_only:
            settings.pop("api_key_env", None)
        settings.update({name: model[name] for name in ("provider", "base_url", "key_env", "api_mode")})
        settings.update(model=model["default"], fallback_chain=[])


def configure(home, patch, *, route_only=False):
    path = home / "config.yaml"
    if home.is_symlink() or path.is_symlink():
        raise ValueError("Refusing redirected Hermes state")
    yaml = YAML()
    yaml.preserve_quotes = True
    before = path.read_text() if path.exists() else ""
    document = yaml.load(before) or {}
    original = StringIO()
    yaml.dump(document, original)
    merge(document, yaml.load(patch), route_only=route_only)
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
        changed = configure(Path(sys.argv[1]), os.environ["HERMES_CONFIG_PATCH"],
                            route_only="--route-only" in sys.argv[2:])
        print("changed" if changed else "ok")
    except Exception as exc:
        # YAML errors can quote unrelated secrets from existing config files.
        sys.exit(f"Remote configuration refused ({type(exc).__name__})")
