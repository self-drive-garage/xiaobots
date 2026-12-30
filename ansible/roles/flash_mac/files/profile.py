"""Publish one local Hermes profile without cloning credentials or selecting it."""
import hashlib
from pathlib import Path
import re
import sys
import tempfile

from ruamel.yaml import YAML


NAME = "mistral-flash-local"


def managed_config(body):
    digest = hashlib.sha256(body.encode()).hexdigest()
    return f"# Managed by XiaoBots flash_mac {digest}\n{body}"


def plugin_settings(current):
    # On first use, Hermes appends these two top-level keys to config.yaml.
    # Verify the original managed block before carrying over that suffix.
    match = re.search(r"(?m)^(?:plugins|_default_plugins_installed):", current)
    end = match.start() if match else len(current)
    managed, extra = current[:end], current[end:]
    if managed != managed_config(managed.partition("\n")[2]):
        raise ValueError(f"Refusing to overwrite unmanaged or edited profile {NAME}")
    if extra:
        settings = YAML(typ="safe").load(extra)
        if set(settings) - {"plugins", "_default_plugins_installed"}:
            raise ValueError(f"Refusing to overwrite extra settings in {NAME}")
    return extra


def install(home, body, *, check=False):
    profiles = home / "profiles"
    profile = profiles / NAME
    config = profile / "config.yaml"
    deleted = profiles / ".deleted" / NAME
    if any(p.is_symlink() for p in (home, profiles, deleted.parent, deleted, profile, config)):
        raise ValueError("Refusing redirected Hermes state")
    if deleted.exists():
        raise ValueError("Refusing to recreate a deleted Hermes profile")
    desired = managed_config(body)
    old = None
    if profile.exists():
        if not config.is_file() or config.stat().st_nlink != 1:
            raise ValueError(f"Refusing to take over existing profile {NAME}")
        old = config.read_text()
        extra = plugin_settings(old)
        if extra:
            desired = managed_config(body.rstrip("\n") + "\n") + extra
        if old == desired and config.stat().st_mode & 0o777 == 0o600:
            return False

    if check:
        return True
    profiles.mkdir(mode=0o700, exist_ok=True)
    # Only expose a complete profile to Hermes' directory scanner.
    with tempfile.TemporaryDirectory(dir=profiles, prefix=".flash-mac-") as stage:
        path = Path(stage) / config.name
        path.touch(mode=0o600)
        path.write_text(desired)
        if old is None:
            Path(stage).rename(profile)
        elif profile.is_symlink() or config.is_symlink() or config.read_text() != old:
            raise ValueError("Hermes profile changed during provisioning")
        else:
            path.replace(config)
    return True


if __name__ == "__main__":
    try:
        if sys.argv[2:] not in (["--check"], ["--install"]):
            sys.exit("Choose --check or --install")
        changed = install(Path(sys.argv[1]), sys.stdin.read(), check=sys.argv[2] == "--check")
        print("changed" if changed else "ok")
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
