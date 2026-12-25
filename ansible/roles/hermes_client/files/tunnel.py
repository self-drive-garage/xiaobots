"""Adopt matching login forwards and manage missing or changed launchd jobs."""
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile


def config(server, logs, tunnel):
    local, remote = int(tunnel["local"]), int(tunnel["remote"])
    forward = f"127.0.0.1:{local}:127.0.0.1:{remote}"
    args = ["/usr/bin/ssh", "-NT"]
    for option in ("ForwardAgent=no", "BatchMode=yes", "StrictHostKeyChecking=yes",
                   "ConnectTimeout=12", "ExitOnForwardFailure=yes",
                   "ServerAliveInterval=30", "ServerAliveCountMax=3"):
        args.extend(["-o", option])
    return {
        "Label": f"com.samehm.hermes.{tunnel['name']}-tunnel",
        "ProgramArguments": [*args, "-L", forward, server],
        "KeepAlive": True, "RunAtLoad": True, "ThrottleInterval": 30,
        "StandardErrorPath": str(logs / tunnel["log"]),
    }


def ensure(directory, server, logs, tunnel):
    expected = config(server, logs, tunnel)
    label = expected["Label"]
    path = directory / (label + ".plist")
    if path.is_symlink():
        raise ValueError("Refusing to overwrite a symlinked LaunchAgent")
    existing = plistlib.loads(path.read_bytes()) if path.exists() else {}
    if existing:
        args = existing.get("ProgramArguments", [])
        if existing.get("Label") != label or args[:2] != ["/usr/bin/ssh", "-NT"]:
            raise ValueError(f"Refusing to overwrite an unrelated LaunchAgent at {path}")
        # Reuse an older alias only when it resolves to the inventory destination.
        if args[-1] == "blackwells1":
            result = subprocess.run(["/usr/bin/ssh", "-G", "blackwells1"],
                                    text=True, capture_output=True, check=True)
            ssh = dict(line.split(" ", 1) for line in result.stdout.splitlines() if " " in line)
            if f"{ssh.get('user')}@{ssh.get('hostname')}" == server:
                expected["ProgramArguments"][-1] = "blackwells1"
    domain = f"gui/{os.getuid()}"
    service = f"{domain}/{label}"
    ctl = "/bin/launchctl"
    loaded = subprocess.run([ctl, "print", service], capture_output=True).returncode == 0
    if existing == expected and loaded:
        return False
    if existing != expected:
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".ssh-tunnel-")
        try:
            with os.fdopen(fd, "wb") as stream:
                plistlib.dump(expected, stream)
            if loaded:
                subprocess.run([ctl, "bootout", service], check=True)
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    subprocess.run([ctl, "bootstrap", domain, str(path)], check=True)
    return True


if __name__ == "__main__":
    changed = ensure(Path.home() / "Library/LaunchAgents", sys.argv[1], Path(sys.argv[2]),
                     json.loads(sys.argv[3]))
    print("changed" if changed else "ok")
