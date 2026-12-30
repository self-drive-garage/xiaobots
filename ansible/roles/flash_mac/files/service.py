"""Start one user-owned DwarfStar job. Never stop a process or replace a different job."""
import os
from pathlib import Path
import plistlib
import re
import socket
import subprocess
import sys
import time

LABEL = "com.xiaobots.mistral-flash"
CTL = "/bin/launchctl"


def config(source, model, port, context, experts):
    return {
        "Label": LABEL,
        "WorkingDirectory": str(source),
        "ProgramArguments": [
            str(source / "ds4-server"), "-m", str(model), "--host", "127.0.0.1",
            # Auto prefill batches reuse SSD reads and shrink if allocation fails.
            "--port", str(port), "--ctx", str(context), "--metal",
            "--ssd-streaming", "--ssd-streaming-cache-experts", str(experts),
        ],
        # A new login should not automatically consume most of the Mac's RAM.
        "RunAtLoad": False,
        "StandardErrorPath": str(source.parent / "server.log"),
        "StandardOutPath": str(source.parent / "server.log"),
    }


def status(service):
    result = subprocess.run([CTL, "print", service], capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else None


def pid(info):
    match = re.search(r"(?m)^\s*pid = (\d+)\s*$", info or "")
    return match[1] if match else None


def ensure(directory, expected, port):
    domain = f"gui/{os.getuid()}"
    service = f"{domain}/{LABEL}"
    path = directory / (LABEL + ".plist")
    log = Path(expected["StandardErrorPath"])
    if log.is_symlink() or (log.exists() and (not log.is_file() or log.stat().st_nlink != 1)):
        raise ValueError("Refusing redirected server log")
    info = status(service)
    if directory.is_symlink() or path.is_symlink():
        raise ValueError("Refusing a redirected LaunchAgent")
    if path.exists() and plistlib.loads(path.read_bytes()) != expected:
        raise ValueError(f"Different LaunchAgent at {path}. Left it unchanged.")
    if info is not None and (not path.exists() or f"path = {path}\n" not in info):
        raise ValueError(f"Unexpected launchd job for {service}")
    if pid(info):
        return False
    with socket.socket() as probe:
        # Match DwarfStar when a previous connection is still in TIME_WAIT.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
        probe.listen(1)
    if not path.exists():
        directory.mkdir(mode=0o700, exist_ok=True)
        with path.open("xb") as stream:
            plistlib.dump(expected, stream)
    if info is None:
        subprocess.run([CTL, "bootstrap", domain, str(path)], check=True)
    subprocess.run([CTL, "kickstart", service], check=True)
    return True


def wait_for_listener(port):
    service = f"gui/{os.getuid()}/{LABEL}"
    for attempt in range(90):
        info = status(service)
        owner = pid(info)
        if owner:
            result = subprocess.run(
                ["/usr/sbin/lsof", "-nP", "-a", "-p", owner, f"-iTCP:{port}", "-sTCP:LISTEN", "-Fn"],
                capture_output=True, text=True,
            )
            if f"n127.0.0.1:{port}" in result.stdout.splitlines():
                return
        elif attempt >= 3 and (not info or "last exit code =" in info):
            break
        time.sleep(2)
    raise RuntimeError("The Flash job did not open its loopback listener. Check server.log.")


if __name__ == "__main__":
    os.umask(0o077)
    source, model = map(Path, sys.argv[1:3])
    port, context, experts = map(int, sys.argv[3:])
    options = config(source, model, port, context, experts)
    changed = ensure(Path.home() / "Library/LaunchAgents", options, port)
    wait_for_listener(port)
    print("changed" if changed else "ok")
