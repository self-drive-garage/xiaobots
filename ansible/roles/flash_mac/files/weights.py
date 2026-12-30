"""Stage the DwarfStar Flash quant using the same resumable transfer as the native model."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys

# This helper runs locally from the checkout, never on the Blackwell hosts.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "mistral_model" / "files"))
from download_model import fingerprint, provision

BASE_URL = "https://huggingface.co/antirez/mistral-5-flash-gguf/resolve/f3639b3daa3608f55d69946f167ae776253a96f5/"
WEIGHT = {
    "path": "NemoChonk-Flash-422B-A24B-Preview-Q8_0-TQ2-TQ2_5-layer.gguf",
    "size": 143609595264,
    "algorithm": "sha256",
    "digest": "95aef41ac83616e5e6bc51611539b3a4a114448b9f9ac4dbfef3e16db35a45c2",
}


def stage(root):
    model = root / WEIGHT["path"]
    partial = root / ".partial"
    part = partial / model.name
    receipt = root / ".flash-verified.json"
    if partial.is_symlink() or any(p.is_symlink() or (p.exists() and not p.is_file())
                                  for p in (model, part, receipt)):
        raise ValueError("Refusing redirected or non-file model paths")
    # Avoid re-reading 134 GiB on each play. Any file change invalidates the receipt.
    if model.exists() and model.stat().st_size == WEIGHT["size"] and receipt.exists():
        expected = json.dumps([WEIGHT["digest"], fingerprint(model)])
        if receipt.read_text() == expected:
            return {"changed": False, "path": str(model)}
    if not model.exists():
        remaining = WEIGHT["size"] - (part.stat().st_size if part.exists() else 0)
        if shutil.disk_usage(root).free < remaining + 10 * 1024**3:
            raise ValueError("Need room for the remaining Flash download plus 10 GiB")
    partial.mkdir(mode=0o700, exist_ok=True)
    provision(root, WEIGHT, BASE_URL)
    model.chmod(0o600)
    receipt.write_text(json.dumps([WEIGHT["digest"], fingerprint(model)]))
    return {"changed": True, "path": str(model)}


if __name__ == "__main__":
    os.umask(0o077)
    directory = Path(sys.argv[1])
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(stage(directory)))
    finally:
        os.close(fd)
