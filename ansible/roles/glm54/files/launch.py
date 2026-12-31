"""Keep the API key out of Docker metadata and process arguments."""
from pathlib import Path
import re
import sys

from sglang.launch_server import load_plugins, prepare_server_args, run_server


if __name__ == "__main__":
    key = Path("/run/secrets/key").read_text().strip()
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise SystemExit("Invalid GLM service credential")
    load_plugins()
    args = prepare_server_args([*sys.argv[1:], "--api-key", key])
    run_server(args)
