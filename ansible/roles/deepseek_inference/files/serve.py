"""Launch SGLang without putting a credential in argv, Docker config or the unit."""
import os
import sys
from pathlib import Path


def main():
    from sglang.launch_server import load_plugins, prepare_server_args, run_server
    from sglang.srt.utils import kill_process_tree

    token = Path("/run/secrets/deepseek").read_text().strip()
    if len(token) != 64 or not token.isalnum():
        raise SystemExit("Invalid DeepSeek endpoint credential")
    load_plugins()
    args = prepare_server_args([*sys.argv[1:], "--api-key", token])
    try:
        run_server(args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
