"""Formats the C++ and Bazel files that Git knows, always with the same tool versions.

bazel run //tools:format
bazel run //tools:format -- --check    changes nothing, fails if a file needs formatting
"""

import os
import subprocess
import sys

from python.runfiles import Runfiles


def tool(name: str) -> str:
    path = Runfiles.Create().Rlocation(os.environ[name])
    if path is None:
        raise FileNotFoundError(name)
    return path


def tracked(*patterns: str) -> list[str]:
    listing = subprocess.run(["git", "ls-files", "-z", *patterns], check=True, stdout=subprocess.PIPE, text=True)
    return [file for file in listing.stdout.split("\0") if os.path.exists(file)]


def main() -> int:
    check = sys.argv[1:] == ["--check"]
    if sys.argv[1:] and not check:
        print(__doc__)
        return 2
    clang_format, buildifier = tool("CLANG_FORMAT"), tool("BUILDIFIER")
    os.chdir(os.environ["BUILD_WORKSPACE_DIRECTORY"])
    commands = [
        [clang_format, *(["--dry-run", "-Werror"] if check else ["-i"]), *tracked("*.cpp", "*.hpp")],
        [buildifier, f"-mode={'check' if check else 'fix'}", "-lint=warn", *tracked("*.bazel", "*.bzl")],
    ]
    return max(subprocess.run(command).returncode for command in commands)


if __name__ == "__main__":
    sys.exit(main())
