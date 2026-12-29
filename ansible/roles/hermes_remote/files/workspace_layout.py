"""Classify the workspace and relocate the original XiaoBots checkout in place."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def verify_checkout(path):
    git = path / ".git"
    if path.is_symlink() or git.is_symlink() or not git.is_dir() or (git / "config").is_symlink():
        raise ValueError(f"Expected a standalone Git checkout at {path}")
    root, _ = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel", "--verify", "HEAD"], cwd=path, text=True
    ).splitlines()
    origin = subprocess.check_output(
        ["git", "config", "--local", "--get", "remote.origin.url"], cwd=path, text=True
    ).strip().rstrip("/").removesuffix(".git")
    if Path(root) != path.resolve() or origin not in {
        "git@github.com:self-drive-garage/xiaobots",
        "https://github.com/self-drive-garage/xiaobots",
        "ssh://git@github.com/self-drive-garage/xiaobots",
    }:
        raise ValueError(f"Refusing an unmanaged checkout at {path}")


def move_checkout(source, destination):
    # Reserve an empty destination exclusively. rename replaces only that empty
    # directory on the same filesystem and preserves the entire working tree.
    destination.mkdir(mode=0o700)
    try:
        source.rename(destination)
    except OSError:
        destination.rmdir()
        raise


def gateway_state():
    return subprocess.check_output(
        ["systemctl", "show", "--property=ActiveState", "--value", "hermes-remote.service"], text=True
    ).strip()


def prepare(workspace, *, check=False):
    old, repo = workspace / "xiaobots", workspace / "repo"
    if workspace.is_symlink() or repo.is_symlink():
        raise ValueError("Refusing a redirected workspace or repo")
    if any(os.path.lexists(directory / ".git") for directory in (workspace, *workspace.parents)):
        raise ValueError("The outer workspace must be outside Git")
    if old.is_symlink():
        if os.readlink(old) != "repo" or not repo.is_dir():
            raise ValueError("Invalid legacy checkout link")
    elif old.exists():
        if repo.exists():
            raise ValueError("Both xiaobots and repo exist. Resolve the conflicting checkouts first.")
        verify_checkout(old)
        if (old / ".git/worktrees").exists() or (old / ".git/index.lock").exists():
            raise ValueError("Resolve linked worktrees or pending Git operations before moving the checkout")
        if not check:
            if gateway_state() != "inactive":
                raise ValueError("Finish active work and stop hermes-remote.service before moving the checkout")
            move_checkout(old, repo)
            try:
                old.symlink_to("repo")
            except OSError:
                move_checkout(repo, old)
                raise
        return "migrate"
    if repo.exists():
        verify_checkout(repo)
        return "ready"
    return "seed"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--verify-checkout", action="store_true")
    args = parser.parse_args()
    try:
        if args.verify_checkout:
            verify_checkout(args.path)
        else:
            print(prepare(args.path, check=args.check))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
