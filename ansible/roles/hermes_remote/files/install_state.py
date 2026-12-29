#!/usr/bin/env python3
"""Check the pinned remote Hermes installation before bootstrapping."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def read_json(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def install_state(source, launcher, revision, repo_url):
    if source.is_symlink() or launcher.is_symlink():
        raise ValueError('Source and launcher must not be symlinks')
    if launcher.exists() and not source.exists():
        raise ValueError('Refusing to overwrite an unrecognized Hermes launcher')
    if source.exists():
        head = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
        origin = subprocess.check_output(['git', '-C', str(source), 'config', '--get', 'remote.origin.url'], text=True).strip()
        if head != revision or origin.rstrip('/') != repo_url.rstrip('/'):
            raise ValueError('Existing source differs from the configured repository or pin; refusing to move it')
        dirty = subprocess.check_output(['git', '--no-optional-locks', '-C', str(source), 'status', '--porcelain'], text=True)
        if dirty.strip():
            raise ValueError('Existing source contains local changes; refusing to run an installer over them')
    marker = read_json(source / '.hermes-bootstrap-complete')
    ready = (marker.get('schemaVersion') == 1 and marker.get('pinnedCommit') == revision
             and launcher.is_file() and os.access(launcher, os.X_OK)
             and (source / '.hermes/bin/hermes').is_file())
    return {'bootstrap_ready': ready}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--launcher', type=Path, required=True)
    parser.add_argument('--repo-url', required=True)
    args = parser.parse_args()
    print(json.dumps(install_state(args.source, args.launcher, args.revision, args.repo_url)))
