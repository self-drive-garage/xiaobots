#!/usr/bin/env python3
"""Inspect native receipts and publish an owned Desktop bundle without relaunching it."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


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


def app_stamp(app):
    return read_json(app / 'Contents/Resources/install-stamp.json')


def owned_stamp(stamp):
    return (stamp.get('schemaVersion') == 1 and stamp.get('payload') == 'bootstrap'
            and stamp.get('distribution') == 'desktop-app' and stamp.get('updateMechanism') == 'self')


def valid_app(app, revision):
    stamp = app_stamp(app)
    if not (owned_stamp(stamp) and stamp.get('commit') == revision and stamp.get('dirty') is False
            and (app / 'Contents/MacOS/Hermes').is_file()):
        return False
    return subprocess.run(['/usr/bin/codesign', '--verify', '--deep', '--strict', str(app)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120).returncode == 0


def desktop_running():
    result = subprocess.run(['/usr/bin/pgrep', '-x', 'Hermes'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode not in (0, 1):
        raise ValueError('Cannot determine whether Hermes Desktop is running')
    return result.returncode == 0


def desktop_state(source, destination, revision):
    if source.is_symlink() or destination.is_symlink():
        raise ValueError('Desktop bundle paths must not be symlinks')
    source_ready = valid_app(source, revision)
    # Published Desktop may outlive its build cache. A verified copy is sufficient.
    installed_ready = valid_app(destination, revision)
    if destination.exists() and not owned_stamp(app_stamp(destination)):
        raise ValueError('Existing destination is not an owned bootstrap Desktop app; refusing to replace it')
    return {'source_ready': source_ready, 'installed_ready': installed_ready,
            'desktop_running': destination.exists() and not installed_ready and desktop_running()}


def write_receipt(path, value):
    if path.is_symlink():
        raise ValueError('Receipt must not be a symlink')
    if read_json(path) == value:
        return False
    fd, name = tempfile.mkstemp(prefix='.desktop-receipt-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return True


def install_desktop(source, destination, revision, receipt):
    state = desktop_state(source, destination, revision)
    if not state['installed_ready'] and not state['source_ready']:
        raise ValueError('The source Desktop app is not a verified build of the pin')
    changed = False
    if not state['installed_ready']:
        if state['desktop_running']:
            raise ValueError('Close Hermes Desktop before replacing its app; no process was stopped')
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix='.hermes-desktop-', dir=destination.parent))
        backup = stage / 'previous.app'
        published = False
        try:
            copied = stage / 'Hermes.app'
            subprocess.run(['/usr/bin/ditto', str(source), str(copied)], check=True)
            if not valid_app(copied, revision) or app_stamp(copied) != app_stamp(source):
                raise ValueError('Staged Desktop copy failed verification')
            if desktop_running():
                raise ValueError('Close Hermes Desktop before replacing the app; it started during copying')
            if destination.exists():
                destination.rename(backup)
            try:
                copied.rename(destination)
                published = True
            except BaseException:
                if backup.exists():
                    backup.rename(destination)
                raise
            changed = True
        finally:
            # Preserve a backup if rollback itself failed.
            if published or not backup.exists():
                shutil.rmtree(stage)
    changed = write_receipt(receipt, {'schema_version': 1, 'revision': revision,
                                    'destination': str(destination), 'install_stamp': app_stamp(destination)}) or changed
    return {'changed': changed, 'installed_ready': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['install-state', 'desktop-state', 'desktop-install'])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--launcher', type=Path)
    parser.add_argument('--repo-url')
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    if args.action == 'install-state':
        result = install_state(args.source, args.launcher, args.revision, args.repo_url)
    elif args.action == 'desktop-state':
        result = desktop_state(args.source, args.destination, args.revision)
    elif args.action == 'desktop-install':
        result = install_desktop(args.source, args.destination, args.revision, args.receipt)
    print(json.dumps(result))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        # No credentials are passed to this helper or read by it.
        raise SystemExit(str(error))
