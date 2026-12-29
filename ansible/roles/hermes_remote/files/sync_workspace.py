"""Seed a workspace without flooding Ansible output with every transferred filename."""
import subprocess
import sys


def sync(source, destination, exclusions):
    result = subprocess.run([
        '/usr/bin/rsync', '--archive', '--compress', '--safe-links', '--ignore-existing', '--itemize-changes',
        f'--exclude-from={exclusions}',
        '--rsh=ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no',
        source, destination], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f'rsync exit {result.returncode}: {result.stderr[:4000]}')
    return bool(result.stdout.strip())


if __name__ == '__main__':
    try:
        print('changed' if sync(*sys.argv[1:4]) else 'ok')
    except Exception as exc:
        sys.exit(str(exc))
