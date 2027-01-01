"""Assemble the pinned sources and development data for the Regular comparison in a fresh directory."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / 'ebcec17'
SAMPLER_SHA256 = '8a3a3ce85ad5de54c71fecad0fc60adeca9562e7e455e771989171aa319ef320'


def prepare(dest, *, released=False):
    dest = dest.resolve()
    dest.mkdir(mode=0o700)
    # Paths are repository-relative. Only the test copy uses pytest's discovery names,
    # keeping its imports separate from generate.py in the main repository's test process.
    sources = (HERE / 'sources.sha256').read_text().splitlines()
    development = (HERE / 'development.sha256').read_text().splitlines()
    fresh = (HERE / 'fresh.sha256').read_text().splitlines()
    for line in sources + development + fresh:
        digest, name = line.split()
        source = HERE / Path(name).relative_to('research/solver-search')
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'changed file: {name}')
        if source == HERE / 'solver.patch':
            patch = data
            continue
        if source.is_relative_to(SNAPSHOT):
            # The snapshot is inert until its digest has been checked in this process.
            target = dest / source.relative_to(SNAPSHOT).with_suffix('')
        elif source.parent == HERE / 'checks':
            target = dest / 'tests' / ('test_' + source.name)
        else:
            target = dest / source.relative_to(HERE)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as file:
            file.write(data)

    if released:
        return

    # Do not discover an enclosing checkout, even if the caller chose a directory in runs/.
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(dest.parent))
    for key in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE'):
        env.pop(key, None)
    for flags in (['--check'], []):
        subprocess.run(['git', 'apply', '--no-index', '--whitespace=error', *flags],
                       cwd=dest, env=env, input=patch, check=True)
    if hashlib.sha256((dest / 'generate.py').read_bytes()).hexdigest() != SAMPLER_SHA256:
        raise ValueError('unexpected patched sampler')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--released', action='store_true', help='keep the original CLI for the same-grid comparison')
    args = parser.parse_args()
    prepare(args.destination, released=args.released)
