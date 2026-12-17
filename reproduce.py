"""Stage a separate CPU run. Training stages never read production weights."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path
from time import monotonic

from prepare import ROOT


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'labels', 'train', 'reproduce', 'walk'])
    p.add_argument('dataset', type=Path)
    p.add_argument('run', type=Path)
    args = p.parse_args()
    archive = args.dataset.resolve()
    dest = args.run.resolve()
    with archive.open('rb') as src:
        if (
            file_digest(src, 'sha256').hexdigest()
            != json.loads((ROOT / 'manifests/dataset-manifest.json').read_text())['sha256']
        ):
            raise ValueError('Expected the original MarketScreener October 2026 ZIP')
    full = args.stage in ('reproduce', 'walk')
    if full or args.stage == 'prepare':
        dest.mkdir(parents=True, exist_ok=False)
        (dest / 'tmp').mkdir()
        for item in [*ROOT.glob('*.py'), ROOT / 'label-definition.json', ROOT / 'alembic.ini']:
            shutil.copy2(item, dest / item.name)
        for sub in ['stack', 'configs', 'manifests', 'alembic']:
            shutil.copytree(ROOT / sub, dest / sub, ignore=shutil.ignore_patterns('__pycache__'))
        (dest / 'experiment/delivery/mock').mkdir(parents=True)
        shutil.copy2(
            ROOT / 'experiment/delivery/mock/request.json', dest / 'experiment/delivery/mock/request.json'
        )
        (dest / 'experiment/feature-schema.json').write_bytes(
            (ROOT / 'experiment/feature-schema.json').read_bytes()
        )
        family = Path('experiment/turn_range')
        shutil.copytree(ROOT / family / 'bundle', dest / family / 'bundle')
        shutil.copy2(ROOT / family / 'front.csv', dest / family / 'front.csv')
        (dest / '.training').touch()
    if dest == ROOT or not (dest / '.training').exists():
        raise RuntimeError('Create a fresh isolated run with make prepare')
    env = dict(os.environ, TMPDIR=str(dest / 'tmp'), OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')

    def run(*cmd: str) -> None:
        start = monotonic()
        subprocess.run([sys.executable, '-u', *cmd], env=env, cwd=dest, check=True)
        print(cmd[0], round(monotonic() - start, 2), 'seconds', flush=True)

    if full or args.stage == 'prepare':
        run('prepare.py', str(archive))
        run('audit_rd.py', str(archive))
    if full or args.stage == 'labels':
        run('continuous_data.py')
    if full or args.stage == 'train':
        folds = ['late', 'w1', 'early', 'w3'] if args.stage == 'walk' else ['late']
        run('workflow.py', *folds)
        run('manifest_service.py')
        run('audit_final.py', str(archive), *folds)
        run('audit_final.py', str(archive))
        run('smoke.py')


if __name__ == '__main__':
    main()
