"""Prepare local distribution archives, without uploading or creating a Git repository."""

from __future__ import annotations

from hashlib import file_digest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from prepare import ROOT

FILES = [
    'README.md',
    'STACK.md',
    'Dockerfile',
    '.dockerignore',
    '.gitignore',
    'Makefile',
    'docker-compose.yml',
    'pyproject.toml',
    'uv.lock',
    'alembic.ini',
    'label-definition.json',
    'configs/walk.json',
    'configs/decision.json',
    'configs/holdout.json',
    'frontend/package.json',
    'frontend/package-lock.json',
    'frontend/index.html',
    'frontend/tsconfig.json',
    'frontend/vite.config.ts',
    'frontend/public/mark.svg',
    'frontend/.prettierrc',
    'deployment/stack/mock-response.json',
    'deployment/stack/run.sh',
    'deployment/stack/README.md',
    'deployment/stack/init.sql',
    'deployment/stack/tape.yml',
    'experiment/dataset-manifest.json',
    'experiment/feature-schema.json',
    'experiment/delivery/reports/manual.json',
    'experiment/delivery/mock/request.json',
    'experiment/delivery/mock/response.json',
    'experiment/delivery/mock/contract.md',
    'experiment/rd_compare/early.json',
    'experiment/rd_compare/late.json',
    'loadtest/README.md',
    'experiment/lab21/demo-request.json',
    'experiment/lab21/confirmation.json',
    'experiment/lab21/false_turns.json',
]
MODULES = [
    'aligned_features',
    'audit_rd',
    'audit_final',
    'check_mock',
    'check_period',
    'continuous_data',
    'ds64',
    'decision_study',
    'evaluate',
    'evaluate_continuous',
    'features',
    'fit_continuous',
    'fit_signals64',
    'followup',
    'labels_v1',
    'market_study',
    'mock_receiver',
    'prepare',
    'score_period',
    'signals64',
    'stability_continuous',
    'tf_bars',
    'tf_common',
    'tf_local',
    'tf_models',
    'train',
    'turn_candidate',
    'window64',
    'workflow',
    'manifest_service',
    'reproduce',
    'smoke',
    'higher',
    'feasibility',
    'review_turns',
    'robustness',
    'package240',
]
PATTERNS = [
    'stack/*.py',
    'experiment/turn_range/bundle/*.cbm',
    'experiment/turn_range/bundle/family.json',
    'experiment/turn_range/front.csv',
    'experiment/turn_range/periods.csv',
    'experiment/turn_range/regimes.csv',
    'tests/test_*.py',
    'alembic/**/*.py',
    'frontend/src/**/*.tsx',
    'frontend/src/**/*.css',
    'frontend/src/**/*.ts',
    'frontend/tests/*.ts',
    'monitoring/**/*.yml',
    'monitoring/grafana/dashboards/*.json',
    'deployment/stack/*.py',
    'deployment/stack/minimal.env',
    'deployment/stack/full.env',
    'deployment/stack/demo.env',
    'deployment/stack/testing.env',
    'loadtest/*.py',
    'manifests/*.json',
    'reports/*.md',
    'reports/*.txt',
    'experiment/validation/**/*.json',
    'experiment/validation/**/*.csv',
    'experiment/validation/README.md',
    'experiment/continuous64/*.json',
    'experiment/delivery/*candidate.*',
    'experiment/continuous64/*.cbm',
    'experiment/multiframe/*_direction.cbm',
    'experiment/multiframe/*m_*_turn.cbm',
    'experiment/multiframe/*h_*_turn.cbm',
    'experiment/multiframe/*metrics.json',
    'experiment/multiframe/coverage.json',
]


def build() -> None:
    paths = {Path(p) for p in FILES} | {Path(p + '.py') for p in MODULES}
    for pattern in PATTERNS:
        group = {f.relative_to(ROOT) for f in ROOT.glob(pattern)}
        if not group:
            raise FileNotFoundError(pattern)
        paths.update(group)
    out = ROOT / 'output/defense'
    out.mkdir(parents=True, exist_ok=True)
    source = out / 'source'
    source.mkdir(exist_ok=True)
    weights = {p for p in paths if p.suffix == '.cbm'}
    models = weights | {p for p in paths if p.parts[0] == 'manifests'} | {
        Path('experiment/turn_range/bundle/family.json'),
        Path('experiment/turn_range/front.csv'),
        Path('configs/decision.json'),
    }
    for path in sorted(paths):
        src = ROOT / path
        if not src.is_file() or src.resolve() != src or src.suffix in ('.sqlite', '.pkl', '.gz', '.zip'):
            raise ValueError(path)
        if path not in weights:
            target = source / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(src.read_bytes())
    hashes = []
    for name, group in [('models', models), ('release', paths)]:
        target = out / f'marketscreener-{name}.zip'
        with ZipFile(target, 'w', compression=ZIP_DEFLATED) as z:
            for path in sorted(group):
                z.write(ROOT / path, str(Path('marketscreener') / path))
        with ZipFile(target) as z:
            assert z.testzip() is None and len(z.namelist()) == len(group)
        with target.open('rb') as f:
            hashes.append(file_digest(f, 'sha256').hexdigest() + '  ' + target.name)
    (out / 'SHA256SUMS').write_text('\n'.join(hashes) + '\n')
    print(len(paths), len(weights), hashes)


if __name__ == '__main__':
    build()
