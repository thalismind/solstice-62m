"""Run the solver-search checks in a fresh process, never against the installed sampler."""
import os
from pathlib import Path
import subprocess
import sys


def test_solver_search(tmp_path):
    tree = tmp_path / 'tree'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HOME=str(tmp_path / 'hub'), XDG_CACHE_HOME=str(tmp_path / 'cache'), TMPDIR=str(tmp_path),
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTHONDONTWRITEBYTECODE='1')
    for key in ('PYTHONPATH', 'PYTEST_ADDOPTS', 'PYTEST_PLUGINS'):
        env.pop(key, None)
    subprocess.run([sys.executable, Path(__file__).with_name('prepare.py'), tree], env=env, check=True)
    subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--confcutdir=.',
                    *sorted(Path('tests') / f'test_{p.name}' for p in Path(__file__).with_name('checks').glob('*.py'))],
                   cwd=tree, env=env, check=True)


def test_development_comparison():
    import hashlib
    import json
    import runpy

    page = Path(__file__).resolve().parent
    data = page / 'data'
    profiles = json.loads((page.parents[1] / 'regular_sampling.json').read_text())
    means, contrasts = runpy.run_path(str(page / 'compare.py'))['compare']()
    for budget, steps, lower, pairs in [(19, 11, 30, 103), (15, 9, 28, 97)]:
        directory = data / str(budget)
        for split in ('calibration', 'validation'):
            assert len(means[budget, split]) == 15
            assert sum(k[:2] == (budget, split) for k in contrasts) == 66
            assert contrasts[budget, split, 'dss_times', 'fixed_dss_times']['pairs_equal'] == 128
        effect = contrasts[budget, 'validation', 'bns_fitted', 'fitted']
        assert (effect['prompts_lower'], effect['pairs_lower']) == (lower, pairs)
        assert all(x < 0 for k, x in effect.items() if k.endswith('_mean'))
        grid = directory / 'grid.json'
        for name in ('bns_uniform', 'bns_fitted', 'dss_times', 'dss_coefficients', 'dss_joint'):
            fit = json.loads((directory / (name + '.json')).read_text())
            assert fit['evaluations_per_sprite'] == budget and fit['steps'] == steps
            assert fit['deterministic_checkpoint'] and fit['updates'] == 320
            for split, prefix in [('validation', 'validation'), ('calibration', 'dev')]:
                assert hashlib.sha256((data / (split + '.txt')).read_bytes()).hexdigest() == fit[prefix + '_sha256']
                score = fit[prefix + '_mse']['bns' if name.startswith('bns_') else name]
                assert abs(score - means[budget, split][name]) < 2e-8
            if name == 'bns_fitted':
                assert fit['grid_sha256'] == hashlib.sha256(grid.read_bytes()).hexdigest()
                assert fit['timesteps'] == json.loads(grid.read_text())['timesteps']
            if name.startswith('bns_'):
                profile = profiles[str(steps)][name.removeprefix('bns_')]
                assert all(profile[k] == fit[k] for k in ('timesteps', 'rows'))
