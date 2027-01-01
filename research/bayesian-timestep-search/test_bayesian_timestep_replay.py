"""Guard the saved four-arm comparison on the public research sampler."""
from pathlib import Path
import sys

import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bayesian_timestep_replay import replay


def test_saved_fits():
    scores, paths = replay()
    assert len(scores) == 61 + 42
    assert paths['bayes-mse'][:19] == paths['bayes-pixel'][:19]
    results = {'coordinate-mse': (33, .10730511849), 'coordinate-pixel': (31, -.15061576590),
               'bayes-mse': (28, .10699104926), 'bayes-pixel': (21, -.08674819702)}
    for label, (slot, value) in results.items():
        path = paths[label]
        assert len(path) == len(set(path)) == 33
        assert path[:5] == paths['coordinate-mse'][:5]
        losses = [scores[k][label.split('-')[1]] for k in path]
        assert losses.index(min(losses)) + 1 == slot
        assert min(losses) == pytest.approx(value, abs=1e-10)

    # Sharing measurements must not give the MSE search extra trials.
    mse, pixel = paths['bayes-mse'], paths['bayes-pixel']
    assert min(scores[k]['mse'] for k in mse[:19]) == pytest.approx(.10732274438, abs=1e-10)
    assert min(pixel[:19], key=lambda k: scores[k]['pixel']) == pixel[0]
    assert pixel[22] not in mse
    assert scores[pixel[22]]['mse'] < min(scores[k]['mse'] for k in mse)
