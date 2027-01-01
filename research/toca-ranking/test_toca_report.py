import numpy as np
import pytest
from toca_report import ARMS, PAGE, control, read, summarize, thin


def test_thin_corners_and_tips():
    mask = np.ones((3, 3), bool)
    assert thin(mask).sum() == 4
    assert thin(np.eye(3, dtype=bool)).sum() == 3
    assert thin(mask[:1]).sum() == 2


def test_toca_matched_report():
    old = control.PAGE
    cases = read(PAGE / 'cases.json')
    result = summarize(cases, read(PAGE / 'manifest.json'), read(old / 'manifest.json'))
    saved = read(PAGE / 'summary.json')
    assert result.keys() == saved.keys()
    assert result['thin'] == saved['thin']
    assert result['median_seconds'] == pytest.approx(saved['median_seconds'], rel=1e-3)
    for arm in ARMS:
        assert result[arm].keys() == saved[arm].keys()
        # XOR means divide integer counts by 16 or 64, so these are exact too.
        for metric in ('xor', 'by_seed_xor', 'lost'):
            assert result[arm][metric] == saved[arm][metric]
        for metric in ('f1', 'mae', 'mse'):
            assert result[arm][metric] == pytest.approx(saved[arm][metric], rel=1e-3)
    recorded = {(v['seed'], v['prompt'], v['arm']): v for v in read(old / 'cases.json')}
    for case in cases:
        for arm in ('protect', 'plain'):
            actual = recorded[case['seed'], case['prompt'], arm]
            assert case[arm]['xor'] == actual['xor']
            for metric in ('f1', 'mae', 'mse'):
                assert case[arm][metric] == pytest.approx(actual[metric], rel=1e-3)
