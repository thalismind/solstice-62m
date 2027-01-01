"""Replay the published prior scores and exercise edge cases with invented JSONL."""
import csv
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_shading import summarize


def scores(base=1, g=0, v=0):
    losses = dict(baseline=base, graph=base+g, vector=base+v, joint=base+(g+v)/2,
                  graph_only=g, vector_only=v)
    return {t: dict(loss=x, grad_norm=2*x) for t, x in losses.items()}


def fixtures(*inputs):
    manifest, results = [], []
    for source, name in inputs:
        meta = dict(source=source, native=32)
        manifest.append(dict(meta, path=f'example/{name}.png'))
        cases = dict(swap=scores(g=3), matched_tint=scores(v=1), identity=scores(0),
                     hidden_rgb=scores(), contour=scores(v=1), fleck=scores())
        results.append(dict(meta, row=len(manifest), observed=32, cases=cases))
    return manifest, results


def report(manifest, results):
    return summarize(map(json.dumps, manifest), map(json.dumps, reversed(results)))


class SummaryTest(unittest.TestCase):
    def test_recorded_prior_results(self):
        root = Path(__file__).resolve().parent
        with (root / 'manifest.jsonl').open() as manifest, (root / 'scores.jsonl').open() as results:
            replay = summarize(manifest, results)
        self.assertEqual(replay, json.loads((root / 'summary.json').read_text()))
        priors = replay['sources']['priors']
        self.assertEqual(priors['coverage'], dict(expected=1000, loaded=1000, row_errors=0,
                                                  eligible=926, baseline_mismatch=74, unmatched=74))
        self.assertFalse(priors['null_edits'] or priors['missing_cases'] or priors['score_errors'])
        paired = priors['swap_minus_tint']
        n = paired['n']
        self.assertEqual(n, priors['coverage']['eligible'])
        expected = {(field, term): result for field in ('loss', 'grad_norm')
                    for term, result in paired[field].items()}
        with (root / 'measurements.csv').open() as table:
            for row in csv.DictReader(table):
                with self.subTest(measure=row['measure'], term=row['term']):
                    result = expected.pop((row['measure'], row['term']))
                    self.assertEqual(int(row['n']), n)
                    self.assertEqual(row['median_swap_minus_tint'], f"{result['median_delta']:.5g}")
                    for key in ('higher', 'tied', 'lower'):
                        self.assertEqual(int(row[key + '_count']) / n, result[key])
                        self.assertEqual(row[key + '_pct'], f'{100 * result[key]:.1f}')
        self.assertFalse(expected)

    def test_ties_medians_and_controls(self):
        m, r = fixtures(('one', 'a'), ('one', 'b'), ('one', 'c'), ('prior', 'a'))
        r[1]['cases']['swap'] = scores(v=1)
        r[2]['cases']['matched_tint'] = scores(g=5)
        r[2]['cases']['fleck'] = None
        r[3]['cases']['swap'] = scores(1.0000001)
        sources = report(m, r)['sources']
        native = sources['one']
        paired = native['swap_minus_tint']
        self.assertEqual(paired['n'], 3)
        self.assertEqual(paired['loss']['graph_only'], dict(median_delta=0, higher=1/3, tied=1/3, lower=1/3))
        self.assertEqual(paired['loss']['baseline']['tied'], 1)
        self.assertNotIn('half_sum', paired['grad_norm'])
        self.assertEqual(native['control_losses']['fleck']['baseline_only'], 2)
        self.assertEqual(native['control_losses']['hidden_rgb']['graph_only_nonzero'], 0)
        self.assertEqual(native['control_losses']['contour']['vector_only_nonzero'], 3)
        self.assertEqual(native['null_edits'], {'fleck': 1})
        self.assertEqual(sources['prior']['swap_minus_tint']['loss']['baseline']['tied'], 1)
        self.assertEqual(sources['prior']['observed'], 32)

    def test_pair_exclusions(self):
        m, r = fixtures(('x', 'a'), ('x', 'b'), ('x', 'c'), ('y', 'a'), ('y', 'b'), ('y', 'c'))
        r[0]['cases'].pop('identity')
        r[1]['cases']['swap']['joint'] = {'error': 'invented'}
        r[2]['cases']['matched_tint'] = scores(2)
        r[3]['cases']['matched_tint'] = None
        r[4]['cases']['matched_tint']['graph']['grad_norm'] = float('inf')
        r[5] = dict(row=6, source='y', native=32, error='load error')
        data = report(m, r)
        text = json.dumps(data, allow_nan=False)
        self.assertNotIn('load error', text)
        self.assertNotIn('.png', text)
        x = data['sources']['x']
        self.assertEqual(x['coverage']['eligible'], 1)
        self.assertEqual(x['missing_cases'], {'identity': 1})
        self.assertEqual(x['score_errors'], {'swap.joint': 1})
        self.assertEqual(x['coverage']['baseline_mismatch'], 1)
        paired = x['swap_minus_tint']
        self.assertEqual(paired['n'], 1)
        self.assertEqual(paired['loss']['half_sum']['median_delta'], 1)
        self.assertEqual(paired['grad_norm']['vector_only']['median_delta'], -2)
        y = data['sources']['y']
        self.assertEqual(y['coverage']['row_errors'], 1)
        self.assertEqual(y['coverage']['unmatched'], 3)
        self.assertEqual(y['score_errors'], {'matched_tint.graph': 1})
        self.assertIsNone(y['swap_minus_tint']['loss']['graph'])

    def test_no_analysis_on_coverage_failure(self):
        m, r = fixtures(('x', 'a'), ('x', 'b'), ('x', 'c'), ('x', 'd'))
        r[0].update(native=16, source='wrong', observed=16)
        r[-1]['row'] = 9
        r[2] = r[1]
        data = report(m, r)
        self.assertNotIn('sources', data)
        issues = data['coverage']['issues']
        self.assertEqual(issues['missing_rows'], [3, 4])
        self.assertEqual(issues['duplicate_row'], [2])
        self.assertEqual(issues['unexpected_score_line'], [1])
        for key in ['native', 'source', 'observed']:
            self.assertEqual(issues[key+'_mismatch'], [1])

    def test_duplicate_input_and_invalid_source(self):
        m, r = fixtures(('x', 'a'), ('x', 'a'))
        coverage = report(m, r)['coverage']
        self.assertFalse(coverage['complete'])
        self.assertEqual(coverage['issues']['duplicate_input'], [2])
        m[0]['source'] = ''
        with self.assertRaises(ValueError):
            report(m, r)


if __name__ == '__main__':
    unittest.main()
