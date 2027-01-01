"""Audit a completed evaluate_shading.py stream and summarize matched edits (stdlib)."""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


SIDE = 32
TERMS = ('baseline', 'graph', 'vector', 'joint', 'graph_only', 'vector_only')
PROBES = ('identity', 'hidden_rgb', 'contour', 'fleck')
# Same defaults as pytest.approx in the harness test; use a symmetric comparison.
TOL = dict(rel_tol=1e-6, abs_tol=1e-12)


def records(lines, label):
    for i, line in enumerate(lines, 1):
        try:
            data = json.loads(line)
            if not isinstance(data, dict):
                raise ValueError
        except ValueError:
            raise ValueError(f'{label} line {i}: expected one JSON object') from None
        yield i, data


def join(manifest, scores):
    expected = {}
    inputs = set()
    issues = defaultdict(list)
    for i, item in records(manifest, 'manifest'):
        source, path = item.get('source'), item.get('path')
        if (not isinstance(source, str) or not source.strip() or type(item.get('native')) is not int
                or item['native'] != SIDE or not isinstance(path, str) or Path(path).suffix.lower() != '.png'):
            raise ValueError(f'manifest line {i}: invalid source, native or PNG path')
        key = source, Path(path).name
        if key in inputs:
            issues['duplicate_input'].append(i)
        inputs.add(key)
        expected[i] = key
    if not expected:
        raise ValueError('empty manifest')

    groups = defaultdict(dict)
    seen = set()
    lines = 0
    for lines, result in records(scores, 'scores'):
        i = result.get('row')
        if type(i) is not int or i not in expected:
            issues['unexpected_score_line'].append(lines)
            continue
        if i in seen:
            issues['duplicate_row'].append(i)
            continue
        seen.add(i)
        source, name = expected[i]
        if result.get('source') != source:
            issues['source_mismatch'].append(i)
        if type(result.get('native')) is not int or result['native'] != SIDE:
            issues['native_mismatch'].append(i)
        if 'error' not in result or 'observed' in result:
            if type(result.get('observed')) is not int or result['observed'] != SIDE:
                issues['observed_mismatch'].append(i)
        groups[source][name] = result
    if len(seen) != len(expected):
        issues['missing_rows'] = sorted(expected.keys() - seen)
    return groups, dict(expected=len(expected), score_lines=lines, unique_expected_rows=len(seen),
                        issues=issues, complete=not issues)


def valid(score):
    return (isinstance(score, dict) and 'error' not in score
            and all(type(score.get(k)) in (int, float) and math.isfinite(score[k])
                    for k in ('loss', 'grad_norm')))


def inspect_rows(rows):
    coverage = Counter(expected=len(rows), row_errors=0, loaded=0, eligible=0, baseline_mismatch=0)
    nulls, missing, errors = Counter(), Counter(), Counter()
    probes = {key: Counter(valid=0) for key in PROBES}
    pairs = {}
    gaps = []
    for name, row in rows.items():
        if 'error' in row:
            coverage['row_errors'] += 1
            continue
        coverage['loaded'] += 1
        cases = row.get('cases')
        good = {}
        for key in (*PROBES, 'swap', 'matched_tint'):
            if not isinstance(cases, dict) or key not in cases:
                missing[key] += 1
                continue
            case = cases[key]
            if case is None:
                nulls[key] += 1
                continue
            bad = [t for t in TERMS if not isinstance(case, dict) or not valid(case.get(t))]
            if bad:
                errors.update(f'{key}.{t}' for t in bad)
                continue
            good[key] = case
            if key in probes:
                counts = probes[key]
                counts['valid'] += 1
                for t in TERMS:
                    counts[t + '_nonzero'] += int(case[t]['loss'] != 0)
                counts['baseline_only'] += int(
                    case['baseline']['loss'] > 0 and
                    case['graph_only']['loss'] == case['vector_only']['loss'] == 0
                )
        if 'swap' not in good or 'matched_tint' not in good:
            continue
        a, b = good['swap'], good['matched_tint']
        x, y = a['baseline']['loss'], b['baseline']['loss']
        gaps.append(abs(x - y))
        if math.isclose(x, y, **TOL):
            pairs[name] = a, b
        else:
            coverage['baseline_mismatch'] += 1
    coverage['eligible'] = len(pairs)
    coverage['unmatched'] = len(rows) - len(pairs)
    return pairs, dict(coverage=coverage, null_edits=nulls, missing_cases=missing, score_errors=errors,
                       max_abs_baseline_gap=max(gaps, default=None), control_losses=probes)


def differences(values):
    deltas = []
    higher = tied = 0
    for a, b in values:
        deltas.append(a - b)
        if math.isclose(a, b, **TOL):
            tied += 1
        elif a > b:
            higher += 1
    n = len(deltas)
    if not n:
        return None
    return dict(median_delta=median(deltas), higher=higher / n, tied=tied / n, lower=(n - higher - tied) / n)


def contrasts(pairs):
    def half_sum(case):
        return (case['graph_only']['loss'] + case['vector_only']['loss']) / 2

    result = {'n': len(pairs)}
    for field in ('loss', 'grad_norm'):
        result[field] = {
            t: differences((a[t][field], b[t][field]) for a, b in pairs) for t in TERMS
        }
    # Norms alone do not determine the norm of the combined gradient.
    result['loss']['half_sum'] = differences((half_sum(a), half_sum(b)) for a, b in pairs)
    return result


def summarize(manifest, scores):
    groups, coverage = join(manifest, scores)
    report = {'coverage': coverage}
    if not coverage['complete']:
        return report  # Never analyze partial or ambiguous inputs.
    report.update(tolerance=TOL, sources={})
    for source, rows in groups.items():
        pairs, stats = inspect_rows(rows)
        stats.update(observed=SIDE, swap_minus_tint=contrasts(pairs.values()))
        report['sources'][source] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('scores', type=Path)
    args = parser.parse_args()
    if args.scores.suffix == '.partial':
        parser.error('refusing partial scores')
    try:
        with args.manifest.open(encoding='utf-8') as manifest, args.scores.open(encoding='utf-8') as scores:
            report = summarize(manifest, scores)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    json.dump(report, sys.stdout, indent=2, allow_nan=False)
    print()
    return 0 if report['coverage']['complete'] else 1


if __name__ == '__main__':
    sys.exit(main())
