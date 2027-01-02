"""The rule and the tables of evaluate_union.py, on made-up scores. No downloads, no GPU."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/controlnet")]
pytest.importorskip("evaluate_multi")
import evaluate_union as U  # noqa: E402


def test_the_rule():
    up, none, down = (.1, .05, .2), (0, -.1, .1), (-.1, -.2, -.05)
    assert U.verdict([up, up]) == "clearly better" and U.verdict([down, down]) == "clearly worse"
    assert U.verdict([down, none]) == U.verdict([up, down]) == "no clear difference"
    assert U.verdict([up, up], True) == "clearly worse" and U.verdict([down], True) == "clearly better"
    assert [U.less_is_better(*q) for q in (("inpaint", "join"), ("pose", "apart"), ("line-art", "map1"), ("line-art", "map2"), ("edge", "map"))] == [True, True, False, True, False]


def made_up(tmp_path, tuning, shift):
    who = np.repeat(np.arange(8), 4)
    z = {"whose": json.dumps({"edge": who.tolist(), "line-art": who.tolist()}), "tuning": tuning}
    names = [f"union-1@{s:g}" for s in U.STRENGTHS] if tuning else ["union-1@1", "union-2@1"]
    rng = np.random.default_rng(0)
    for task in ("edge", "line-art"):
        base = rng.uniform(0, .5, 32)
        for name in ("nets", *names):
            for what in ("map", "success"):
                z[f"{task}|{name}|{what}"] = (base + (0 if name == "nets" else shift[task, name])).astype(np.float32)
    np.savez(tmp_path / "x-scores.npz", **z)
    return argparse.Namespace(out=tmp_path / "x")


def test_strengths_and_verdicts(tmp_path, capsys):
    U.table(made_up(tmp_path, True, {(t, f"union-1@{s:g}"): .1 * (s == .8) if t == "edge" else 0 for t in ("edge", "line-art") for s in U.STRENGTHS}))
    assert json.loads((tmp_path / "x-strengths.json").read_text()) == {"edge": .8, "line-art": 1.0}   # a tie: nearest 1
    U.table(made_up(tmp_path, False, {(t, f"union-{n}@1"): .1 if t == "line-art" else -.1 * (n == 1) for t in ("edge", "line-art") for n in (1, 2)}))
    said = capsys.readouterr().out
    assert "Clearly worse in: none | clearly better in: line-art" in said and said.count(": yes") == 2
    U.table(made_up(tmp_path, False, {(t, f"union-{n}@1"): -.1 for t in ("edge", "line-art") for n in (1, 2)}))
    assert "Clearly worse in: edge, line-art" in (said := capsys.readouterr().out) and said.count(": no\n") == 2


def test_strengths_of_the_published_nets():
    who = np.repeat(np.arange(4), 2)
    z = {f"line-art|nets@{a:g},{b:g}|success": np.full(8, .5) for a in U.STRENGTHS for b in U.STRENGTHS}
    assert U.best(z, "line-art", who) == (.6, 1.2)   # a tie: their own
    z["line-art|nets@1,0.8|success"] += .1
    assert U.best(z, "line-art", who) == (1.0, .8)
    a = argparse.Namespace(grid=False, curve=False)
    assert U.baselines("line-art", a, {"line-art": [1, .8]}) == {"nets": [.6, 1.2], "tuned": [1, .8]}
