"""generate_sieved.py redraw loop, on the CPU with stand-in drawing and scoring: only slots at or above the threshold are
redrawn, with fresh seeds; every attempt is kept and logged; unresolved slots go to review/ with their lowest-scoring
attempt; invalid scores stop the run instead of passing a sprite.

    python -m pytest tests/test_generate_sieved.py -q
"""
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate_sieved as GS  # noqa: E402


def draw_into(calls):
    def draw(texts, seeds):
        calls.append((texts, seeds))
        return [Image.new("RGBA", (32, 32), (s, 0, 0, 255)) for s in seeds]
    return draw


def scores_from(batches):
    batches = iter(batches)
    return lambda paths: (next(batches), [None] * len(paths))


def test_only_high_scores_are_redrawn(tmp_path):
    calls = []
    out = tmp_path / "run"
    review = GS.redraw(["a", "b", "a"], out, draw_into(calls), scores_from([[.1, .95], [.98], [.4, .99]]),
                       seed=7, threshold=.95, retries=1, pack=2, log=lambda *_: None)
    # attempt 0: slots 0, 1 then 2; attempt 1 redraws slots 1 and 2 with seeds offset by the slot count
    assert calls == [(["a", "b"], [7, 8]), (["a"], [9]), (["b", "a"], [11, 12])]
    rows = [json.loads(line) for line in (out / "attempts.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["passed", "retry", "retry", "passed", "review"]
    assert all((out / r["file"]).is_file() for r in rows)
    assert len(list((out / "attempts").iterdir())) == 5
    for slot, folder, winner in [(0, "passed", 0), (1, "passed", 3), (2, "review", 2)]:
        assert (out / folder / f"{slot:06d}.png").read_bytes() == (out / rows[winner]["file"]).read_bytes()
    assert [r["slot"] for r in review] == [2]
    assert review[0]["best_attempt"] == 0 and review[0]["file"] == "review/000002.png"
    assert [(a["seed"], a["score"]) for a in review[0]["attempts"]] == [(9, .98), (12, .99)]
    assert [json.loads(line) for line in (out / "review.jsonl").read_text().splitlines()] == review


def test_retries_zero_only_scores(tmp_path):
    calls = []
    review = GS.redraw(["a", "b"], tmp_path / "run", draw_into(calls), scores_from([[.2, .97]]),
                       retries=0, log=lambda *_: None)
    assert len(calls) == 1 and [r["slot"] for r in review] == [1]


def test_output_must_be_new(tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        GS.redraw(["a"], tmp_path / "run", draw_into([]), scores_from([[.1]]), log=lambda *_: None)


@pytest.mark.parametrize("values", [[], [float("nan")], [1.2], [-0.1]])
def test_invalid_scores_stop_the_run(tmp_path, values):
    with pytest.raises(ValueError, match="invalid Sieve"):
        GS.redraw(["a"], tmp_path / "run", draw_into([]), scores_from([values]), retries=0, log=lambda *_: None)


def test_scorer_uses_rank_loader_and_mirror(tmp_path):
    class FakeRank:
        def load_sprite(self, path):
            return Image.open(path).getpixel((0, 0))[0] * 1.0, "warn" if "b" in path.name else None

        def score(self, model, x, mirror=False):
            return x / 255 + (0.5 if mirror else 0)

    for name, red in (("a.png", 51), ("b.png", 102)):
        Image.new("RGBA", (32, 32), (red, 0, 0, 255)).save(tmp_path / name)
    scores, warnings = GS.sieve_scorer(FakeRank(), None, mirror=True)([tmp_path / "a.png", tmp_path / "b.png"])
    assert scores.tolist() == pytest.approx([.7, .9]) and warnings == [None, "warn"]
