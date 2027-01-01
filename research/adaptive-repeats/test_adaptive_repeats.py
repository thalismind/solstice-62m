"""research/adaptive-repeats on the CPU: the rule, the copying measure, the commands, and the numbers on the page.
No downloads, no GPU.

    python -m pytest research/adaptive-repeats/test_adaptive_repeats.py -q
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("adaptive_repeats_compare", HERE / "compare.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def runs(weak, rest=(0.10, 0.10), copies=(0.0, 0.0)):
    return {str(s): dict(weak={"500": weak[s] + 0.01, "1000": weak[s]}, rest={"500": rest[s], "1000": rest[s]},
                         copying={"1000": copies[s]}) for s in (0, 1)}


def passes(**arm):
    found = C.rule(dict(even=runs((0.140, 0.142)), loss=runs(**arm)))["loss"]
    return all(ok for _, _, ok in found.values())


def test_a_gain_has_to_beat_the_seed_gap_in_both_seeds():
    assert passes(weak=(0.130, 0.131))
    assert not passes(weak=(0.139, 0.141))             # smaller than the gap between the seeds
    assert not passes(weak=(0.130, 0.1415))            # one seed only
    assert not passes(weak=(0.150, 0.151))             # worse


def test_a_gain_does_not_count_if_the_rest_or_copying_pays_for_it():
    assert not passes(weak=(0.130, 0.131), rest=(0.11, 0.11))
    assert not passes(weak=(0.130, 0.131), copies=(0.2, 0.2))


def test_copying_finds_training_sprites_and_their_mirror_images():
    rng = np.random.default_rng(0)
    sprites = rng.integers(0, 256, (12, 32, 32, 4), dtype=np.uint8)
    sprites[..., 3] = 255
    trained, held, new = sprites[:4], sprites[4:8], sprites[8:]
    assert C.copying(trained, held, trained) == 1
    assert C.copying(trained[:, :, ::-1], held, trained) == 1
    assert C.nearest(new, trained).min() > 50


def test_the_commands_differ_only_in_the_arm(capsys, tmp_path):
    C.main(["train", "my-sprites", "--val-list", "val.txt", "--out", str(tmp_path), "--dry-run"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6 and sum("--adaptive-repeats 1-3" in x for x in lines) == 4
    parser_flags = {w for x in lines for w in x.split() if w.startswith("--")}
    source = (C.ROOT / "train_lora.py").read_text()
    assert all(f'"{f}"' in source for f in parser_flags)


def test_the_page_states_the_published_numbers():
    found, page = C.main(["rule"]), (HERE / "README.md").read_text()
    data = json.loads((HERE / "results/results.json").read_text())
    for arm in C.ARMS:
        pair = [data[arm][s]["weak"]["5000"] for s in "01"]
        assert f"{pair[0]:.4f} / {pair[1]:.4f}" in page
    for arm, conditions in found.items():
        assert not conditions["weak group, last save"][2] and not conditions["weak group, best save"][2]
        assert conditions["rest, last save"][2] and conditions["copying, last save"][2]
    assert found["loss"]["weak group, last save"][0] == pytest.approx([0.0050, 0.0046], abs=5e-5)
