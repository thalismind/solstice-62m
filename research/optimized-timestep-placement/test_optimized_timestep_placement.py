"""Time placement search, matched forwards and JSON replay. CPU only, no downloads."""
import csv
import json
from functools import partial
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "tests"), str(ROOT)]
import reporting as R
import sheets
import fit_timesteps as F  # noqa: E402
import generate as G  # noqa: E402
from test_generate_many import FakeEncoder, RowBackend  # noqa: E402


@pytest.fixture(autouse=True)
def no_hash_cache(monkeypatch):
    monkeypatch.setattr(G, "file_sha256", partial(G.file_sha256, cache=None))


class Backend:
    device = torch.device("cpu")
    self_cond = False
    guided = True
    sampler = "euler"
    steps = 2

    def __init__(self, teacher=False):
        self.teacher = teacher
        self.calls = []

    def call(self, x, t, condition, guidance, sc=None):
        self.calls.append((t, x.clone()))
        # Euler integrates t^2 over [1,0] with a single interior point at u as 1-u+u^3.
        # The teacher agrees exactly at u=.625, reachable on the second sweep.
        v = 1 - .625 + .625 ** 3 if self.teacher else t ** 2
        return torch.full_like(x, v)


def test_search_fits_independent_knots_and_keeps_uniform_on_ties():
    def score(grid):
        return (grid[1] - .875) ** 2 + (grid[2] - .375) ** 2

    grids, stats = F.fit_grid(score, 4, "euler", True, 4., [.8, 1.25], 2)
    assert stats["dev_mse"]["fitted"] < min(stats["dev_mse"]["uniform"], stats["dev_mse"]["shifted"])
    assert grids["fitted"][1] > .75 and grids["fitted"][2] < .5
    assert grids["fitted"] == F.fit_grid(score, 4, "euler", True, 4., [.8, 1.25], 2)[0]["fitted"]
    grids, _ = F.fit_grid(lambda _: 0., 4, "euler", True, 4., [.8, 1.25], 2)
    assert grids["fitted"] == grids["uniform"]


def test_reject_fixed_grid_bns(capsys):
    with pytest.raises(SystemExit) as exc:
        F.main(["--sampler", "bns"])
    assert exc.value.code == 2 and "invalid choice: 'bns'" in capsys.readouterr().err
    with pytest.raises(ValueError, match="free-grid"):
        F.fit_grid(lambda _: 0., 9, "bns", False, 4., [], 1)


@pytest.mark.parametrize("sampler", F.FREE_GRID_SAMPLERS)
@pytest.mark.parametrize("guidance", [1., 4.])
def test_regular_search_matches_uniform_real_calls(sampler, guidance):
    backend = Backend()
    backend.guided = False
    c, u = FakeEncoder().encode("a key")
    uniform = G.sample(backend, c, u, 4, guidance, 3, sampler)
    count = len(backend.calls)

    def score(times):
        backend.calls.clear()
        result = F.sample(backend, c, u, 4, guidance, 3, sampler, timesteps=times)
        assert len(backend.calls) == count
        if times == [1., .75, .5, .25, 0.]:
            assert torch.equal(result, uniform)
        return sum(times)

    _, stats = F.fit_grid(score, 4, sampler, False, guidance, [.2, 2.], 1)
    assert stats["evaluations_per_sprite"] == count


@pytest.mark.parametrize("times", [None, [1, 0], [1, .5, .1], [.9, .5, 0], [1, 0, 0], [1, True, 0],
                                   [1, float("nan"), 0], [1, float("inf"), 0], [1, "0.5", 0], [1, 1 - 1e-9, 0]])
def test_invalid_grid(times):
    with pytest.raises(ValueError, match="timesteps"):
        F.validate_timesteps(times, 2, "euler", True, 4.)


def test_reject_cfg_budget():
    with pytest.raises(ValueError, match="CFG calls"):
        F.validate_timesteps([1, .9, 0], 2, "heun", False, 4.)


def test_fit_cli(tmp_path, monkeypatch):
    student, teacher = Backend(), Backend(teacher=True)
    checkpoint = tmp_path / "student.safetensors"
    reference = tmp_path / "teacher.safetensors"
    checkpoint.write_bytes(b"student")
    reference.write_bytes(b"teacher")
    monkeypatch.setattr(G, "make_backend", lambda path, *args: teacher if path == reference else student)
    monkeypatch.setattr(G, "TextEncoder", FakeEncoder)
    dev, held, output = (tmp_path / name for name in ("dev.txt", "held.txt", "times.json"))
    dev.write_text("a key\na lock\na flask\n")
    held.write_text("a cat\n")
    argv = [str(checkpoint), "--reference", str(reference), "--prompts-file", str(dev),
            "--pack", "2", "--seeds", "1", "2", "--shifts", "0.5", "--output", str(output), "--device", "cpu"]
    F.main(argv + ["--held-out-prompts", str(held), "--held-out-seeds", "3"])
    data = json.loads(output.read_text())
    times = data["timesteps"]
    assert times == [1., .625, 0.]
    assert data["dev_mse"]["fitted"] < 1e-12 and data["held_out_mse"]["fitted"] < 1e-12
    # Two packs x two seeds plus one held-out pack. Teacher is never rerun per candidate.
    assert len(teacher.calls) == 5 * teacher.steps
    for candidate in range(data["candidates"]):
        for i in range(4):
            assert torch.equal(teacher.calls[2 * i][1], student.calls[2 * (4 * candidate + i)][1])
    for extra in (["--held-out-prompts", str(dev), "--held-out-seeds", "3"],
                  ["--held-out-prompts", str(held), "--held-out-seeds", "1"]):
        with pytest.raises(SystemExit):
            F.main(argv + extra)


def test_packed_noise_matches_public_sampler():
    backend = RowBackend()
    c, u = FakeEncoder().encode_many(["mock", "second mock", "third"])
    args = dict(backend=backend, condition=c, uncondition=u, batch=3, steps=8, sampler="euler",
                seed=9, seeds=[9, 9, 10], guidance=4.)
    uniform = [1 - i / 8 for i in range(9)]
    assert torch.equal(G.sample(**args), F.sample(**args, timesteps=uniform))
    assert not torch.equal(G.sample(**args), F.sample(**args, timesteps=[t*t for t in uniform]))


def test_controls_and_paired_statistics():
    uniform = [1 - i/8 for i in range(9)]
    shifted = [t**2 for t in uniform]
    grids = dict(uniform=None, shifted=shifted, fitted=[t**3 for t in uniform])
    plan = R.comparison_plan(dict(uniform=1, shifted=1), grids)
    assert plan['primary_control'] == 'uniform' and plan['primary_status'] == 'distinct_grids'
    assert plan['blind_arms'] == R.arms
    for arm, times, shift_loss in [('uniform', uniform, 2), ('shifted', shifted, 0.5)]:
        same = R.comparison_plan(dict(uniform=1, shifted=shift_loss), dict(grids, fitted=times))
        assert same['primary_control'] == arm and same['primary_status'] == 'identical_grid'
        assert same['identical_grid_aliases'] == {'fitted': arm}
        assert same['blind_arms'] == ['shifted','uniform']
        contrast = R.report(np.ones((2,4,3)), range(4), ['test'], same)[same['primary_contrast']]
        assert contrast['identical_grid'] and contrast['prompt_bootstrap_95_conditional_on_shared_seeds'] is None

    single = R.comparison_plan(dict(uniform=1, shifted=1), dict(grids, fitted=uniform, shifted=uniform))
    assert single['blind_arms'] == []
    assert single['identical_grid_aliases'] == {'fitted': 'uniform', 'shifted': 'uniform'}

    loss = np.ones((8, 4, 3))
    loss[:, :, 0] = [0, 1, 1, 2]
    loss += np.arange(8)[:, None, None]
    stats = R.report(loss, range(4), list("abcdefgh"), plan)
    assert stats["by_group"]["h"]["fitted"] == 8
    primary = stats[plan["primary_contrast"]]
    assert primary["prompt_ties"] == 8
    assert primary["paired_mean_delta_by_seed"] == {"0": -1, "1": 0, "2": 0, "3": 1}
    assert primary["prompt_bootstrap_95_conditional_on_shared_seeds"] == [0, 0]


def test_replay_synthetic(tmp_path, monkeypatch):
    # Exercise the complete CLI and sheet path using only generated labels, dummy files and CPU doubles.
    def backend(path, device):
        assert device.type == "cpu"
        model = RowBackend()
        if path == teacher:
            model.guided = False
            model.sampler = "heun"
        return model

    student, teacher = tmp_path / "student-8-step.safetensors", tmp_path / "teacher.safetensors"
    for path in (student, teacher):
        path.write_bytes(path.name.encode())
    monkeypatch.setattr(F.solstice_hub, "checkpoint", lambda name: tmp_path / Path(name).name)
    monkeypatch.setattr(G, "make_backend", backend)
    monkeypatch.setattr(G, "TextEncoder", FakeEncoder)
    monkeypatch.setitem(sheets.PROTOCOL, "checkpoint_sha256", G.file_sha256(student))
    monkeypatch.setitem(sheets.PROTOCOL, "reference_sha256", G.file_sha256(teacher))
    try:
        ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except OSError:
        default = ImageFont.load_default()
        monkeypatch.setattr(ImageFont, "truetype", lambda *args: default)
    for split, count in [("groups", 8), ("calibration", 32), ("holdout", 64)]:
        (tmp_path / (split + ".txt")).write_text("".join(f"mock {split} {i}\n" for i in range(count)))
    fit = tmp_path / "fit.json"
    out = tmp_path / "report"
    F.main([str(student), "--reference", str(teacher), "--steps", "8", "--reference-steps", "30",
            "--prompts-file", str(tmp_path / "calibration.txt"), "--seeds", "1", "2", "3", "4", "--pack", "32",
            "--held-out-prompts", str(tmp_path / "holdout.txt"), "--held-out-seeds", "11", "12", "13", "14",
            "--device", "cpu", "--output", str(fit)])
    replay = ["--inputs", str(tmp_path), "--fit", str(fit), "--out", str(out), "--device", "cpu"]
    sheets.main(replay)
    with (out / "scores.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == len({(r["split"], r["prompt_id"], r["seed"]) for r in rows}) == 384
    summary = json.loads((out / "summary.json").read_text())
    plan = summary["comparison_plan"]
    holdout = [r for r in rows if r["split"] == "holdout"]
    expected = np.mean([float(r["fitted"]) - float(r[plan["primary_control"]]) for r in holdout])
    assert summary["holdout"][plan["primary_contrast"]]["mean_delta"] == pytest.approx(expected)
    assert len(list((out / "sheets").glob("*.png"))) == 12
    assert len(list((out / "blind").glob("*.png"))) == 8
    key = json.loads((out / "blind-key.json").read_text())
    for i in range(1, 65):
        assert sorted(r["arm"] for r in key if r["prompt_id"] == i) == sorted(plan["blind_arms"])
    (tmp_path / "holdout.txt").write_text("changed\n")
    with pytest.raises(SystemExit):
        sheets.main(replay)


DATA = Path(__file__).with_name('data')
IMAGES = DATA.parent / 'images'


def test_published_comparison():
    """Recompute the report from the complete matched panel, without model weights."""
    fit = json.loads((DATA / 'fit.json').read_text())
    assert all(fit[k] == v for k, v in sheets.PROTOCOL.items())
    assert fit['shift'] == 0.8 and fit['candidates'] == 33
    assert json.loads((DATA / 'shifted.json').read_text())['timesteps'] == fit['shifted_timesteps']
    assert list(G.TEXT_ENCODERS['prism-60m']) == json.loads((DATA / 'environment.json').read_text())['encoder']
    grids = dict(fitted=fit['timesteps'], shifted=fit['shifted_timesteps'])
    for times in grids.values():
        F.validate_timesteps(times, 8, 'euler', True, 4.)
    assert F.evaluation_count(torch.linspace(1, 0, 31).tolist(), 'heun', False, 4.) == 103
    plan = R.comparison_plan(fit['dev_mse'], grids)
    assert plan['primary_contrast'] == 'fitted_minus_shifted'
    summary = json.loads((DATA / 'summary.json').read_text())
    assert summary['comparison_plan'] == plan
    groups = (DATA / 'groups.txt').read_text().splitlines()
    assert len(set(groups)) == len(groups) == 8
    with (DATA / 'scores.csv').open(newline='') as fp:
        rows = list(csv.DictReader(fp))
    scores = {(r['split'], int(r['prompt_id']), int(r['seed'])): r for r in rows}
    assert len(scores) == len(rows) == 384
    for split, prefix, size, seeds in [('calibration', 'dev', 32, fit['seeds']),
                                       ('holdout', 'held_out', 64, fit['held_out_seeds'])]:
        path = DATA / (split + '.txt')
        assert G.file_sha256(path) == fit[prefix + '_sha256']
        prompts = path.read_text().splitlines()
        assert len(prompts) == size
        loss = np.empty((size, len(seeds), len(R.arms)))
        for j, prompt in enumerate(prompts):
            for col, seed in enumerate(seeds):
                row = scores[split, j + 1, seed]
                assert row['prompt'] == prompt and row['group'] == groups[j * len(groups) // size]
                loss[j, col] = [float(row[a]) for a in R.arms]
        assert np.isfinite(loss).all() and (loss >= 0).all()
        stats = R.report(loss, seeds, groups, plan)
        for arm in R.arms:
            assert stats['overall'][arm] == pytest.approx(fit[prefix + '_mse'][arm], rel=1e-5, abs=1e-7)
        # Compare all fields including percentile limits, allowing for float rounding across platforms.
        def rounded(record):
            return json.loads(json.dumps(record), parse_float=lambda x: round(float(x), 12))

        assert rounded(stats) == rounded(summary[split])


def test_published_sheets():
    """Check each A/B/C strip against all four labelled seed columns and verify the two example crops."""
    from PIL import Image

    key = json.loads((DATA / 'blind-key.json').read_text())
    assert len(key) == 64 * 3
    for split, count in [('calibration', 32), ('holdout', 64)]:
        for start in range(0, count, 8):
            name = f'{split}-{start+1:02d}-{start+8:02d}.png'
            with Image.open(IMAGES / 'sheets' / name) as sheet:
                assert sheet.size == (1708, 2960) and not sheet.info
                if split == 'calibration':
                    sheet.verify()
                    continue
                with Image.open(IMAGES / 'blind' / name) as blind:
                    assert blind.size == (1708, 2320) and not blind.info
                    for j in range(8):
                        rows = {r['row']: r['arm'] for r in key if r['prompt_id'] == start + j + 1}
                        assert sorted(rows.values()) == sorted(R.arms)
                        x = 208 + (j % 2) * 860
                        for i, letter in enumerate('ABC'):
                            y = 160 + j // 2 * 560 + i * 160
                            top = 160 + j // 2 * 720 + (1 + R.arms.index(rows[letter])) * 160
                            assert blind.crop((x, y, x + 640, y + 160)).tobytes() == \
                                sheet.crop((x, top, x + 640, top + 160)).tobytes()
    with Image.open(IMAGES / 'examples.png') as examples:
        assert examples.size == (1708, 800) and not examples.info
        for x, page, top in [(0, '41-48', 800), (860, '17-24', 2240)]:
            with Image.open(IMAGES / 'sheets' / f'holdout-{page}.png') as sheet:
                assert examples.crop((x, 80, x + 848, 800)).tobytes() == \
                    sheet.crop((860, top, 1708, top + 720)).tobytes()
