"""research/semantic-residual-transfer on the CPU: captures from toy models give back what the model predicts, the
predictors recover an effect that was put there, and the whole pipeline runs end to end. No downloads, no GPU.

    python -m pytest research/semantic-residual-transfer/test_semantic_residual_transfer.py -q
"""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "research/semantic-residual-transfer"
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_train_lora_slider import TOY, toy_model  # noqa: E402


@pytest.fixture
def code(monkeypatch):
    """The experiment's modules. Their names (sample, network...) are only importable during these tests."""
    monkeypatch.syspath_prepend(str(HERE))
    import baselines
    import capture
    import network
    import sample
    import srt
    yield {"srt": srt, "capture": capture, "baselines": baselines, "network": network, "sample": sample}
    for name in ("srt", "capture", "baselines", "network", "sample", "remix"):
        sys.modules.pop(name, None)


def test_lists(code):
    srt = code["srt"]
    loras, subjects = srt.read_loras(), srt.read_subjects()
    assert len(loras) == len({e["id"] for e in loras}) == 52 and sum(e.get("fills_canvas", False) for e in loras) == 15
    assert all(len(e["revision"]) == 40 and e["file"].endswith(".safetensors") for e in loras)
    assert len(subjects) == 128 and all(test == (i % 5 == 0) for i, (_, test) in enumerate(subjects))


def test_filter_error_is_the_squared_error(code):
    """The closed-form error of a filter is the error of applying it as a convolution, D's direction removed."""
    srt, B = code["srt"], code["baselines"]
    g = torch.Generator().manual_seed(0)
    d, target = torch.randn(5, 4, 32, 32, generator=g), torch.randn(5, 4, 32, 32, generator=g)
    target = srt.perp(target, d)
    weights = torch.randn(4, 4, 3, 3, generator=g) * 0.1
    guess = srt.perp(torch.nn.functional.conv2d(d, weights, padding=1), d)
    stats = B.filter_stats(d, target)
    assert B.filter_error(weights.reshape(144, 1).double(), stats).item() == pytest.approx(
        (target - guess).square().sum().item(), rel=1e-4)
    fitted = B.fit(stats)[:, 0]   # the smallest ridge: at least as good as any other filter
    assert B.filter_error(fitted[:, None], stats).item() < B.filter_error(weights.reshape(144, 1).double(), stats).item()


def fake_captures(srt, folder, loras, effect, subjects=10, seeds=2):
    """A capture folder whose R is effect(lora number, D, x)."""
    folder.mkdir()
    g = torch.Generator().manual_seed(0)
    subject = [i for i in range(subjects) for _ in range(seeds)]
    n, k = len(subject), len(srt.INDICES)
    names = srt.read_subjects(subjects)
    (folder / "plan.json").write_text(json.dumps(dict(loras=loras, subjects=names, subject=subject)))
    x = torch.randn(k, n, 4, 32, 32, generator=g)
    torch.save(dict(x=x, y0=x * 0.5), folder / "states.pt")
    torch.save(dict(plain=torch.randn(subjects, 16, generator=g), change=torch.randn(len(loras), subjects, 16, generator=g)),
               folder / "text.pt")
    for c, e in enumerate(loras):
        for step, index in enumerate(srt.INDICES):
            d = torch.randn(n, 4, 32, 32, generator=g)
            torch.save(dict(D=d.half(), R=effect(c, d, x[step]).half()), folder / f"{e['id']}-{index}.pt")
    return srt.Captures(folder)


def test_baselines_find_what_is_shared(code, tmp_path):
    srt, B = code["srt"], code["baselines"]
    loras = [dict(id=n, trigger=n, fills_canvas=n in "abc") for n in ("a", "b", "c", "outline", "white-outline")]
    shared = torch.randn(4, 4, 3, 3, generator=torch.Generator().manual_seed(5))
    fake_captures(srt, tmp_path / "filter", loras, lambda c, d, x: torch.nn.functional.conv2d(d, shared, padding=1) + 2 * d)
    scores = B.main([str(tmp_path / "filter")])
    assert min(scores["linear filter"].values()) > 0.98
    picture = torch.randn(4, 32, 32, generator=torch.Generator().manual_seed(6))
    fake_captures(srt, tmp_path / "picture", loras, lambda c, d, x: picture + 0.1 * d)
    scores = B.main([str(tmp_path / "picture")])
    assert min(scores["weighted average"].values()) > 0.98 and min(scores["fixed picture"].values()) > 0.98
    assert set(scores["fixed picture"]) == {"a", "b", "c"} and max(scores["linear filter"].values()) < 0.1


class FakeEncoder:
    """A fixed random encoding per prompt."""

    def __init__(self, name, device):
        pass

    def encode_many(self, prompts):
        c = TOY["constructor"]

        def one(p):
            g = torch.Generator().manual_seed(sum(map(ord, p)))
            return torch.randn(c["text_tokens"], c["text_dim"], generator=g), torch.randn(c["pool_dim"], generator=g)
        parts = [one(p) for p in prompts]
        mask = torch.ones(len(prompts), c["text_tokens"], dtype=torch.bool)
        empty = one("")
        return (torch.stack([a for a, _ in parts]), mask, torch.stack([b for _, b in parts])), \
            (empty[0][None], mask[:1], empty[1][None])


@pytest.fixture
def toys(code, tmp_path, monkeypatch):
    """Toy LoRAs and a toy base model behind capture.py and sample.py."""
    import train_lora as T
    capture, srt = code["capture"], code["srt"]
    for i, name in enumerate(("gold", "ice", "spectral", "city")):
        torch.manual_seed(i)
        adapters = T.add_adapters(toy_model(), 4, 4, "all", "attn+mlp", init_b=1.0, seed=i)
        T.save_lora(adapters, tmp_path / f"{name}.safetensors", dict(base="toy", rank=4, alpha=4, blocks="all",
                    layers="attn+mlp", trigger="", train_steps=1, train_sprites=1))

    def init(self, device):
        self.model, self.device = toy_model().requires_grad_(False), device
        self.guided, self.self_cond, self.sc_input, self.engine, self.cuda_graph = False, True, True, None, False
        self.clean = {k: v.clone() for k, v in self.model.state_dict().items()}
    monkeypatch.setattr(capture.Backend, "__init__", init)
    monkeypatch.setattr(capture.G, "TextEncoder", FakeEncoder)
    monkeypatch.setattr(srt, "fetch", lambda e: tmp_path / f"{e['id']}.safetensors")
    return tmp_path


def test_pipeline(code, toys):
    srt, capture = code["srt"], code["capture"]
    folder = toys / "captures"
    capture.main(["--out", str(folder), "--loras", "gold", "ice", "spectral", "city", "--subjects", "7", "--seeds", "1",
                  "--batch", "4", "--device", "cpu"])
    c = srt.Captures(folder)
    x, y0 = c.states()
    assert x.shape == (8, 7, 4, 32, 32) and c.test.tolist() == [True, False, False, False, False, True, False]
    # the first noisy sprite is the seed's own noise, and D and R are differences of the models' predictions
    assert torch.equal(x[0, 3], torch.randn((1, 4, 32, 32), generator=torch.Generator().manual_seed(13000))[0])
    base, adapted = capture.Backend(torch.device("cpu")), capture.Backend(torch.device("cpu"))
    adapted.use(toys / "ice.safetensors")
    names = [s for s, _ in c.subjects]
    states = torch.load(folder / "states.pt", weights_only=True)
    plain, _ = FakeEncoder("", None).encode_many(names)
    edited, _ = FakeEncoder("", None).encode_many([f"made of ice, {s}" for s in names])
    t = srt.TIMES[5]
    with torch.inference_mode():
        y = [states["x"][5] - t * m.call(states["x"][5], t, e, 4.0, states["sc"][5])
             for m, e in ((base, plain), (base, edited), (adapted, edited))]
    d, r = c.pair("ice", 5)
    torch.testing.assert_close(y0[5], y[0], atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(d, y[1] - y[0], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(r, y[2] - y[1], atol=2e-3, rtol=2e-3)
    assert r.abs().max() > 0.01
    # the rest of the experiment
    code["baselines"].main([str(folder)])
    unseen, seen = code["network"].main([str(folder), "--out", str(toys / "nets"), "--folds", "2", "--steps", "2",
                                        "--batch", "8", "--width", "8", "--device", "cpu"])
    assert set(unseen) == set(seen) == set(c.names)
    rows = code["sample"].main(["--captures", str(folder), "--nets", str(toys / "nets"), "--lora", "ice", "--steps", "3",
                                "--out", str(toys / "ice.png"), "--subjects", "teapot", "key", "--device", "cpu"])
    assert list(rows) == ["base prompt", "stronger D x2", "stronger D x4", "blend of others", "SRT x1", "SRT x2",
                          "net trained on it", "real LoRA"] and (toys / "ice.png").exists()
    with pytest.raises(SystemExit, match="other settings"):
        capture.main(["--out", str(folder), "--loras", "gold", "--device", "cpu"])


def test_network_learns_a_shared_picture(code, tmp_path):
    srt, network = code["srt"], code["network"]
    loras = [dict(id=n, trigger=n) for n in "abcd"]
    picture = torch.zeros(4, 32, 32)
    picture[:, 8:24, 8:24] = 1.0
    fake_captures(srt, tmp_path / "captures", loras, lambda c, d, x: picture + 0.1 * d)
    unseen, _ = network.main([str(tmp_path / "captures"), "--out", str(tmp_path / "nets"), "--fold", "0", "--folds", "4",
                              "--steps", "60", "--batch", "16", "--width", "8", "--lr", "5e-2", "--device", "cpu"])
    assert len(unseen) == 1 and min(unseen.values()) > 0.5


def test_correction_is_added_to_the_prediction(code):
    """Steering by the words' own change once more doubles D exactly."""
    S = code["sample"]

    class Fake:
        device = torch.device("cpu")

        def call(self, x, t, condition, guidance, sc=None):
            return (x - condition[0]) / t   # predicts the finished sprite `condition[0]`
    plain, edited, empty = (torch.full((1, 4, 2, 2), 0.2),), (torch.full((1, 4, 2, 2), 0.5),), (torch.zeros(1, 4, 2, 2),)
    x = torch.ones(1, 4, 2, 2)
    model = S.Steered(Fake(), plain, edited, S.stronger_words(2))
    torch.testing.assert_close(x - 0.4 * model.call(x, 0.4, edited, 1.0), torch.full_like(x, 0.5 + 0.3))
    torch.testing.assert_close(x - 0.4 * model.call(x, 0.4, empty, 1.0), torch.zeros_like(x))


def test_remix_plan(code, monkeypatch):
    """Nothing in the plan was trained on: the subjects are new, and only marked styles are close to one of the LoRAs."""
    import remix
    srt = code["srt"]
    ids, known = {e["id"] for e in srt.read_loras()}, {s for s, _ in srt.read_subjects()}
    assert not known & set(remix.SUBJECTS) and len(remix.SUBJECTS) == 8 and len(remix.SEEDS) == 4
    assert all(s["near"] in ids for s in remix.STYLES if "near" in s) and not ids & {s["id"] for s in remix.STYLES}
    assert sum("near" not in s for s in remix.STYLES) == 8


def test_remix_measures(code):
    import numpy as np
    import remix
    plain = np.zeros((32, 32, 4), np.uint8)
    plain[8:24, 8:24] = 100, 100, 100, 255
    same = remix.shape(plain, plain)
    assert same["outline"] == 1 and same["added"] == same["lost"] == same["recolour"] == 0
    assert not same["filled"] and not same["broken"]
    full = plain.copy()
    full[..., 3] = 255
    fill = remix.shape(full, plain)
    assert fill["filled"] and fill["border"] == fill["added"] == 1 and fill["lost"] == 0 and fill["outline"] == 0.25
    halves = plain.copy()
    halves[15:17] = 0
    assert remix.shape(halves, plain)["broken"] and remix.shape(np.zeros_like(plain), plain)["broken"]
    mean, low, high = remix.interval(np.full((3, 4), 0.5))
    assert mean == low == high == 0.5


def test_remix_draws_every_arm_and_hides_them(code, toys, monkeypatch):
    """Toy model: the arms share their noise, the sheets hold every sprite, and the key names the hidden arms."""
    import csv

    import numpy as np
    import remix
    network, srt = code["network"], code["srt"]
    net = network.ResidualNet(8, text_dim=TOY["constructor"]["pool_dim"])
    torch.nn.init.normal_(net.out.weight, std=1.0)
    levels = torch.ones(len(srt.INDICES))
    torch.save(dict(state=net.state_dict(), gain=levels, residual_size=levels, d_size=levels, width=8,
                    text_dim=TOY["constructor"]["pool_dim"], held=[]), toys / "net-all.pt")
    monkeypatch.setattr(remix.G, "TorchBackend", lambda file, device: code["capture"].Backend(device))
    monkeypatch.setattr(remix.solstice_hub, "checkpoint", lambda name: name)
    monkeypatch.setattr(remix, "STYLES", remix.STYLES[:2])
    monkeypatch.setattr(remix, "SUBJECTS", remix.SUBJECTS[:2])
    monkeypatch.setattr(remix, "SEEDS", remix.SEEDS[:2])
    out = toys / "remix"
    remix.main(["draw", "--net", str(toys / "net-all.pt"), "--out", str(out), "--steps", "2", "--batch", "3", "--device", "cpu"])
    sprites = remix.load(out, "regular")
    assert all(v.shape == (2, 2, 2, 32, 32, 4) for v in sprites.values())
    assert all((sprites[arm] != sprites["base prompt"]).any() for arm in remix.ARMS[1:])
    monkeypatch.setattr(remix, "recognise", lambda x, device: (np.ones(x.shape[:3], bool),) * 2)
    result = remix.main(["measure", "--out", str(out), "--device", "cpu"])
    assert result["arms"]["SRT x1"]["style"] == [1, 1, 1] and result["arms"]["base prompt"]["outline"][0] <= 1
    header = next(csv.reader(open(out / "regular-sprites.csv")))
    assert len(header) == len(set(header)) == 4 + len(remix.KEYS)
    remix.main(["sheet", "--out", str(out), "--scale", "1"])
    rows = list(csv.reader(open(out / "regular-blind-key.csv")))[1:]
    assert len(rows) == 8 and all(sorted(r[3:]) == sorted(remix.ARMS) for r in rows)
    assert (out / "regular-sheet.png").exists() and (out / "regular-blind.png").exists()
    remix.main(["sheet", "--out", str(out), "--scale", "1", "--styles", "jade"])
    assert (out / "regular-small.png").exists()
