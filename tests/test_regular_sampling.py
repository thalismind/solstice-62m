"""Regular profiles: deterministic CPU stand-ins, no model downloads."""
import json
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark as B
import generate as G
import generate_sieved as GS


class Teacher:
    guided, self_cond = False, True
    steps, sampler = 30, "heun"

    def __init__(self, checkpoint, device, *args, **kwargs):
        self.profile_checkpoint, self.device = checkpoint, device
        self.calls = []

    def call(self, x, t, condition, guidance, sc=None):
        self.calls.append((t, bool(condition[0][0].item())))
        return x * (0.25 + t) + condition[0] + (0 if sc is None else sc * 0.125)


class Encoder:
    def __init__(self, name, *args):
        assert name == "prism-60m"

    def encode_many(self, prompts):
        return (torch.full((len(prompts), 1, 1, 1), 0.125),), (torch.zeros(1, 1, 1, 1),)

    def encode(self, prompt):
        return self.encode_many([prompt])


@pytest.fixture
def teacher(tmp_path, monkeypatch):
    path = tmp_path / "teacher.safetensors"
    path.write_bytes(b"mock teacher")
    monkeypatch.setattr(G, "REGULAR_SHA256", G.file_sha256(path, cache=None))
    monkeypatch.setattr(G, "make_backend", Teacher)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    return path


@pytest.mark.parametrize("steps,calls", [(11, 19), (9, 15)])
@pytest.mark.parametrize("sampler,scheduler", [("bns", "uniform"), ("euler", "fitted"), ("bns", "fitted")])
def test_exact_profile_replay(teacher, steps, calls, sampler, scheduler):
    backend = Teacher(teacher, torch.device("cpu"))
    c, u = Encoder("prism-60m").encode("key")
    profile = G.load_config("regular_sampling.json")[str(steps)][scheduler]
    actual = G.sample(backend, c, u, steps, 4, 7, sampler, scheduler=scheduler)
    times = profile["timesteps"]
    assert backend.calls == [(t, cond) for t in times[:-1] for cond in ([True] if t > .75 else [True, False])]
    assert len(backend.calls) == calls == B.evaluations(steps, sampler, False, scheduler)
    if scheduler == "uniform":
        assert times == torch.linspace(1, 0, steps + 1).tolist()
        assert torch.equal(actual, G.sample(backend, c, u, steps, 4, 7, sampler))
    # Independent recurrence: previous guided x0, absolute coefficients, final Euler to zero.
    x = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(7))
    history, sc = [x], 0
    for i, (t, end) in enumerate(zip(times, times[1:])):
        v = x * (0.25 + t) + 0.125 + sc * 0.125
        if t <= .75:
            empty = x * (0.25 + t) + sc * 0.125
            v = empty + 4 * (v - empty)
        sc = (x - t * v).clamp(-1, 1)
        history.append(v)
        if sampler == "bns" and end != 0:
            x = sum(weight * state for weight, state in zip(profile["rows"][i], history))
        else:
            x = x + (end - t) * v
    assert torch.equal(actual, x)


@pytest.mark.parametrize("options,reason", [
    ({"steps": None}, "steps"), ({"steps": 10}, "steps"), ({"steps": 0}, "steps"),
    ({"sampler": None}, "sampler"), ({"sampler": "heun"}, "sampler"), ({"sampler": "fireflow"}, "sampler"),
    ({"scheduler": "unknown"}, "scheduler"), ({"guidance": 3.9}, "guidance"),
    ({"text_encoder": "prism-60m-fp8"}, "prism-60m"), ({"text_encoder_dtype": "bf16"}, "dtype"),
    ({"checkpoint": None}, "teacher"), ({"checkpoint": "x.onnx"}, "torch"), ({"engine": "flare"}, "torch"),
    ({"cuda_graph": True}, "cuda-graph"), ({"compile": "default"}, "compile"),
    ({"init_image": "init"}, "init"), ({"reference_image": "ref"}, "reference"),
    ({"lora": "lora"}, "LoRA"), ({"palette": "palette"}, "palette"),
])
def test_profile_rejects_incompatible_settings(teacher, options, reason):
    args = dict(checkpoint=teacher, sampler="bns", scheduler="fitted", steps=11, device="cpu")
    with pytest.raises(ValueError, match=reason):
        G.generate("key", **{**args, **options})


def test_profile_checks_identity_and_fails_closed(tmp_path, monkeypatch):
    wrong = tmp_path / "teacher.safetensors"
    wrong.write_bytes(b"different model")
    with pytest.raises(ValueError, match="unmodified Regular"):
        G.generate("key", wrong, sampler="euler", scheduler="fitted", steps=11, device="cpu")
    profiles = G.load_config("regular_sampling.json")
    monkeypatch.setattr(G, "load_config", lambda _: profiles)
    profile = profiles["11"]["fitted"]
    for key, value in [("rows", [[1.]]), ("timesteps", [1.] * 12), ("rows", None)]:
        saved = profile.pop(key)
        if value is not None:
            profile[key] = value
        G.regular_profile.cache_clear()
        with pytest.raises(ValueError):
            G.regular_profile(11, "bns", "fitted")
        profile[key] = saved


@pytest.mark.parametrize("steps", [9, 11])
def test_cli_single_many_sieved_and_defaults(teacher, tmp_path, monkeypatch, steps):
    settings = {}
    G.generate("key", teacher, settings=settings, device="cpu")
    assert settings == {"steps": 30, "sampler": "heun", "scheduler": "uniform"}
    args = [str(teacher), "--sampler", "bns", "--scheduler", "fitted", "--steps", str(steps), "--device", "cpu"]
    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text("key\npotion\n")
    out = tmp_path / "key.png"
    monkeypatch.setattr(sys, "argv", ["generate.py", *args, "--prompt", "key", "--output", str(out)])
    G.main()
    many = tmp_path / "many"
    monkeypatch.setattr(sys, "argv", ["generate.py", *args, "--prompts-file", str(prompt_file), "--output", str(many)])
    G.main()
    with Image.open(out) as one, Image.open(next(many.glob("1-*.png"))) as first:
        for image in (one, first):
            info = G.parse_a1111_parameters(image.info["parameters"])
            assert (info["Sampler"], info["Scheduler"], info["Steps"]) == ("BNS", "fitted", str(steps))
        assert one.tobytes() == first.tobytes()
    sieve = tmp_path / "sieved"
    monkeypatch.setattr(GS, "load_sieve", lambda *a: (None, None))
    monkeypatch.setattr(GS, "sieve_scorer", lambda *a: lambda paths: ([0.1], [None]))
    monkeypatch.setattr(sys, "argv", ["generate_sieved.py", *args, "--prompt", "key", "--output", str(sieve)])
    assert GS.main() == 0
    run = json.loads((sieve / "run.json").read_text())
    assert (run["sampler"], run["scheduler"], run["steps"]) == ("bns", "fitted", steps)
    with Image.open(sieve / "passed/000000.png") as passed, Image.open(out) as one:
        assert passed.tobytes() == one.tobytes()


@pytest.mark.parametrize("sampler", ["euler", "bns"])
def test_benchmark_sampler_and_chain(teacher, tmp_path, sampler):
    args = B.parse_args([str(tmp_path), "--sections", "sampler", "chain", "--models", "teacher",
                         "--chain-models", "teacher", "--engines", "torch", "--encoders", "prism-60m",
                         "--sampler-encoder", "prism-60m", "--sampler", sampler, "--scheduler", "fitted",
                         "--steps", "9", "--device", "cpu", "--batches", "1", "--chain-batch", "1",
                         "--warmup", "0", "--repeats", "1", "--out", str(tmp_path / "test.json")])
    records = B.run(args, torch_backend=Teacher, encoder_class=Encoder)["records"]
    assert [r["section"] for r in records] == ["sampler", "chain"]
    for r in records:
        assert (r["sampler"], r["scheduler"], r["steps"], r["evaluations"]) == (sampler, "fitted", 9, 15)
    with pytest.raises(SystemExit):
        B.parse_args([str(tmp_path), "--sections", "sampler", "--sampler", "bns", "--steps", "11"])


@pytest.mark.parametrize("args,reason", [
    (["--steps", "11", "--scheduler", "fitted"], "--sampler euler or bns"),
    (["--steps", "11", "--sampler", "bns", "--tileset", "a", "b"], "tileset"),
    (["--steps", "11", "--sampler", "bns", "--cuda-graph"], "--cuda-graph"),
    (["--steps", "11", "--sampler", "bns"], "teacher.safetensors"),
])
def test_invalid_cli_fails_before_download(monkeypatch, capsys, args, reason):
    monkeypatch.setattr(G.solstice_hub, "checkpoint", lambda *a: pytest.fail("unexpected download"))
    monkeypatch.setattr(sys, "argv", ["generate.py", "--prompt", "key", *args])
    with pytest.raises(SystemExit) as exc:
        G.main()
    assert exc.value.code == 2 and reason in capsys.readouterr().err
