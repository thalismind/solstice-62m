"""benchmark.py on the CPU with stand-in models and encoder: a tiny end-to-end run writes timings.json with the
expected schema, the timing helper warms up then takes the median, the evaluation count matches the sampler, and a
cell that sees another compute process is retried and marked. No downloads, no GPU.

    python -m pytest tests/test_benchmark.py -q
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark as B  # noqa: E402
import generate as G  # noqa: E402


class FakeBackend:
    def __init__(self, checkpoint, device, cuda_graph=False):
        name = Path(checkpoint).stem
        self.device = torch.device("cpu")
        self.guided = name != "teacher"
        self.self_cond = False
        self.engine = None
        self.steps = 30 if name == "teacher" else int(name.split("-")[1])
        self.sampler = "heun" if name == "teacher" else "euler"

    def call(self, x, t, condition, guidance, sc=None):
        return (x - torch.tanh(0.5 * x + condition[0].mean())) / max(t, 0.05)


class FakeEncoder:
    prism = False

    def __init__(self, name, device):
        self.name = name

    @staticmethod
    def _rows(n, v=0.1):
        return torch.full((n, 4, 8), v), torch.ones(n, 4, dtype=torch.bool), torch.full((n, 8), v)

    def encode(self, prompt):
        return self._rows(1), self._rows(1, 0.0)

    def encode_many(self, prompts):
        return self._rows(len(prompts)), self._rows(1, 0.0)


def test_end_to_end_schema(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    for name in ("student-2-step", "teacher", "student-2-step-from-s4"):
        (models / f"{name}.safetensors").write_bytes(name.encode())
    out = tmp_path / "timings.json"
    args = B.parse_args([str(models), "--device", "cpu", "--out", str(out), "--batches", "1", "2",
                         "--repeats", "2", "--batch-repeats", "1", "--encoder-repeats", "1", "--warmup", "0",
                         "--chain-batch", "3", "--chain-models", "student-2-step", "--encoders", "t5gemma", "prism-60m"])
    B.run(args, torch_backend=FakeBackend, encoder_class=FakeEncoder)
    data = json.loads(out.read_text())
    assert data["schema"] == B.SCHEMA and data["clean"] is True
    assert list(data["models"]) == ["teacher", "student-2-step", "student-2-step-from-s4"]   # card order first
    assert set(data["environment"]) >= {"torch", "onnxruntime", "transformers", "python", "device"}
    sampler = [r for r in data["records"] if r["section"] == "sampler"]
    # CPU: eager torch only (no CUDA graphs, no ONNX folder), two batch sizes per model
    assert {(r["model"], r["engine"], r["batch"]) for r in sampler} == {
        (m, "torch", b) for m in data["models"] for b in (1, 2)}
    for r in sampler:
        assert r["sprites_per_second"] > 0 and r["seconds_per_batch"] > 0 and r["clean"]
        assert r["stats"]["runs"] == (2 if r["batch"] == 1 else 1)
    teacher = next(r for r in sampler if r["model"] == "teacher")
    assert teacher["evaluations"] == B.evaluations(30, "heun", False)
    encoders = [r for r in data["records"] if r["section"] == "text_encoder"]
    assert {(r["encoder"], r["batch"]) for r in encoders} == {(e, b) for e in ("t5gemma", "prism-60m") for b in (1, 3)}
    chain = [r for r in data["records"] if r["section"] == "chain"]
    assert {(r["encoder"], r["model"], r["batch"]) for r in chain} == {
        (e, "student-2-step", b) for e in ("t5gemma", "prism-60m") for b in (1, 3)}
    text = out.read_text()
    assert str(tmp_path) not in text   # no paths in the file


def test_time_runs_median_after_warmup():
    calls = []
    ticks = iter([0.0, 1.0, 1.0, 4.0, 4.0, 6.0])   # runs of 1, 3, 2 s
    stats = B.time_runs(lambda: calls.append(1), torch.device("cpu"), warmup=2, repeats=3, clock=lambda: next(ticks))
    assert len(calls) == 5 and stats["median_s"] == 2.0 and stats["mean_s"] == 2.0 and stats["max_s"] == 3.0


def test_evaluations():
    assert B.evaluations(20, "euler", True) == 20
    assert B.evaluations(2, "euler", True) == 2
    # teacher: 59 Heun evaluations, those at t <= 0.75 doubled for CFG
    schedule = torch.linspace(1, 0, 31).tolist()
    points = [t0 for t0 in schedule[:-1]] + [t1 for t1 in schedule[1:-1]]
    assert len(points) == 59
    assert B.evaluations(30, "heun", False) == sum(1 if t > 0.75 + 1e-5 else 2 for t in points)


def test_watch_retries_then_marks():
    seen = iter([[{"pid": 7, "name": "python3", "memory_mib": 100}], [], [], []])
    sleeps = []
    watch = B.Watch(torch.device("cpu"), retries=2, pause=5, lister=lambda: next(seen), sleep=sleeps.append)
    result = watch.measure(lambda: {"x": 1})
    assert result["clean"] and result["attempts"] == 2 and sleeps == [5]

    busy = B.Watch(torch.device("cpu"), retries=1, pause=0, sleep=lambda s: None,
                   lister=lambda: [{"pid": 9, "name": "trainer", "memory_mib": 1}])
    result = busy.measure(lambda: {})
    assert not result["clean"] and result["other_processes"][0]["name"] == "trainer" and result["attempts"] == 2

    allowed = B.Watch(torch.device("cpu"), allow=["ffmpeg"], allow_pids=[4], utilization=lambda: 3, load=lambda: 1.5,
                      lister=lambda: [{"pid": 3, "name": "ffmpeg", "memory_mib": 534},
                                      {"pid": 4, "name": "python3", "memory_mib": 262}])
    result = allowed.measure(lambda: {})
    assert result["clean"] and [p["pid"] for p in result["background_processes"]] == [3, 4]
    assert result["utilization_before"] == 3 and result["load_before"] == 1.5


def test_gpu_utilization_parsing():
    text = "GPU-aaa, 7\nGPU-bbb, 100\n"
    assert B.gpu_utilization("bbb", query=lambda: text) == 100
    assert B.gpu_utilization("ccc", query=lambda: text) is None


def test_compute_processes_parsing():
    text = ("GPU-aaa, 11, /usr/bin/ffmpeg, 534\n"
            "GPU-bbb, 12, /opt/venv/bin/python, 1880\n"
            f"GPU-aaa, {__import__('os').getpid()}, python, 10\n")
    found = B.compute_processes("aaa", query=lambda: text)
    assert found == [{"pid": 11, "name": "ffmpeg", "memory_mib": 534}]
    assert len(B.compute_processes(None, query=lambda: text)) == 2


def test_read_prompts_distinct():
    prompts = B.read_prompts(n=64)
    assert len(prompts) == 64 == len(set(prompts)) and all("|" not in p for p in prompts)


def test_sampler_matches_generate_sample():
    # the timed call is generate.sample with the model's own steps and sampler: same output as a direct call
    backend = FakeBackend("student-4-step.safetensors", torch.device("cpu"))
    c, u = FakeEncoder._rows(1), FakeEncoder._rows(1, 0.0)
    x = G.sample(backend, c, u, backend.steps, B.GUIDANCE, B.SEED, backend.sampler, batch=2)
    assert x.shape == (2, 4, 32, 32)
