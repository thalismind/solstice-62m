"""train_lora.py prior selection (read_prior): --prior-dataset auto picks the published prior drawn by the base
being trained (the 1.0 and beta sets), a named dataset, --prior-n on a dataset, --prior-dir, explicit
--prior-prompts and "none" (the teacher draws), and auto falling back to drawing when the download fails.
snapshot_download and draw_prior are faked: no downloads, no network, no GPU.

    python -m pytest tests/test_train_lora_prior_dataset.py -q
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_lora as T  # noqa: E402
from test_train_lora_hf_dataset import SHA, hub, split  # noqa: E402,F401  (hub: the fake snapshot_download fixture)


def ns(**kw):
    d = dict(prior_dir="", prior_dataset="auto", prior_prompts=None, prior_n=None, seed=0)
    d.update(kw)
    return argparse.Namespace(**d)


@pytest.fixture
def drawn(monkeypatch):
    """A fake draw_prior: records the prompts it was asked to draw."""
    calls = []

    def draw_prior(prompts, out, device, seed=0, batch=50):
        calls.append(list(prompts))
        return np.zeros((len(prompts), 32, 32, 4), np.uint8), list(prompts)

    monkeypatch.setattr(T, "draw_prior", draw_prior)
    return calls


def prior_repo(root, n=6):
    split(root / "data" / "train", n, "", caption="ordinary sprite")


@pytest.mark.parametrize("base,repo", [("d62-1224 teacher", "ThalisAI/solstice-prior-d62-1224-dataset"),
                                       ("d62-1211 teacher", "ThalisAI/solstice-prior-d62-1211-dataset")])
def test_auto_picks_the_set_drawn_by_the_base(hub, drawn, monkeypatch, tmp_path, base, repo):
    prior_repo(hub.root)
    monkeypatch.setattr(T, "BASE", base)
    a = ns()
    images, texts, flips = T.read_prior(a, tmp_path, "cpu")
    assert hub.calls[-1]["repo_id"] == repo and not drawn
    assert images.shape == (6, 32, 32, 4) and len(texts) == len(flips) == 6
    assert a.prior_meta == {"prior_dataset": repo, "prior_dataset_revision": SHA}


def test_auto_draws_for_a_base_without_a_set(hub, drawn, monkeypatch, tmp_path):
    monkeypatch.setattr(T, "BASE", "r80-1202 teacher")
    a = ns()
    _, texts, _ = T.read_prior(a, tmp_path, "cpu")
    assert not hub.calls and len(drawn) == 1 and len(texts) == T.PRIOR_N and a.prior_meta == {}


def test_prior_n_on_a_dataset_and_too_many(hub, drawn, monkeypatch, tmp_path):
    prior_repo(hub.root)
    monkeypatch.setattr(T, "BASE", "d62-1224 teacher")
    _, texts, _ = T.read_prior(ns(prior_n=4), tmp_path, "cpu")
    assert texts == [f"ordinary sprite {i % 3}" for i in range(4)]
    with pytest.raises(SystemExit, match="has 6 sprites"):
        T.read_prior(ns(prior_n=7), tmp_path, "cpu")


def test_named_dataset_and_revision(hub, drawn, monkeypatch, tmp_path):
    prior_repo(hub.root)
    monkeypatch.setattr(T, "BASE", "r80-1202 teacher")
    T.read_prior(ns(prior_dataset="Owner/my-prior@v2"), tmp_path, "cpu")
    assert hub.calls[-1] == {"repo_id": "Owner/my-prior", "repo_type": "dataset", "revision": "v2"}
    T.read_prior(ns(prior_dataset="hf:Owner/my-prior"), tmp_path, "cpu")
    assert hub.calls[-1]["repo_id"] == "Owner/my-prior" and not drawn


def test_none_prompts_and_dir_draw_or_read_locally(hub, drawn, monkeypatch, tmp_path):
    monkeypatch.setattr(T, "BASE", "d62-1224 teacher")
    T.read_prior(ns(prior_dataset="none", prior_n=3), tmp_path, "cpu")
    assert len(drawn[-1]) == 3
    prompts = tmp_path / "p.txt"
    prompts.write_text("# comment\nred apple\nblue sword\n")
    _, texts, _ = T.read_prior(ns(prior_prompts=str(prompts)), tmp_path, "cpu")
    assert texts == ["red apple", "blue sword"]
    split(tmp_path / "mine", 3, "m")
    _, texts, _ = T.read_prior(ns(prior_dir=str(tmp_path / "mine")), tmp_path, "cpu")
    assert len(texts) == 3 and not hub.calls


def test_auto_falls_back_to_drawing_but_a_named_set_fails(monkeypatch, drawn, tmp_path):
    def fail(spec):
        raise OSError("401 Unauthorized")
    monkeypatch.setattr(T, "hf_snapshot", fail)
    monkeypatch.setattr(T, "BASE", "d62-1224 teacher")
    a = ns()
    _, texts, _ = T.read_prior(a, tmp_path, "cpu")
    assert len(drawn) == 1 and len(texts) == T.PRIOR_N and a.prior_meta == {}
    with pytest.raises(OSError):
        T.read_prior(ns(prior_dataset="Owner/x"), tmp_path, "cpu")


def test_matched_draws_training_captions_without_trigger_or_name(tmp_path, drawn):
    a = ns(prior_dataset="matched", trigger="", prior_strip=["Mira Vale", "Mira"])
    texts = ["Mira Vale, game proportions, yellow raincoat, full body", "Mira, yellow raincoat, bust",
             "Mira Vale, game proportions, yellow raincoat, full body", "game proportions, blue scarf, waist-up"]
    images, p_texts, flips = T.read_prior(a, tmp_path, "cpu", texts)
    assert drawn == [["game proportions, yellow raincoat, full body", "yellow raincoat, bust",
                      "game proportions, blue scarf, waist-up"]]
    assert all("mira" not in t.lower() for t in p_texts) and flips == [True] * 3
    assert a.prior_meta == {"prior_dataset": "matched", "prior_matched_n": "3"}


def test_matched_strips_the_trigger_and_keeps_a_seeded_n(tmp_path, drawn):
    a = ns(prior_dataset="matched", trigger="solid gold", prior_strip=[], prior_n=2)
    texts = [f"solid gold apple {i}, front view" for i in range(5)]
    T.read_prior(a, tmp_path, "cpu", texts)
    T.read_prior(a, tmp_path, "cpu", texts)
    assert len(drawn[0]) == 2 and drawn[0] == drawn[1]
    assert all("gold" not in p for p in drawn[0])
