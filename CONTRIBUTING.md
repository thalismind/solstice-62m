# Contributing

Bug reports, fixes and new research projects are welcome. For questions, the [Discord](https://discord.gg/jnnJCNwfhY) is quickest.

## Set up

```sh
pip install -r requirements-dev.txt
python -m pytest              # CPU only, no weights needed
ruff check .
python tools/check_links.py
python tools/sync_hf.py check
```

CI runs the same four checks, but only the tests of the `research/` folders you changed, and `tests/` if you changed anything else. The full test suite takes about 10 minutes on a desktop CPU. To run one file: `python -m pytest tests/test_hub.py`.

## Where files come from

The model's home is [Hugging Face](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). The scripts, configs, prompts, docs and most tests are published there first and copied here, one way. These files are only here:

- `README.md`, `CONTRIBUTING.md`, `CITATION.cff`, `requirements*.txt`, `pyproject.toml`, `.github/`
- `research/`, with its tests and images
- `tools/`, and its test

You can send a pull request for any file. If it touches a copied file, we make the change on Hugging Face and pull it back, so it isn't lost at the next sync.

## Syncing (maintainers)

[`tools/sync_hf.py`](tools/sync_hf.py) does the copying. [`tools/sync.json`](tools/sync.json) says which files and images come over. [`tools/sync.lock.json`](tools/sync.lock.json) records the Hugging Face commit and a hash of every copied file.

```sh
python tools/sync_hf.py check              # does every copied file match the lock? (offline; CI runs this)
python tools/sync_hf.py check --upstream   # has Hugging Face moved on since the last pull?
python tools/sync_hf.py pull               # copy the newest version, then review `git diff` and commit
```

- **Links** in the docs that point at files kept on Hugging Face (weights, large images) are rewritten to full URLs.
- **Differences** would live in `tools/patches/`, one patch per script, recorded with `python tools/sync_hf.py patch FILE`. There are none today: the scripts are the same in both places. Prefer fixing the script on Hugging Face.
- **Weights** are pinned in [`solstice_hub.py`](solstice_hub.py). Change `REVISION` when a release changes the weights.

## Adding a research project

One folder under [`research/`](research), named after the technique, with everything the project needs:

- one README: question, method, results, limits, sources, how to run;
- code that runs on the public weights, and imports the repository's scripts instead of copying them;
- a CPU test, `test_<technique>.py`, on a toy model;
- its data files, and the images that only it uses.

Add a row to `research/README.md`, the only index.

Results that didn't work are worth adding. Don't commit weights, captures or datasets: put them on Hugging Face and link to them.
