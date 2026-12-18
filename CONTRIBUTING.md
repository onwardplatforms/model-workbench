# Contributing

Thanks for helping. Issues and pull requests are welcome.

## Development setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -t . -v
```

The tests use only the standard library. They need no GPU, network or accounts: RunPod
is replaced by an in-process fake of its REST v2 API, and training uses the simulated
executor. They take about 15 seconds.

### Real training test (optional)

With a Python environment that has the `[train]` extras and a small model in your
Hugging Face cache:

```bash
WORKBENCH_TEST_ML_PYTHON=/path/to/venv/bin/python \
HF_HUB_OFFLINE=1 WORKBENCH_TEST_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
python -m unittest tests.test_real_training -v
```

It runs LoRA training, checkpoint scoring, an evaluation run and a local deployment with
a chat request. It takes under a minute on an Apple M-series laptop.

## Guidelines

- The app, worker and runner use only the Python standard library. Keep it that way.
  ML libraries belong in `workbench/trainers/` and are imported inside functions.
- The web app is plain JavaScript with no build step. Create DOM with `h()` and never
  insert data with `innerHTML`.
- Anything that can cost money must be off by default, confirmed explicitly and covered
  by a test that uses the fake provider.
- Add a test for each behavior change.
- Example data must be synthetic or clearly licensed for redistribution.

## Regenerating the example data

```bash
python scripts/generate_examples.py
```
