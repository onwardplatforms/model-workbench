# Model Workbench

**by [Infracodebase](https://infracodebase.com)**

Fine-tune an open model on your own data, check that it actually got better, and put it
somewhere you can use it, from one small app that runs on your computer.

1. **Pick a model** from Hugging Face. It is pinned to an exact commit.
2. **Bring your data**: JSONL or CSV in chat, prompt/completion or plain-text form.
3. **Write a recipe**: LoRA or full fine-tuning, with plain-language settings.
4. **Train** on this computer (NVIDIA, Apple Silicon or CPU) or on a RunPod GPU.
   Loss, checkpoints and scores stream into the browser live.
5. **Evaluate**: every checkpoint is scored on your evaluation suite after training,
   next to the untouched base model, and the best checkpoint is selected for you.
6. **Deploy**: chat with it locally, publish it to Hugging Face, or serve it on RunPod
   behind an OpenAI-compatible endpoint.

All of it works from the browser, the command line, or any AI agent over MCP.

The app itself needs nothing but Python 3.10+. No database server, no Docker, no
Node.js, and no build step. The machine-learning libraries are only needed where
training actually happens.

## Quick start

You need **Python 3.10 or newer**. Check with `python3 --version`. macOS ships 3.9, so
install a newer one first (`brew install python@3.12`, or
[python.org](https://www.python.org/downloads/)) and use `python3.12` below.

```bash
git clone https://github.com/onwardplatforms/model-workbench
cd model-workbench
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[train]'        # or: pip install -e .  (no local training)

workbench doctor                 # checks Python, GPU, disk and optional settings
workbench demo                   # loads a synthetic example dataset, suite and recipes
workbench up --open              # http://127.0.0.1:8420
```

In the app, add `Qwen/Qwen2.5-0.5B-Instruct` on **Models**, then **New run** with the
**LoRA quick start** recipe. On an Apple M-series laptop that run takes about a minute
and lifts the example suite score from roughly 60% (base model) to roughly 90%.

No GPU or ML libraries yet? Choose the **Try it: simulated run** recipe. It goes through
the whole lifecycle with realistic numbers and loads no model.

Everything is kept in `~/.model-workbench` (change it with `WORKBENCH_HOME`).

## What you can do

| Area | What it does |
| --- | --- |
| Models | Look up any Hugging Face model, pin the commit, detect whether it can be trained, show license, size and gating. Works offline from your HF cache. |
| Data | Upload or import from Hugging Face, validate every row with line-level errors, deduplicate, split deterministically into train and held-out sets, and store immutable versions with a content digest. Browse and search records. |
| Recipes | Reusable settings for LoRA or full fine-tuning: epochs, learning rate, LoRA rank, sequence length, checkpoints and more, with help text and validation. |
| Runs | A guided form that only offers model, recipe, data and provider combinations that can run. Live charts, logs, hardware, checkpoints, cost, Stop, and the exact frozen configuration. |
| Evaluations | Suites with exact, contains, regex and field-by-field JSON scorers. Score base models and checkpoints, inspect every answer, and compare results on the same suite version. |
| Deploy | Local OpenAI-style server plus a chat playground. Publish to Hugging Face (private by default). Serve on RunPod with vLLM, with auto-stop and a spending cap. |
| Resources | Every process and pod the workbench started, plus any other pods on your RunPod account, so nothing keeps billing unnoticed. |

## Use it from an AI agent (MCP)

```bash
claude mcp add model-workbench -- workbench mcp     # or any MCP client: command "workbench", args ["mcp"]
```

Agents get tools for the whole loop: add a model, upload data, write a recipe, check
compatibility, train, wait, compare checkpoint scores, evaluate, deploy and chat. Paid or
public actions still need an explicit `LAUNCH` or `PUBLISH` confirmation. See
[docs/mcp.md](docs/mcp.md).

## Command line

Each command prints the record it created, including its `id`. Recipes
can also be referred to by name.

```bash
workbench model add Qwen/Qwen2.5-0.5B-Instruct
workbench dataset add "My data" data.jsonl
workbench suite add "My checks" checks.jsonl
workbench recipe add --name quick --config '{"epochs": 2}' --suite <suite-id>
workbench run train --model <id> --recipe quick --dataset <id> --wait
workbench eval --run <run-id> --suite <suite-id> --wait
workbench run list
```

## Documentation

- [Data and suite formats](docs/data-formats.md)
- [Using it from an AI agent (MCP)](docs/mcp.md)
- [Training on RunPod](docs/runpod.md)
- [Deploying and publishing](docs/deploying.md)
- [Architecture and the runner event protocol](docs/architecture.md)
- [Configuration reference](docs/configuration.md)
- [Security model](SECURITY.md)
- [Contributing and running the tests](CONTRIBUTING.md)

## Status and limitations

This is an early release. Read this before relying on it:

- Training supports causal language models (`*ForCausalLM`) through Transformers and
  PEFT. Vision, audio, encoder-only and multi-GPU training are not implemented.
- The app has **no login**. It binds to `127.0.0.1` and is meant for one person on one
  machine. Do not expose the app port to a network.
- The RunPod integration is covered by tests against a faithful fake of the RunPod REST
  v2 API, including running the real pod start command and bootstrap. It has not yet
  been verified against a live RunPod account by the maintainers. The default container
  images are configurable, and you should pin them (see [docs/runpod.md](docs/runpod.md)).
- A remote run that is interrupted restarts training from the beginning; it does not
  resume from the last checkpoint.
- Cost shown during a run is an estimate from the quoted hourly rate. Your RunPod bill
  is the source of truth.
- Large full fine-tunes upload only the final model, not every checkpoint.

## Built by Infracodebase

Model Workbench is built and maintained by [Infracodebase](https://infracodebase.com).
We use it to train our frontier decision models: infrastructure code in, security
verdicts out. [Learn more at infracodebase.com](https://infracodebase.com).

The workbench is general purpose. It contains none of our models, data or recipes, and
it works the same for any text model and task you bring.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Models and datasets you
use keep their own licenses. Check them before training on or publishing anything.
