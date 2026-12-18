# Using the workbench from an AI agent (MCP)

`workbench mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server. Any
MCP client (Claude Code, Claude Desktop, Cursor, VS Code, your own agent) can use it to add
models, upload data, write recipes, train, evaluate and deploy, using the same records you
see in the browser.

```bash
workbench mcp                                 # stdio transport
workbench mcp --url http://127.0.0.1:8420     # use a workbench that is already running
```

If no workbench is running, `workbench mcp` starts one inside its own process (app,
worker and, if configured, the runner gateway). You can open the browser at the usual
address to watch what the agent is doing. If `workbench up` is already running, the MCP
server simply talks to it.

## Connect a client

**Claude Code**

```bash
claude mcp add model-workbench -- workbench mcp
```

**Claude Desktop, Cursor and other clients** (JSON config)

```json
{
  "mcpServers": {
    "model-workbench": {
      "command": "workbench",
      "args": ["mcp"],
      "env": { "WORKBENCH_PYTHON": "/path/to/training/venv/bin/python" }
    }
  }
}
```

Use the full path to `workbench` (for example `.venv/bin/workbench`) if the client does not
inherit your shell's `PATH`.

## Tools

| Tool | What it does |
| --- | --- |
| `workbench_status` | Version, training libraries, Hugging Face and RunPod readiness, and the methods with every setting |
| `load_examples` | Synthetic example dataset, suite and starter recipes |
| `list_models`, `add_model` | Look up and pin a Hugging Face model |
| `list_datasets`, `create_dataset`, `import_dataset_from_hub`, `browse_dataset` | Training data, with validation errors by record |
| `list_suites`, `create_suite` | Evaluation suites |
| `list_recipes`, `create_recipe`, `update_recipe` | Training settings |
| `check_compatibility` | Whether a model, recipe, dataset and provider can run together, and why not |
| `list_runpod_gpus` | GPU prices and stock |
| `start_training_run`, `list_runs`, `get_run`, `get_run_metrics`, `wait_for_run`, `stop_run` | Run training and follow it |
| `evaluate`, `list_evaluation_results` | Score base models and checkpoints, and compare them |
| `deploy`, `list_deployments`, `chat`, `stop_deployment` | Serve a model and talk to it |
| `publish_run` | Upload to Hugging Face |
| `list_resources` | Everything that is running or billing |

`create_dataset` and `create_suite` take either `content` (the JSONL text) or `path` (a file
on the machine running the workbench).

## A typical session

> Fine-tune Qwen2.5-0.5B-Instruct on ./support.jsonl, score it on ./checks.jsonl and let me
> try it.

An agent would call `add_model`, `create_dataset`, `create_suite`, `create_recipe` (with the
suite attached), `check_compatibility`, `start_training_run`, `wait_for_run`, read the
checkpoint scores from the result, then `deploy` and `chat`.

## Money and publishing

The safeguards in the browser also apply to agents:

- `start_training_run` and `deploy` with `provider: "runpod"` fail unless RunPod launches
  are enabled (`WORKBENCH_RUNPOD_ENABLED=1`) and the call includes a GPU, a spending cap
  and `confirm: "LAUNCH"`.
- `publish_run` needs `WORKBENCH_HF_PUBLISHING_ENABLED=1` and `confirm: "PUBLISH"`.

The tool descriptions tell agents to send those confirmations only after the person has
approved the price or destination. Your MCP client's own approval prompts are a second
check. Keep them on for these tools.

The MCP server has the same access as the browser app. Only connect agents you trust
with your training data and your RunPod and Hugging Face accounts.
