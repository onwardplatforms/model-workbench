# Configuration

Settings come from environment variables, then `~/.model-workbench/.env` (or
`$WORKBENCH_HOME/.env`), then `./.env`. Real environment variables win.

| Variable | Default | Meaning |
| --- | --- | --- |
| `WORKBENCH_HOME` | `~/.model-workbench` | Where the database, data and run files live |
| `WORKBENCH_HOST` | `127.0.0.1` | App bind address. There is no login, so keep it on loopback |
| `WORKBENCH_PORT` | `8420` | App port |
| `WORKBENCH_ALLOWED_HOSTS` | — | Extra Host header values to accept (comma separated) |
| `WORKBENCH_PYTHON` | the app's Python | Python used for training, evaluation and serving. Point it at a separate environment that has the `[train]` extras |
| `HF_TOKEN` | — | Hugging Face token: gated models, private datasets, publishing |
| `HF_HOME` | HF default | Hugging Face cache location, passed to trainers |
| `HF_HUB_OFFLINE` | — | `1` to forbid downloads (models must already be cached) |
| `WORKBENCH_HF_PUBLISHING_ENABLED` | `0` | `1` allows uploads to Hugging Face |
| `RUNPOD_API_KEY` | — | RunPod key (read-only use until launches are enabled) |
| `WORKBENCH_RUNPOD_ENABLED` | `0` | `1` allows creating and deleting pods |
| `RUNPOD_API_URL` | `https://api.runpod.io/v2` | RunPod REST v2 base URL |
| `WORKBENCH_RUNPOD_CLOUD` | `SECURE` | `SECURE` or `COMMUNITY` |
| `RUNPOD_NETWORK_VOLUME_ID` | — | Mount this network volume at `/workspace` on training pods |
| `WORKBENCH_RUNPOD_TRAIN_IMAGE` | see [runpod.md](runpod.md) | Training image |
| `WORKBENCH_RUNPOD_SERVE_IMAGE` | `vllm/vllm-openai:latest` | Serving image |
| `WORKBENCH_GATEWAY_PORT` | — | Port for the runner-only gateway (needed for RunPod) |
| `WORKBENCH_PUBLIC_URL` | — | HTTPS URL that reaches the gateway |
| `WORKBENCH_HEARTBEAT_TIMEOUT` | `600` | Seconds without events before a running job is failed |
| `WORKBENCH_STARTUP_TIMEOUT` | `1800` | Seconds for a launched job to report in |
| `WORKBENCH_RUNNER_SECRET` | generated | HMAC key for runner tokens. Generated into `runner-secret` if unset |

Using a separate Python for training keeps heavy libraries out of the app environment:

```bash
python3 -m venv ~/.venvs/train && ~/.venvs/train/bin/pip install torch transformers peft safetensors huggingface_hub
WORKBENCH_PYTHON=~/.venvs/train/bin/python workbench up
```
