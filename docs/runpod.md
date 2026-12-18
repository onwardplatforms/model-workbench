# Training on RunPod

RunPod rents GPUs by the hour. The workbench can start a pod for a run, stream its
progress back to your browser, collect the trained files, and delete the pod when the run
ends.

**This costs money.** Launches are off until you turn them on, every launch asks you to
type `LAUNCH` after showing the hourly price, and every RunPod run needs a spending cap.

## How it works

```
your computer                                       RunPod pod
┌──────────────────────────────┐                    ┌──────────────────────────────┐
│ app :8420 (browser, API)     │  RunPod REST API   │ bootstrap.py                 │
│ worker ──────────────────────┼──────────────────► │  ├─ downloads bundle         │
│ runner gateway :8421 ◄───────┼── HTTPS tunnel ────┤  ├─ installs Transformers    │
│   (runner endpoints only)    │   events, uploads  │  └─ runner agent ─ trainer   │
└──────────────────────────────┘                    └──────────────────────────────┘
```

1. The worker creates a pod from a public PyTorch image with a short start command.
2. The pod downloads a **bundle** (the runner code, the run's frozen configuration, and
   exactly the dataset version you chose) using a per-run token.
3. The trainer's events (metrics, checkpoints, scores, logs) are sent to the **runner
   gateway**. Trained files are uploaded and their SHA-256 is verified by your computer.
4. When the run completes, fails or is stopped, or reaches its spending cap or deadline,
   the worker deletes the pod and reads its state back to confirm it is gone.

The pod gets only: the control-plane URL, the run id, a per-run token that stops working
when the run ends, and, if you tick the box, your Hugging Face token. It never gets your
RunPod API key.

## Setup

1. **API key.** Create one at <https://www.runpod.io/console/user/settings> and set
   `RUNPOD_API_KEY`. With only the key set, the app can show GPU prices and stock and list
   your pods, but it cannot start or stop anything.
2. **Turn launches on:** `WORKBENCH_RUNPOD_ENABLED=1`.
3. **Give pods a way to reach you.** Pods call back over HTTPS. Start the runner gateway
   and publish it with any tunnel you trust:

   ```bash
   export WORKBENCH_GATEWAY_PORT=8421
   # e.g. cloudflared tunnel --url http://127.0.0.1:8421
   #   or ngrok http 8421, or tailscale funnel 8421
   export WORKBENCH_PUBLIC_URL=https://<your-tunnel-hostname>
   workbench up
   ```

   The gateway answers **only** the runner endpoints (authenticated with per-run tokens)
   and `/api/health`. Never tunnel the app port (8420): the app has no login.

4. **Try it cheaply.** Create a recipe with the *simulated* method, allow RunPod, pick the
   cheapest GPU and a $0.50 cap. This checks the whole path (pod, bundle, tunnel, events,
   uploads, teardown) in a few minutes without loading a model.

Put these settings in `~/.model-workbench/.env` to keep them out of your shell history:

```bash
RUNPOD_API_KEY=...
WORKBENCH_RUNPOD_ENABLED=1
WORKBENCH_GATEWAY_PORT=8421
WORKBENCH_PUBLIC_URL=https://training.example.com
```

## Choosing a GPU

The New run page lists GPUs with at least the estimated memory for your model and recipe,
with live price and stock. The estimate is rough:

| Model size | LoRA (bf16) | Full fine-tune |
| --- | --- | --- |
| 0.5B | ~4 GB | ~12 GB |
| 1.5B | ~7 GB | ~30 GB |
| 7B | ~21 GB | ~128 GB (needs multiple GPUs; not supported) |

(Batch size 4, sequence length 1024. Treat these as a starting point, not a guarantee.)

If a run fails with an out-of-memory error, lower **Batch size** or **Max sequence
length**, turn on **Gradient checkpointing**, or choose a larger GPU.

## Images

| Variable | Default | Used for |
| --- | --- | --- |
| `WORKBENCH_RUNPOD_TRAIN_IMAGE` | `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` | training and evaluation |
| `WORKBENCH_RUNPOD_SERVE_IMAGE` | `vllm/vllm-openai:latest` | deployments |

The training image needs `python3` and PyTorch with CUDA. The bootstrap installs
Transformers, PEFT and friends with pip if they are missing. Pin both images to a tag you
have tested. `latest` can change under you. Pod setup output appears in the pod's logs
in the RunPod console.

## Storage

By default a pod uses only its container disk, which is deleted with the pod. Everything
worth keeping (checkpoints for LoRA, the final model, scores and logs) is already on your
computer by then. Set `RUNPOD_NETWORK_VOLUME_ID` to mount a network volume at `/workspace`
to keep the Hugging Face download cache between runs. Network volumes bill separately.

## Costs and safety nets

- **Spending cap** (required): the run is stopped when the estimated cost (hourly rate ×
  time since launch) reaches it.
- **Deadline** (optional): a hard time limit.
- **Stop**: the trainer saves a checkpoint and exits, then the pod is deleted. If the
  trainer does not respond within about two and a half minutes, the pod is deleted anyway.
- **Heartbeats**: if a running pod goes silent for `WORKBENCH_HEARTBEAT_TIMEOUT` seconds
  (default 600), the pod is deleted and the run marked failed. A pod that never reports
  in is deleted after `WORKBENCH_STARTUP_TIMEOUT` (default 1800).
- **Resources page**: shows every pod on your account, including ones the workbench did
  not start, so you can spot anything still billing.

If the workbench itself is stopped while a pod runs, the pod keeps running and keeps its
unsent events on disk. When you start the workbench again it reconnects and catches up.
Caps and deadlines are only enforced while the workbench is running.
