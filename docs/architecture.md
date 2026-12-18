# Architecture

```
workbench/
  server.py        HTTP: web app + JSON API, and the runner-only gateway
  platform.py      records, run creation, worker loop, deployments, publishing
  db.py            SQLite (WAL) schema and access
  datasets.py      dataset versions and evaluation suites
  recipes.py       allowlisted executors, recipe validation, compatibility
  events.py        the runner event contract and its idempotent ingestion
  hf.py            Hugging Face metadata (standard library only)
  providers/       local processes and RunPod REST v2
  runner/          shipped to remote machines: agent, bootstrap, protocol
  trainers/        executors: sft (LoRA/full), evaluate, serve, publish, simulate
  web/             the browser app (no build step)
```

## Principles

- **The database is the source of truth.** Closing the browser or restarting the app does
  not stop a run. Local jobs run in their own process session. On restart the worker
  re-attaches to them by process id, and to pods by id.
- **Runs are immutable snapshots.** A run records the model commit, the recipe revision
  and resolved settings, the dataset version and digest, the suite digest, and the
  provider terms (GPU, quoted price, cap). Editing a recipe never changes a past run.
- **Contracts, not names.** Models declare an interface (`causal-lm`), datasets declare a
  format (`chat/v1`, …), and executors declare which interfaces, formats and providers they
  accept. The UI filters choices with the same check the API enforces.
- **Executors are allowlisted code.** A recipe configures an executor. It cannot run an
  arbitrary command.
- **One event stream for every executor and provider.** Local and remote runs report the
  same way, so the UI does not care where training happens.
- **Post-training selection.** Training saves evenly spaced checkpoints with held-out loss
  and does not pause to generate text. Afterwards every checkpoint is scored on the
  suite, and the best (suite score, then held-out loss) is selected and copied to `final/`.
- **Nothing billable without consent.** RunPod mutations need a configuration switch and
  a typed confirmation per launch. Every run has a cap and is reconciled until the
  provider confirms the pod is gone.

## Run lifecycle

```
queued ──► starting ──► running ──► completed
   │           │            ├──────► failed      (trainer error, lost heartbeat, startup timeout)
   └───────────┴────────────┴──────► cancelled   (Stop, spending cap, deadline)
```

The worker, which runs inside `workbench up` or alone as `workbench worker`, does the
following once a second:

1. Claims queued runs and launches them (local process or RunPod pod).
2. Reconciles active runs: provider state, heartbeats, startup timeout, cost, deadline,
   and stop requests (with a grace period before force-termination).
3. Releases resources of finished runs and records final cost.
4. Health-checks deployments and enforces their auto-stop.
5. Runs queued Hugging Face publications.

Transient provider errors (rate limits, timeouts, 5xx) never fail a run. The worker
simply tries again on the next pass.

## Runner event protocol (`workbench.events/v1`)

A trainer prints one line per event to stdout:

```
@@wb {"type": "metric", "ts": 1765000000.0, "payload": {"step": 10, "values": {"loss": 1.2}}}
```

Other output lines become `log` events. The **runner agent** wraps the trainer and:

- numbers events from 1 and appends them to `events.jsonl` (fsync) before sending,
- sends unacknowledged events in order, retrying with jittered backoff,
- on remote machines uploads each artifact file before its `artifact` event; the server
  checks size and SHA-256,
- relays stop requests (`{"stop": true}` in an acknowledgement) to the trainer as SIGTERM,
  then SIGKILL after a grace period,
- reports `failed` with the last output lines if the trainer dies without a terminal event.

The server stores events by `(run, seq)`, ignores duplicates, and acknowledges the highest
contiguous sequence. Event types:

| type | payload |
| --- | --- |
| `phase` | `phase`, `progress` (0–1), optional `message` |
| `log` | `message`, optional `level` |
| `metric` | `step`, optional `epoch`, `values` (name → number) |
| `resource` | device and hardware details |
| `heartbeat` | — |
| `checkpoint` | `step`, `path` (relative to the run output), optional `eval_loss` |
| `evaluation` | `target` (`base`, `checkpoint:<step>`, …), optional `step`, `metrics`, `samples`, `suite_digest` |
| `selection` | `best_step`, `metric`, `value` |
| `artifact` | `name` (relative path), `kind`, `bytes`, `sha256` |
| `completed` / `failed` / `cancelled` | `summary` / `error` / `reason` |

To add a trainer, write a module that reads the spec JSON passed as its only argument and
emits these events, then register an `Executor` in `recipes.py`.

## Storage layout

```
~/.model-workbench/
  workbench.db              SQLite database
  runner-secret             HMAC key for per-run tokens (0600)
  datasets/<name>/v<N>/     train.jsonl, eval.jsonl, manifest.json (read-only)
  suites/<name>/v<N>/       suite.jsonl (read-only)
  runs/<run-id>/            spec.json, events.jsonl, trainer.log, output/
  deployments/<id>/         server log
```
