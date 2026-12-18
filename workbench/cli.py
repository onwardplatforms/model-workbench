"""Command line interface.

    workbench up              start the web app and worker (http://127.0.0.1:8420)
    workbench doctor          check this computer and your configuration
    workbench demo            load the synthetic example dataset, suite and recipes
    workbench model add REPO  add a Hugging Face model
    workbench run train ...   queue a training run (add --wait to follow it here)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

import workbench
from workbench.config import load_settings
from workbench.demo import load_demo
from workbench.platform import ValidationError, Workbench

def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, default=str))


def _workbench(args: argparse.Namespace) -> Workbench:
    overrides = {}
    if getattr(args, "port", None):
        overrides["WORKBENCH_PORT"] = str(args.port)
    if getattr(args, "host", None):
        overrides["WORKBENCH_HOST"] = args.host
    return Workbench(load_settings(overrides))


# ---------------------------------------------------------------- commands

def cmd_up(args: argparse.Namespace) -> int:
    from workbench.server import serve

    wb = _workbench(args)
    if wb.settings.host not in ("127.0.0.1", "localhost", "::1"):
        print("Warning: the app has no login. Binding beyond localhost exposes it to your network.", file=sys.stderr)
    if args.open:
        webbrowser.open(wb.settings.local_url)
    serve(wb, with_worker=not args.no_worker, quiet=not args.verbose)
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    wb = _workbench(args)
    print("Worker running. Press Ctrl+C to stop.", flush=True)
    try:
        while True:
            wb.tick()
            time.sleep(wb.settings.worker_interval)
    except KeyboardInterrupt:
        return 0


def doctor_report(wb: Workbench) -> list[tuple[str, bool | None, str]]:
    settings = wb.settings
    checks: list[tuple[str, bool | None, str]] = []
    checks.append(("Python for the app", sys.version_info >= (3, 10), sys.version.split()[0]))
    probe = ("import json,torch,transformers,peft;d='cuda' if torch.cuda.is_available() else "
             "('mps' if getattr(torch.backends,'mps',None) and torch.backends.mps.is_available() else 'cpu');"
             "print(json.dumps({'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'device':d}))")
    try:
        result = subprocess.run([settings.python, "-c", probe], capture_output=True, text=True, timeout=180)
        if result.returncode == 0:
            info = json.loads(result.stdout.strip().splitlines()[-1])
            checks.append(("Training libraries", True, f"torch {info['torch']}, transformers {info['transformers']}, peft {info['peft']} ({settings.python})"))
            device = info["device"]
            checks.append(("Local accelerator", device != "cpu", {"cuda": "NVIDIA GPU (CUDA)", "mps": "Apple GPU (MPS)"}.get(device, "CPU only: training works but is slow")))
        else:
            checks.append(("Training libraries", False, f"not importable with {settings.python}. Install with: pip install 'model-workbench[train]' or set WORKBENCH_PYTHON"))
    except (OSError, subprocess.TimeoutExpired) as error:
        checks.append(("Training libraries", False, f"could not run {settings.python}: {error}"))
    free = shutil.disk_usage(settings.home).free / 2**30
    checks.append(("Free disk space", free > 20, f"{free:.0f} GB free in {settings.home}"))
    checks.append(("Hugging Face token", None if not settings.hf_token else True,
                   "set" if settings.hf_token else "not set (fine for public models; needed for gated models and publishing)"))
    blockers = wb.runpod.blockers()
    checks.append(("RunPod", None if blockers else True, "ready" if not blockers else "optional; " + " ".join(blockers)))
    return checks


def cmd_doctor(args: argparse.Namespace) -> int:
    wb = _workbench(args)
    print(f"Model Workbench {workbench.__version__}  (data: {wb.settings.home})\n")
    failed = False
    for name, ok, detail in doctor_report(wb):
        mark = "ok  " if ok else ("--  " if ok is None else "FAIL")
        failed |= ok is False and name in ("Python for the app",)
        print(f"  [{mark}] {name}: {detail}")
    print("\nOnly the app's Python is required. The rest unlock real training, RunPod and publishing.")
    return 1 if failed else 0


def cmd_demo(args: argparse.Namespace) -> int:
    wb = _workbench(args)
    _print(load_demo(wb, args.model, args.offline))
    print(f"\nOpen {wb.settings.local_url} after running 'workbench up'.")
    return 0


def cmd_model(args: argparse.Namespace) -> int:
    wb = _workbench(args)
    if args.action == "add":
        _print(wb.add_model(args.repo, args.revision, offline=args.offline))
    else:
        for model in wb.models():
            print(f"{model['id']}  {model['repo']}@{model['sha'][:10]}  {model['interface']}  {model['parameters'] or '?'} params")
    return 0


def cmd_dataset(args: argparse.Namespace) -> int:
    wb = _workbench(args)
    if args.action == "add":
        path = Path(args.file)
        _print(wb.datasets.create(args.name, path.read_bytes(), filename=path.name, fmt=args.format, eval_fraction=args.eval_fraction))
    else:
        for item in wb.datasets.list():
            print(f"{item['id']}  {item['name']} v{item['version']}  {item['format']}  {item['train_rows']} train / {item['eval_rows']} eval")
    return 0


def cmd_suite(args: argparse.Namespace) -> int:
    wb = _workbench(args)
    if args.action == "add":
        path = Path(args.file)
        _print(wb.suites.create(args.name, path.read_bytes(), filename=path.name))
    else:
        for item in wb.suites.list():
            print(f"{item['id']}  {item['name']} v{item['version']}  {item['items']} items")
    return 0


def cmd_recipe(args: argparse.Namespace) -> int:
    wb = _workbench(args)
    if args.action == "add":
        _print(wb.recipes.create({"name": args.name, "executor": args.executor, "config": json.loads(args.config or "{}"),
                                  "suite_id": args.suite, "providers": args.providers}))
    else:
        for item in wb.recipes.list():
            print(f"{item['id']}  {item['name']}  ({item['executor']})  providers={','.join(item['providers'])}")
    return 0


def _serve_in_background(wb: Workbench) -> bool:
    """Start the API so a local runner can report in. False if 'workbench up' already serves this port."""
    import threading

    from workbench.server import make_server

    try:
        server = make_server(wb, wb.settings.host, wb.settings.port, quiet=True)
    except OSError:
        return False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return True


def follow(wb: Workbench, run_id: str, worker: bool) -> int:
    if worker and not _serve_in_background(wb):
        print(f"'workbench up' is already running on {wb.settings.local_url}; following the run from there.")
        worker = False
    last_seq = 0
    while True:
        if worker:
            wb.tick()
        for event in wb.events.events(run_id, last_seq):
            last_seq = event["seq"]
            payload = event["payload"]
            if event["type"] == "metric" and payload["step"] % 5 == 0:
                print(f"  step {payload['step']}: " + ", ".join(f"{k}={v:.4g}" for k, v in payload["values"].items() if isinstance(v, (int, float))))
            elif event["type"] == "evaluation":
                metrics = payload.get("metrics") or {}
                score = metrics.get("score")
                print(f"  evaluation {payload.get('target', '')}: " + (f"score {score:.1%}" if isinstance(score, (int, float)) else "no score")
                      + (f", fully correct {metrics['fully_correct']:.1%}" if isinstance(metrics.get("fully_correct"), (int, float)) else "")
                      + (f" on {metrics['items']} items" if metrics.get("items") else ""))
            elif event["type"] == "checkpoint":
                print(f"  checkpoint at step {payload.get('step')}" + (f", held-out loss {payload['eval_loss']:.4g}" if isinstance(payload.get("eval_loss"), (int, float)) else ""))
            elif event["type"] == "selection":
                print(f"  selected checkpoint {payload.get('best_step')} ({payload.get('metric')} {payload.get('value'):.4g})")
            elif event["type"] in ("completed", "failed", "cancelled"):
                print(f"  {event['type']}: {json.dumps(payload)[:300]}")
            elif event["type"] == "log" and payload.get("level") in ("warning", "error"):
                print(f"  {payload['message']}")
        run = wb.run(run_id)
        if run and run["status"] in ("completed", "failed", "cancelled"):
            print(f"Run {run_id} {run['status']}." + (f" {run['error']}" if run.get("error") else ""))
            if worker:
                for _ in range(10):  # let the worker release the resource
                    wb.tick()
                    time.sleep(0.2)
            return 0 if run["status"] == "completed" else 1
        time.sleep(1)


def cmd_run(args: argparse.Namespace) -> int:
    wb = _workbench(args)
    try:
        if args.action == "train":
            run = wb.create_run({"model_id": args.model, "recipe_id": (wb.recipes.get(args.recipe) or {}).get("id"),
                                 "dataset_id": args.dataset, "provider": args.provider, "name": args.name})
            print(f"Queued run {run['id']} ({run['name']}).")
            if args.wait:
                print("Following here. Keep this terminal open, or use 'workbench up' to watch in the browser.")
                return follow(wb, run["id"], worker=True)
            print("Start 'workbench up' (or 'workbench worker') to run it.")
        elif args.action == "list":
            for run in wb.runs():
                print(f"{run['id']}  {run['status']:<9} {run['kind']:<8} {run['name']}  {run['model_repo'] or ''}")
        elif args.action == "show":
            _print(wb.run_detail(args.id))
        elif args.action == "stop":
            _print(wb.request_stop(args.id))
    except ValidationError as error:
        print(f"Error: {error}", file=sys.stderr)
        for issue in error.issues:
            print(f"  - {issue.get('field')}: {issue.get('message')}", file=sys.stderr)
        return 2
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    wb = _workbench(args)
    try:
        data = {"suite_id": args.suite, "provider": "local", "config": {"max_items": args.max_items}}
        data.update({"target": "checkpoint", "run_id": args.run, "step": args.step} if args.run else {"target": "base", "model_id": args.model})
        run = wb.create_evaluation(data)
    except ValidationError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    print(f"Queued evaluation {run['id']}.")
    return follow(wb, run["id"], worker=True) if args.wait else 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from workbench import mcp

    return mcp.main(args.url)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="workbench", description="Fine-tune, evaluate and deploy open models.")
    parser.add_argument("--version", action="version", version=f"model-workbench {workbench.__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    up = sub.add_parser("up", help="start the web app and worker")
    up.add_argument("--port", type=int)
    up.add_argument("--host")
    up.add_argument("--open", action="store_true", help="open the browser")
    up.add_argument("--no-worker", action="store_true", help="serve only (run 'workbench worker' separately)")
    up.add_argument("--verbose", action="store_true")
    up.set_defaults(func=cmd_up)
    sub.add_parser("worker", help="run only the background worker").set_defaults(func=cmd_worker)
    sub.add_parser("doctor", help="check this computer and configuration").set_defaults(func=cmd_doctor)
    mcp_parser = sub.add_parser("mcp", help="serve the Model Context Protocol over stdio for AI agents")
    mcp_parser.add_argument("--url", help="use a running workbench at this URL instead of starting one")
    mcp_parser.set_defaults(func=cmd_mcp)

    demo = sub.add_parser("demo", help="load the synthetic example dataset, suite and recipes")
    demo.add_argument("--model", help="also add this Hugging Face model, e.g. Qwen/Qwen2.5-0.5B-Instruct")
    demo.add_argument("--offline", action="store_true", help="read the model from the local Hugging Face cache")
    demo.set_defaults(func=cmd_demo)

    model = sub.add_parser("model", help="manage models")
    model_sub = model.add_subparsers(dest="action", required=True)
    add = model_sub.add_parser("add")
    add.add_argument("repo")
    add.add_argument("--revision", default="main")
    add.add_argument("--offline", action="store_true")
    model_sub.add_parser("list")
    model.set_defaults(func=cmd_model)

    dataset = sub.add_parser("dataset", help="manage datasets")
    dataset_sub = dataset.add_subparsers(dest="action", required=True)
    add = dataset_sub.add_parser("add")
    add.add_argument("name")
    add.add_argument("file")
    add.add_argument("--format", choices=["chat/v1", "instruction/v1", "text/v1"])
    add.add_argument("--eval-fraction", type=float, default=0.1)
    dataset_sub.add_parser("list")
    dataset.set_defaults(func=cmd_dataset)

    suite = sub.add_parser("suite", help="manage evaluation suites")
    suite_sub = suite.add_subparsers(dest="action", required=True)
    add = suite_sub.add_parser("add")
    add.add_argument("name")
    add.add_argument("file")
    suite_sub.add_parser("list")
    suite.set_defaults(func=cmd_suite)

    recipe = sub.add_parser("recipe", help="manage recipes")
    recipe_sub = recipe.add_subparsers(dest="action", required=True)
    add = recipe_sub.add_parser("add")
    add.add_argument("--name", required=True)
    add.add_argument("--executor", default="sft")
    add.add_argument("--config", help="JSON settings, e.g. '{\"epochs\": 2}'")
    add.add_argument("--suite")
    add.add_argument("--providers", default="local")
    recipe_sub.add_parser("list")
    recipe.set_defaults(func=cmd_recipe)

    run = sub.add_parser("run", help="training runs")
    run_sub = run.add_subparsers(dest="action", required=True)
    train = run_sub.add_parser("train")
    train.add_argument("--model", required=True, help="model id (see 'workbench model list')")
    train.add_argument("--recipe", required=True, help="recipe id or name")
    train.add_argument("--dataset", required=True, help="dataset id")
    train.add_argument("--provider", default="local", choices=["local"], help="use the web app for RunPod launches")
    train.add_argument("--name")
    train.add_argument("--wait", action="store_true", help="run and follow here instead of in the background")
    run_sub.add_parser("list")
    show = run_sub.add_parser("show")
    show.add_argument("id")
    stop = run_sub.add_parser("stop")
    stop.add_argument("id")
    run.set_defaults(func=cmd_run)

    evaluate = sub.add_parser("eval", help="evaluate a model or checkpoint on a suite")
    evaluate.add_argument("--suite", required=True)
    group = evaluate.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", help="evaluate a base model")
    group.add_argument("--run", help="evaluate a checkpoint of this training run")
    evaluate.add_argument("--step", type=int, help="checkpoint step (default: the run's best)")
    evaluate.add_argument("--max-items", type=int, default=0)
    evaluate.add_argument("--wait", action="store_true")
    evaluate.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    from workbench.datasets import DatasetError
    from workbench.hf import HubError
    from workbench.providers.base import ProviderError

    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ValidationError, DatasetError, HubError, ProviderError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        for issue in getattr(error, "issues", []) or []:
            print(f"  - {issue.get('field', '')}: {issue.get('message', '')}", file=sys.stderr)
        for line in getattr(error, "errors", []) or []:
            print(f"  - {line}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
