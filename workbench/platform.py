"""The Workbench service: records, run creation, and the background worker.

Run statuses: queued -> starting -> running -> completed | failed | cancelled.
The worker owns provider side effects. It launches queued runs, reconciles running
ones with their provider, enforces stop requests, heartbeats, cost caps and deadlines,
and makes sure a finished run leaves no billable resource behind.
"""

from __future__ import annotations

import io
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import workbench
from workbench import hf
from workbench.config import Settings
from workbench.datasets import DatasetStore, SuiteStore
from workbench.db import Database
from workbench.events import TERMINAL_STATUSES, Broadcaster, EventIngestor, runner_token
from workbench.providers.base import LaunchSpec, ProviderDisabled, ProviderError, Resource, TransientProviderError
from workbench.providers.local import LocalProvider, child_environment
from workbench.providers.runpod import RunpodProvider, proxy_url
from workbench.recipes import EXECUTORS, RecipeStore, check_compatibility, executor
from workbench.util import dumps, new_id, now, random_token, slug

PACKAGE_ROOT = Path(workbench.__file__).resolve().parent
LAUNCH_CONFIRMATION = "LAUNCH"
ACTIVE_STATUSES = ("starting", "running")
STOP_GRACE_SECONDS = 150.0


class ValidationError(ValueError):
    def __init__(self, message: str, issues: list[dict[str, str]] | None = None):
        super().__init__(message)
        self.issues = issues or []


class Workbench:
    def __init__(self, settings: Settings, runpod: RunpodProvider | None = None):
        self.settings = settings
        self.db = Database(settings.db_path)
        self.broadcaster = Broadcaster()
        self.events = EventIngestor(self.db, settings.runs_dir, self.broadcaster)
        self.datasets = DatasetStore(self.db, settings.datasets_dir)
        self.suites = SuiteStore(self.db, settings.suites_dir)
        self.recipes = RecipeStore(self.db)
        self.local = LocalProvider()
        self.runpod = runpod or RunpodProvider(settings)
        self._ml_ready: tuple[float, bool] | None = None
        self._worker_thread: threading.Thread | None = None
        self._stop_worker = threading.Event()
        self._publishing: set[str] = set()

    # ================================================================ environment
    def ml_ready(self) -> bool:
        """Whether the configured training Python can import the ML stack (cached for a minute)."""
        if self._ml_ready and time.time() - self._ml_ready[0] < 60:
            return self._ml_ready[1]
        try:
            result = subprocess.run([self.settings.python, "-c", "import torch, transformers, peft"],
                                    capture_output=True, timeout=120)
            ready = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ready = False
        self._ml_ready = (time.time(), ready)
        return ready

    def system(self) -> dict[str, Any]:
        return {
            "version": workbench.__version__,
            "home": str(self.settings.home),
            "python": self.settings.python,
            "ml_ready": self.ml_ready(),
            "hf_token": bool(self.settings.hf_token),
            "hf_publishing_enabled": self.settings.hf_publishing_enabled,
            "runpod": {
                "api_key": bool(self.settings.runpod_api_key),
                "enabled": self.settings.runpod_enabled,
                "public_url": self.settings.public_url,
                "gateway_port": self.settings.gateway_port,
                "blockers": self.runpod.blockers(),
                "train_image": self.settings.runpod_train_image,
                "serve_image": self.settings.runpod_serve_image,
                "cloud": self.settings.runpod_cloud,
            },
            "executors": [item.describe() for item in EXECUTORS.values() if item.selectable],
            "launch_confirmation": LAUNCH_CONFIRMATION,
        }

    # ===================================================================== models
    def add_model(self, repo: str, revision: str = "main", *, offline: bool = False, fetch=None) -> dict[str, Any]:
        info = hf.lookup_model(repo, revision, token=self.settings.hf_token, fetch=fetch,
                               hf_home=self.settings.hf_home, offline=offline)
        existing = self.db.one("SELECT * FROM models WHERE repo=? AND sha=?", (info.repo, info.sha))
        if existing:
            return existing
        model_id = new_id()
        self.db.insert("models", {
            "id": model_id, "repo": info.repo, "revision": info.revision, "sha": info.sha,
            "name": info.repo.split("/")[-1], "interface": info.interface, "architecture": info.architecture,
            "parameters": info.parameters, "license": info.license, "gated": int(info.gated),
            "pipeline_tag": info.pipeline_tag, "source": info.source,
            "metadata": dumps({**info.metadata, "parameters_estimated": info.parameters_estimated}), "created_at": now(),
        })
        return self.model(model_id)  # type: ignore[return-value]

    def models(self) -> list[dict[str, Any]]:
        return self.db.all("SELECT * FROM models ORDER BY created_at DESC")

    def model(self, model_id: str) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM models WHERE id=?", (model_id,))

    def delete_model(self, model_id: str) -> None:
        if self.db.one("SELECT id FROM runs WHERE model_id=?", (model_id,)):
            raise ValidationError("This model has runs, so it is kept for their history.")
        self.db.execute("DELETE FROM models WHERE id=?", (model_id,))

    # ======================================================================= runs
    def _runpod_blockers(self) -> list[str]:
        return self.runpod.blockers(needs_callback=True)

    def compatibility(self, model_id: str | None, recipe_id: str | None, dataset_id: str | None, provider: str) -> dict[str, Any]:
        model = self.model(model_id) if model_id else None
        recipe = self.recipes.get(recipe_id) if recipe_id else None
        dataset = self.datasets.get(dataset_id) if dataset_id else None
        needs_ml = bool(recipe and executor(recipe["executor"]).requires_ml and provider == "local")
        return check_compatibility(model=model, recipe=recipe, dataset=dataset, provider=provider,
                                   runpod_blockers=self._runpod_blockers() if provider == "runpod" else None,
                                   ml_ready=self.ml_ready() if needs_ml else None)

    def _runpod_terms(self, data: dict[str, Any]) -> dict[str, Any]:
        gpu_type = str(data.get("gpu_type") or "")
        if not gpu_type:
            raise ValidationError("Choose a GPU.", [{"field": "gpu_type", "message": "Choose a GPU."}])
        if str(data.get("confirm") or "") != LAUNCH_CONFIRMATION:
            raise ValidationError(f"Type {LAUNCH_CONFIRMATION} to confirm a billable RunPod launch.",
                                  [{"field": "confirm", "message": "Billable launch not confirmed."}])
        cap = data.get("cost_cap_usd")
        if cap in (None, "") or float(cap) <= 0:
            raise ValidationError("Set a spending cap for RunPod runs.", [{"field": "cost_cap_usd", "message": "Required for RunPod."}])
        quote = self.runpod.quote(gpu_type)
        count = max(1, int(data.get("gpu_count") or 1))
        rate = float(quote["hourly_rate_usd"]) * count
        accepted = data.get("accepted_hourly_rate_usd")
        if accepted not in (None, "") and rate > float(accepted) + 1e-9:
            raise ValidationError(f"The price changed to ${rate:.2f}/hour. Review it and confirm again.",
                                  [{"field": "gpu_type", "message": "Price changed."}])
        return {"gpu_type": gpu_type, "gpu_name": quote["name"], "gpu_count": count, "hourly_rate_usd": rate,
                "memory_gb": quote["memory_gb"], "cloud": self.settings.runpod_cloud, "cost_cap_usd": float(cap),
                "share_hf_token": bool(data.get("share_hf_token"))}

    def create_run(self, data: dict[str, Any]) -> dict[str, Any]:
        provider = str(data.get("provider") or "local")
        check = self.compatibility(data.get("model_id"), data.get("recipe_id"), data.get("dataset_id"), provider)
        if not check["ok"]:
            raise ValidationError("This combination cannot run yet.", check["issues"])
        model = self.model(data["model_id"])
        recipe = self.recipes.get(data["recipe_id"])
        dataset = self.datasets.get(data["dataset_id"])
        assert model and recipe and dataset
        item = executor(recipe["executor"])
        overrides = data.get("config_overrides") or {}
        config = item.validate({**recipe["config"], **overrides})
        suite = self.suites.get(recipe["suite_id"]) if recipe.get("suite_id") else None
        terms = self._runpod_terms(data) if provider == "runpod" else {}
        cap = terms.get("cost_cap_usd") or (float(data["cost_cap_usd"]) if data.get("cost_cap_usd") not in (None, "") else None)
        deadline_hours = data.get("deadline_hours")
        run_id = new_id()
        name = str(data.get("name") or "").strip() or f"{slug(model['name'], 24)}-{slug(recipe['name'], 20)}-{run_id[:4]}"
        snapshot = {
            "workbench": workbench.__version__,
            "model": {key: model[key] for key in ("id", "repo", "revision", "sha", "interface", "parameters", "architecture")},
            "recipe": {"id": recipe["id"], "name": recipe["name"], "revision": recipe["revision"], "executor": item.id},
            "config": config,
            "dataset": {key: dataset[key] for key in ("id", "name", "version", "format", "digest", "rows", "train_rows", "eval_rows")},
            "suite": {key: suite[key] for key in ("id", "name", "version", "digest", "items")} if suite else None,
            "provider": {"name": provider, **terms},
            "warnings": check["warnings"],
            "estimated_memory_gb": check.get("estimated_memory_gb"),
        }
        self.db.insert("runs", {
            "id": run_id, "name": name[:120], "kind": "train", "status": "queued", "provider": provider, "executor": item.id,
            "model_id": model["id"], "recipe_id": recipe["id"], "dataset_id": dataset["id"], "suite_id": suite["id"] if suite else None,
            "snapshot": dumps(snapshot), "cost_cap_usd": cap,
            "deadline_at": now() + float(deadline_hours) * 3600 if deadline_hours not in (None, "") else None,
            "hourly_rate_usd": terms.get("hourly_rate_usd", 0.0), "cost_usd": 0.0, "created_at": now(),
        })
        return self.run(run_id)  # type: ignore[return-value]

    def create_evaluation(self, data: dict[str, Any]) -> dict[str, Any]:
        provider = str(data.get("provider") or "local")
        suite = self.suites.get(str(data.get("suite_id") or ""))
        if not suite:
            raise ValidationError("Choose an evaluation suite.", [{"field": "suite_id", "message": "Required."}])
        target_kind = data.get("target", "base")
        target: dict[str, Any] = {"kind": target_kind}
        if target_kind == "base":
            model = self.model(str(data.get("model_id") or ""))
            if not model:
                raise ValidationError("Choose a model.", [{"field": "model_id", "message": "Required."}])
        elif target_kind == "checkpoint":
            source = self.run(str(data.get("run_id") or ""))
            if not source or source["kind"] != "train":
                raise ValidationError("Choose a training run.", [{"field": "run_id", "message": "Required."}])
            step = int(data.get("step") or source.get("best_step") or 0)
            checkpoint = self.db.one("SELECT * FROM checkpoints WHERE run_id=? AND step=?", (source["id"], step))
            if not checkpoint:
                raise ValidationError("That checkpoint does not exist.", [{"field": "step", "message": "Unknown checkpoint."}])
            folder = self.events.output_dir(source["id"]) / checkpoint["path"]
            if source["executor"] == "simulate":
                raise ValidationError("Simulated checkpoints have no weights to evaluate.")
            if not folder.is_dir():
                raise ValidationError("This checkpoint's files are not on this computer.")
            model = self.model(source["model_id"])
            target.update(run_id=source["id"], step=step, adapter_path=str(folder))
        else:
            raise ValidationError("target must be 'base' or 'checkpoint'")
        assert model
        if model["interface"] != "causal-lm":
            raise ValidationError("Only causal language models can be evaluated.")
        item = EXECUTORS["evaluate"]
        config = item.validate(data.get("config") or {})
        if provider == "local" and not self.ml_ready():
            raise ValidationError("Local evaluation needs the ML extras.", [{"field": "provider", "message": "Install model-workbench[train]."}])
        terms: dict[str, Any] = {}
        if provider == "runpod":
            blockers = self._runpod_blockers()
            if blockers:
                raise ValidationError(blockers[0], [{"field": "provider", "message": text} for text in blockers])
            terms = self._runpod_terms(data)
        run_id = new_id()
        label = f"step {target['step']}" if target_kind == "checkpoint" else "base"
        snapshot = {
            "workbench": workbench.__version__,
            "model": {key: model[key] for key in ("id", "repo", "revision", "sha", "interface", "parameters", "architecture")},
            "config": config, "target": target,
            "suite": {key: suite[key] for key in ("id", "name", "version", "digest", "items")},
            "provider": {"name": provider, **terms},
        }
        self.db.insert("runs", {
            "id": run_id, "name": f"eval-{slug(model['name'], 24)}-{slug(label)}-{run_id[:4]}", "kind": "evaluate", "status": "queued",
            "provider": provider, "executor": "evaluate", "model_id": model["id"], "suite_id": suite["id"],
            "snapshot": dumps(snapshot), "cost_cap_usd": terms.get("cost_cap_usd"),
            "hourly_rate_usd": terms.get("hourly_rate_usd", 0.0), "cost_usd": 0.0, "created_at": now(),
        })
        return self.run(run_id)  # type: ignore[return-value]

    def runs(self, kind: str | None = None) -> list[dict[str, Any]]:
        sql = ("SELECT r.id,r.name,r.kind,r.status,r.provider,r.executor,r.phase,r.progress,r.cost_usd,r.cost_cap_usd,r.best_step,"
               "r.error,r.created_at,r.started_at,r.finished_at,r.heartbeat_at,r.hourly_rate_usd,r.stop_requested_at,"
               "m.repo AS model_repo, rc.name AS recipe_name, d.name AS dataset_name, d.version AS dataset_version,"
               "s.name AS suite_name FROM runs r LEFT JOIN models m ON m.id=r.model_id LEFT JOIN recipes rc ON rc.id=r.recipe_id"
               " LEFT JOIN datasets d ON d.id=r.dataset_id LEFT JOIN suites s ON s.id=r.suite_id")
        params: list[Any] = []
        if kind:
            sql += " WHERE r.kind=?"
            params.append(kind)
        sql += " ORDER BY CASE WHEN r.status IN ('queued','starting','running') THEN 0 ELSE 1 END, COALESCE(r.started_at, r.created_at) DESC"
        return self.db.all(sql, params)

    def run(self, run_id: str) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM runs WHERE id=?", (run_id,))

    def run_detail(self, run_id: str) -> dict[str, Any] | None:
        run = self.run(run_id)
        if not run:
            return None
        run.pop("lease_owner", None)
        run["checkpoints"] = self.db.all("SELECT * FROM checkpoints WHERE run_id=? ORDER BY step", (run_id,))
        run["evaluations"] = self.db.all("SELECT * FROM evaluations WHERE run_id=? ORDER BY created_at", (run_id,))
        run["artifacts"] = self.db.all("SELECT id,kind,name,bytes,sha256,verified,created_at FROM artifacts WHERE run_id=? ORDER BY name", (run_id,))
        run["resource"] = self.db.one("SELECT * FROM resources WHERE owner_kind='run' AND owner_id=? ORDER BY started_at DESC", (run_id,))
        run["publications"] = self.db.all("SELECT * FROM publications WHERE run_id=? ORDER BY created_at DESC", (run_id,))
        return run

    def request_stop(self, run_id: str) -> dict[str, Any]:
        run = self.run(run_id)
        if not run:
            raise KeyError(run_id)
        if run["status"] in TERMINAL_STATUSES:
            return run
        if run["status"] == "queued":
            self.db.execute("UPDATE runs SET status='cancelled', finished_at=?, stop_requested_at=? WHERE id=? AND status='queued'",
                            (now(), now(), run_id))
        elif not run["stop_requested_at"]:
            self.db.execute("UPDATE runs SET stop_requested_at=? WHERE id=?", (now(), run_id))
            if run["provider"] == "local" and run["resource_id"]:
                self.local.stop(run["resource_id"])
        self.broadcaster.notify()
        return self.run(run_id)  # type: ignore[return-value]

    # ============================================================ specs & bundles
    def _spec(self, run: dict[str, Any], *, relative: bool) -> dict[str, Any]:
        snapshot = run["snapshot"]
        spec: dict[str, Any] = {"run_id": run["id"], "kind": run["kind"], "executor": run["executor"],
                                "config": snapshot["config"], "model": snapshot["model"]}
        if run["dataset_id"]:
            dataset = self.datasets.get(run["dataset_id"])
            assert dataset
            folder = Path(dataset["path"])
            spec["dataset"] = {**snapshot["dataset"],
                               "train_path": "data/train.jsonl" if relative else str(folder / "train.jsonl"),
                               "eval_path": "data/eval.jsonl" if relative else str(folder / "eval.jsonl")}
        if run["suite_id"]:
            suite = self.suites.get(run["suite_id"])
            assert suite
            spec["suite"] = {**(snapshot.get("suite") or {}), "path": "data/suite.jsonl" if relative else suite["path"]}
        if snapshot.get("target"):
            target = dict(snapshot["target"])
            if target.get("adapter_path") and relative:
                target["adapter_path"] = "adapter"
            spec["target"] = target
        return spec

    def bundle(self, run_id: str) -> bytes:
        """A tar.gz with runner code, the spec and the exact data, for a remote machine."""
        run = self.run(run_id)
        if not run:
            raise KeyError(run_id)
        spec = self._spec(run, relative=True)
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            def add_bytes(name: str, data: bytes) -> None:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mtime = int(now())
                archive.addfile(info, io.BytesIO(data))

            for module in ("__init__.py", "scoring.py"):
                archive.add(PACKAGE_ROOT / module, f"workbench/{module}")
            for package in ("runner", "trainers"):
                for path in sorted((PACKAGE_ROOT / package).glob("*.py")):
                    archive.add(path, f"workbench/{package}/{path.name}")
            add_bytes("spec.json", json.dumps(spec, indent=2).encode())
            if run["dataset_id"]:
                folder = Path(self.datasets.get(run["dataset_id"])["path"])  # type: ignore[index]
                archive.add(folder / "train.jsonl", "data/train.jsonl")
                archive.add(folder / "eval.jsonl", "data/eval.jsonl")
            if run["suite_id"]:
                archive.add(self.suites.get(run["suite_id"])["path"], "data/suite.jsonl")  # type: ignore[index]
            adapter = (run["snapshot"].get("target") or {}).get("adapter_path")
            if adapter:
                for path in sorted(Path(adapter).rglob("*")):
                    if path.is_file():
                        archive.add(path, "adapter/" + path.relative_to(adapter).as_posix())
        return buffer.getvalue()

    def bootstrap_script(self) -> str:
        return (PACKAGE_ROOT / "runner" / "bootstrap.py").read_text()

    # ==================================================================== launch
    def _trainer_python(self, executor_id: str) -> str:
        return self.settings.python if EXECUTORS[executor_id].requires_ml else sys.executable

    def _child_env(self) -> dict[str, str]:
        env = {"PYTHONPATH": str(PACKAGE_ROOT.parent) + os.pathsep + os.environ.get("PYTHONPATH", ""), "PYTHONUNBUFFERED": "1"}
        if self.settings.hf_home:
            env["HF_HOME"] = self.settings.hf_home
        if self.settings.hf_token:
            env["HF_TOKEN"] = self.settings.hf_token
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "PYTORCH_ENABLE_MPS_FALLBACK"):
            if self.settings.env(key):
                env[key] = self.settings.env(key)
        return env

    def _launch(self, run: dict[str, Any]) -> Resource:
        workdir = self.settings.runs_dir / run["id"]
        workdir.mkdir(parents=True, exist_ok=True)
        token = runner_token(self.settings.runner_secret, run["id"])
        module = EXECUTORS[run["executor"]].module
        if run["provider"] == "local":
            spec_path = workdir / "spec.json"
            spec_path.write_text(json.dumps(self._spec(run, relative=False), indent=2))
            command = [sys.executable, "-m", "workbench.runner.agent", "--api", self.settings.local_url, "--run", run["id"],
                       "--workdir", str(workdir), "--output-dir", str(workdir / "output"), "--flush-timeout", "120",
                       "--", self._trainer_python(run["executor"]), "-m", module, str(spec_path)]
            return self.local.launch(LaunchSpec(owner_kind="run", owner_id=run["id"], name=run["name"], command=command,
                                                workdir=str(workdir), env={**self._child_env(), "WB_TOKEN": token}))
        terms = run["snapshot"]["provider"]
        env = {"WB_API_URL": self.settings.public_url, "WB_RUN_ID": run["id"], "WB_TOKEN": token, "WB_MODULE": module,
               "WB_REQUIRES_ML": "1" if EXECUTORS[run["executor"]].requires_ml else "0", "PYTHONUNBUFFERED": "1"}
        if terms.get("share_hf_token") and self.settings.hf_token:
            env["HF_TOKEN"] = self.settings.hf_token
        fetch = ("import os,urllib.request as u;"
                 "r=u.Request(os.environ['WB_API_URL']+'/api/runner/runs/'+os.environ['WB_RUN_ID']+'/bootstrap',"
                 "headers={'Authorization':'Bearer '+os.environ['WB_TOKEN'],'User-Agent':'model-workbench-runner/0.1'});"
                 "open(os.path.join(os.environ.get('TMPDIR','/tmp'),'wb_bootstrap.py'),'wb').write(u.urlopen(r,timeout=120).read())")
        start = f'python3 -c {shlex.quote(fetch)} && exec python3 "${{TMPDIR:-/tmp}}/wb_bootstrap.py"'
        args = f"bash -c {shlex.quote(start)}"
        return self.runpod.launch(LaunchSpec(
            owner_kind="run", owner_id=run["id"], name=f"wb-{run['kind']}-{run['id']}", env=env,
            gpu_type=terms["gpu_type"], gpu_count=terms.get("gpu_count", 1), image=self.settings.runpod_train_image,
            args=args, disk_gb=80 if run["kind"] == "train" else 50, idempotency_key=f"run-{run['id']}",
        ))

    def _record_resource(self, owner_kind: str, owner_id: str, resource: Resource, rate: float | None) -> str:
        existing = self.db.one("SELECT id FROM resources WHERE provider=? AND external_id=?", (resource.provider, resource.id))
        if existing:
            return existing["id"]
        resource_row = new_id()
        self.db.insert("resources", {
            "id": resource_row, "provider": resource.provider, "external_id": resource.id, "owner_kind": owner_kind,
            "owner_id": owner_id, "state": resource.state, "hourly_rate_usd": rate if rate is not None else resource.hourly_rate_usd,
            "started_at": now(), "details": dumps({"name": resource.name, **resource.details}),
        })
        return resource_row

    # ==================================================================== worker
    def start_worker(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_worker.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, name="workbench-worker", daemon=True)
        self._worker_thread.start()

    def stop_worker(self) -> None:
        self._stop_worker.set()
        if self._worker_thread:
            self._worker_thread.join(timeout=10)

    def _worker_loop(self) -> None:
        while not self._stop_worker.is_set():
            try:
                self.tick()
            except Exception:
                traceback.print_exc()
            self._stop_worker.wait(self.settings.worker_interval)

    def tick(self) -> None:
        for run in self.db.all("SELECT * FROM runs WHERE status='queued' ORDER BY created_at"):
            self._start_run(run)
        for run in self.db.all("SELECT * FROM runs WHERE status IN ('starting','running')"):
            self._reconcile_run(run)
        for resource in self.db.all("SELECT * FROM resources WHERE stopped_at IS NULL AND owner_kind='run'"):
            run = self.run(resource["owner_id"])
            if run and run["status"] in TERMINAL_STATUSES:
                self._release(resource, run)
        for deployment in self.db.all("SELECT * FROM deployments WHERE status IN ('starting','ready')"):
            self._reconcile_deployment(deployment)
        for publication in self.db.all("SELECT * FROM publications WHERE status='queued'"):
            if publication["id"] not in self._publishing:
                self._publishing.add(publication["id"])
                threading.Thread(target=self._publish, args=(publication,), daemon=True).start()

    def _fail(self, run_id: str, message: str) -> None:
        self.db.execute("UPDATE runs SET status='failed', error=?, finished_at=? WHERE id=? AND status NOT IN ('completed','failed','cancelled')",
                        (message[:4000], now(), run_id))
        self.broadcaster.notify()

    def _start_run(self, run: dict[str, Any]) -> None:
        claimed = self.db.execute("UPDATE runs SET status='starting', lease_owner=? WHERE id=? AND status='queued'",
                                  (f"worker-{os.getpid()}", run["id"])).rowcount
        if not claimed:
            return
        try:
            resource = self._launch(run)
        except TransientProviderError as error:
            self.db.execute("UPDATE runs SET status='queued', error=? WHERE id=?", (f"Waiting for provider: {error}", run["id"]))
            return
        except (ProviderError, ProviderDisabled, OSError, ValueError) as error:
            self._fail(run["id"], f"Could not start: {error}")
            return
        self._record_resource("run", run["id"], resource, run["hourly_rate_usd"])
        self.db.execute("UPDATE runs SET resource_id=?, started_at=COALESCE(started_at, ?), error=NULL WHERE id=?",
                        (resource.id, now(), run["id"]))
        self.broadcaster.notify()

    def _provider(self, name: str):
        return self.local if name == "local" else self.runpod

    def _reconcile_run(self, run: dict[str, Any]) -> None:
        current = now()
        resource_row = self.db.one("SELECT * FROM resources WHERE owner_kind='run' AND owner_id=? AND stopped_at IS NULL", (run["id"],))
        # Cost: estimated from the quoted rate and elapsed resource time.
        if resource_row and run["provider"] == "runpod":
            cost = (resource_row["hourly_rate_usd"] or 0.0) * (current - resource_row["started_at"]) / 3600
            self.db.execute("UPDATE runs SET cost_usd=? WHERE id=?", (round(cost, 4), run["id"]))
            if run["cost_cap_usd"] and cost >= run["cost_cap_usd"] and not run["stop_requested_at"]:
                self.db.execute("UPDATE runs SET stop_requested_at=?, error=? WHERE id=?",
                                (current, f"Stopped at the ${run['cost_cap_usd']:.2f} spending cap.", run["id"]))
                run = self.run(run["id"])  # type: ignore[assignment]
        if run["deadline_at"] and current >= run["deadline_at"] and not run["stop_requested_at"]:
            self.db.execute("UPDATE runs SET stop_requested_at=?, error=? WHERE id=?", (current, "Stopped at the deadline.", run["id"]))
            if run["provider"] == "local" and run["resource_id"]:
                self.local.stop(run["resource_id"])
            run = self.run(run["id"])  # type: ignore[assignment]
        if not run["resource_id"]:
            return
        try:
            resource = self._provider(run["provider"]).get(run["resource_id"])
        except TransientProviderError:
            return  # try again on the next tick; do not fail a run because the provider API blinked
        except ProviderError as error:
            self._fail(run["id"], f"Lost contact with the provider: {error}")
            return
        alive = resource is not None and resource.state not in ("terminated", "exited", "stopped", "dead")
        if resource and resource_row and resource.hourly_rate_usd and not resource_row["hourly_rate_usd"]:
            self.db.execute("UPDATE resources SET hourly_rate_usd=? WHERE id=?", (resource.hourly_rate_usd, resource_row["id"]))
        if not alive:
            time.sleep(0.5)  # let a final event delivery land
            latest = self.run(run["id"])
            if latest and latest["status"] not in TERMINAL_STATUSES:
                tail = self._log_tail(run["id"])
                if latest["stop_requested_at"]:
                    self.db.execute("UPDATE runs SET status='cancelled', finished_at=? WHERE id=?", (now(), run["id"]))
                else:
                    self._fail(run["id"], "The runner stopped without reporting a result." + (f"\n{tail}" if tail else ""))
            return
        if run["stop_requested_at"] and current - run["stop_requested_at"] > STOP_GRACE_SECONDS:
            self._force_stop(run)
            self.db.execute("UPDATE runs SET status='cancelled', finished_at=? WHERE id=? AND status NOT IN ('completed','failed','cancelled')",
                            (now(), run["id"]))
            return
        if run["status"] == "starting" and current - (run["started_at"] or run["created_at"]) > self.settings.startup_timeout:
            self._force_stop(run)
            self._fail(run["id"], f"The runner did not report in within {self.settings.startup_timeout:.0f} seconds.")
        elif run["status"] == "running" and run["heartbeat_at"] and current - run["heartbeat_at"] > self.settings.heartbeat_timeout:
            self._force_stop(run)
            self._fail(run["id"], f"No heartbeat for {self.settings.heartbeat_timeout:.0f} seconds.")

    def _force_stop(self, run: dict[str, Any]) -> None:
        try:
            self._provider(run["provider"]).terminate(run["resource_id"])
        except ProviderError as error:
            self.db.execute("UPDATE runs SET error=? WHERE id=?", (f"Stop failed, check Resources: {error}", run["id"]))

    def _release(self, resource: dict[str, Any], run: dict[str, Any]) -> None:
        """A finished run must not leave a billable resource behind."""
        provider = self._provider(resource["provider"])
        try:
            current = provider.get(resource["external_id"])
            if current and current.state not in ("terminated", "exited", "stopped", "dead"):
                if resource["provider"] == "local":
                    if now() - (run["finished_at"] or now()) < 180:
                        return  # the agent is still flushing; it exits on its own
                provider.terminate(resource["external_id"])
                current = provider.get(resource["external_id"])
            if current is None or current.state in ("terminated", "exited", "stopped", "dead"):
                stopped = now()
                self.db.execute("UPDATE resources SET state='terminated', stopped_at=? WHERE id=?", (stopped, resource["id"]))
                if resource["provider"] == "runpod":
                    cost = (resource["hourly_rate_usd"] or 0) * (stopped - resource["started_at"]) / 3600
                    self.db.execute("UPDATE runs SET cost_usd=? WHERE id=?", (round(cost, 4), run["id"]))
        except TransientProviderError:
            return
        except ProviderError as error:
            self.db.execute("UPDATE resources SET state=? WHERE id=?", (f"stop failed: {error}"[:200], resource["id"]))

    def _log_tail(self, run_id: str, lines: int = 15) -> str:
        path = self.settings.runs_dir / run_id / "process.log"
        if not path.exists():
            return ""
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])

    # ================================================================ artifacts
    def receive_artifact(self, run_id: str, name: str, expected_sha: str, expected_bytes: int, stream, length: int) -> dict[str, Any]:
        import hashlib

        from workbench.events import safe_output_path

        path = safe_output_path(self.events.output_dir(run_id), name)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        digest = hashlib.sha256()
        remaining = length
        with partial.open("wb") as handle:
            while remaining > 0:
                block = stream.read(min(1 << 20, remaining))
                if not block:
                    break
                handle.write(block)
                digest.update(block)
                remaining -= len(block)
        if remaining or length != expected_bytes or digest.hexdigest() != expected_sha:
            partial.unlink(missing_ok=True)
            raise ValidationError("The upload was incomplete or its checksum did not match.")
        os.replace(partial, path)
        return {"name": name, "bytes": length, "sha256": expected_sha, "verified": True}

    # ============================================================== publishing
    def request_publication(self, run_id: str, data: dict[str, Any]) -> dict[str, Any]:
        run = self.run(run_id)
        if not run or run["kind"] != "train" or run["status"] != "completed":
            raise ValidationError("Only completed training runs can be published.")
        if run["executor"] == "simulate":
            raise ValidationError("Simulated runs have no model to publish.")
        if not self.settings.hf_publishing_enabled or not self.settings.hf_token:
            raise ValidationError("Publishing needs HF_TOKEN and WORKBENCH_HF_PUBLISHING_ENABLED=1.")
        if str(data.get("confirm") or "") != "PUBLISH":
            raise ValidationError("Type PUBLISH to confirm the upload.")
        repo = hf.normalize_repo(str(data.get("repo") or ""))
        if not (self.events.output_dir(run_id) / "final").is_dir():
            raise ValidationError("This run's final model folder is not on this computer.")
        publication_id = new_id()
        self.db.insert("publications", {"id": publication_id, "run_id": run_id, "checkpoint_step": run["best_step"], "repo": repo,
                                        "private": 0 if data.get("public") else 1, "status": "queued", "created_at": now()})
        return self.db.one("SELECT * FROM publications WHERE id=?", (publication_id,))  # type: ignore[return-value]

    def _publish(self, publication: dict[str, Any]) -> None:
        try:
            self.db.execute("UPDATE publications SET status='uploading' WHERE id=?", (publication["id"],))
            run = self.run(publication["run_id"])
            assert run
            model = run["snapshot"]["model"]
            command = [self.settings.python, "-m", "workbench.trainers.publish", "--folder",
                       str(self.events.output_dir(run["id"]) / "final"), "--repo", publication["repo"],
                       "--base", model["repo"], "--base-revision", model["sha"]]
            if not publication["private"]:
                command.append("--public")
            result = subprocess.run(command, capture_output=True, text=True, env=child_environment(self._child_env()), timeout=6 * 3600)
            if result.returncode != 0:
                raise RuntimeError((result.stderr or result.stdout).strip()[-2000:])
            outcome = json.loads(result.stdout.strip().splitlines()[-1])
            self.db.execute("UPDATE publications SET status='published', revision=? WHERE id=?", (outcome["revision"], publication["id"]))
        except Exception as error:
            self.db.execute("UPDATE publications SET status='failed', error=? WHERE id=?", (str(error)[:2000], publication["id"]))
        finally:
            self._publishing.discard(publication["id"])

    # ============================================================== deployments
    def deployments(self) -> list[dict[str, Any]]:
        rows = self.db.all("SELECT d.*, m.repo AS model_repo FROM deployments d LEFT JOIN models m ON m.id=d.model_id ORDER BY d.created_at DESC")
        for row in rows:
            row.pop("api_key", None)
        return rows

    def create_deployment(self, data: dict[str, Any]) -> dict[str, Any]:
        provider = str(data.get("provider") or "local")
        source_run = self.run(str(data["run_id"])) if data.get("run_id") else None
        if source_run:
            if source_run["status"] != "completed" or source_run["kind"] != "train" or source_run["executor"] == "simulate":
                raise ValidationError("Deploy a completed, non-simulated training run.")
            model = self.model(source_run["model_id"])
        else:
            model = self.model(str(data.get("model_id") or ""))
        if not model or model["interface"] != "causal-lm":
            raise ValidationError("Choose a text-generation model or a completed training run.")
        deployment_id = new_id()
        key = random_token(24)
        config: dict[str, Any] = {}
        name = str(data.get("name") or f"{slug(model['name'], 24)}-{deployment_id[:4]}")
        record = {"id": deployment_id, "name": name, "provider": provider, "status": "starting", "model_id": model["id"],
                  "source_run_id": source_run["id"] if source_run else None,
                  "checkpoint_step": source_run["best_step"] if source_run else None, "api_key": key, "created_at": now()}
        if provider == "local":
            if not self.ml_ready():
                raise ValidationError("Local serving needs the ML extras (pip install 'model-workbench[train]').")
            port = _free_port()
            adapter = str(self.events.output_dir(source_run["id"]) / "final") if source_run else None
            command = [self.settings.python, "-m", "workbench.trainers.serve", "--repo", model["repo"], "--revision", model["sha"],
                       "--port", str(port), "--name", name]
            if adapter:
                command += ["--adapter", adapter]
            folder = self.settings.deployments_dir / deployment_id
            resource = self.local.launch(LaunchSpec(owner_kind="deployment", owner_id=deployment_id, name=name, command=command,
                                                    workdir=str(folder), env={**self._child_env(), "WB_SERVE_KEY": key}))
            config = {"model_name": name}
            record.update(endpoint_url=f"http://127.0.0.1:{port}", resource_id=resource.id, config=dumps(config))
            self.db.insert("deployments", record)
            self._record_resource("deployment", deployment_id, resource, 0.0)
            return self.deployment(deployment_id)  # type: ignore[return-value]
        if provider != "runpod":
            raise ValidationError("Provider must be local or runpod.")
        blockers = self.runpod.blockers(needs_callback=False)
        if blockers:
            raise ValidationError(blockers[0], [{"field": "provider", "message": text} for text in blockers])
        adapter_repo = None
        if source_run:
            publication = self.db.one("SELECT * FROM publications WHERE run_id=? AND status='published' ORDER BY created_at DESC",
                                      (source_run["id"],))
            if not publication:
                raise ValidationError("Publish this run to Hugging Face first. RunPod pulls the model from the Hub.")
            adapter_repo = publication["repo"]
            if publication["private"] and not data.get("share_hf_token"):
                raise ValidationError("The published repository is private. Allow sharing HF_TOKEN with the pod, or publish publicly.")
        terms = self._runpod_terms(data)
        hours = float(data.get("auto_stop_hours") or 2)
        if hours <= 0:
            raise ValidationError("Auto-stop must be positive.")
        is_lora = bool(source_run and source_run["snapshot"]["config"].get("method") == "lora")
        args = ["--host", "0.0.0.0", "--port", "8000", "--api-key", key]
        served_name = name
        if adapter_repo and is_lora:
            rank = int(source_run["snapshot"]["config"].get("lora_r", 16))  # type: ignore[index]
            args = ["--model", model["repo"], "--revision", model["sha"], "--enable-lora", "--max-lora-rank", str(max(8, rank)),
                    "--lora-modules", f"{name}={adapter_repo}", *args]
        elif adapter_repo:
            args = ["--model", adapter_repo, "--served-model-name", name, *args]
        else:
            args = ["--model", model["repo"], "--revision", model["sha"], "--served-model-name", name, *args]
        env = {"HF_TOKEN": self.settings.hf_token} if terms["share_hf_token"] and self.settings.hf_token else {}
        resource = self.runpod.launch(LaunchSpec(
            owner_kind="deployment", owner_id=deployment_id, name=f"wb-serve-{deployment_id}", env=env,
            gpu_type=terms["gpu_type"], gpu_count=terms["gpu_count"], image=self.settings.runpod_serve_image,
            args=" ".join(shlex.quote(item) for item in args), ports=["8000/http"], disk_gb=60, idempotency_key=f"deploy-{deployment_id}",
        ))
        config = {"model_name": served_name, "auto_stop_at": now() + hours * 3600, "cost_cap_usd": terms["cost_cap_usd"],
                  "gpu": terms["gpu_name"], "hourly_rate_usd": terms["hourly_rate_usd"]}
        record.update(endpoint_url=proxy_url(resource.id, 8000), resource_id=resource.id, adapter_repo=adapter_repo,
                      hf_repo=model["repo"], config=dumps(config))
        self.db.insert("deployments", record)
        self._record_resource("deployment", deployment_id, resource, terms["hourly_rate_usd"])
        return self.deployment(deployment_id)  # type: ignore[return-value]

    def deployment(self, deployment_id: str, *, with_key: bool = False) -> dict[str, Any] | None:
        row = self.db.one("SELECT * FROM deployments WHERE id=?", (deployment_id,))
        if row and not with_key:
            row.pop("api_key", None)
        return row

    def stop_deployment(self, deployment_id: str) -> dict[str, Any]:
        row = self.deployment(deployment_id)
        if not row:
            raise KeyError(deployment_id)
        if row["resource_id"] and row["status"] not in ("stopped", "failed"):
            self._provider(row["provider"]).terminate(row["resource_id"])
        self.db.execute("UPDATE deployments SET status='stopped', stopped_at=? WHERE id=?", (now(), deployment_id))
        self.db.execute("UPDATE resources SET state='terminated', stopped_at=? WHERE owner_kind='deployment' AND owner_id=? AND stopped_at IS NULL",
                        (now(), deployment_id))
        return self.deployment(deployment_id)  # type: ignore[return-value]

    def _reconcile_deployment(self, row: dict[str, Any]) -> None:
        try:
            resource = self._provider(row["provider"]).get(row["resource_id"])
        except TransientProviderError:
            return
        except ProviderError as error:
            self.db.execute("UPDATE deployments SET error=? WHERE id=?", (str(error)[:500], row["id"]))
            return
        if resource is None or resource.state in ("terminated", "exited", "stopped", "dead"):
            tail = ""
            log = self.settings.deployments_dir / row["id"] / "process.log"
            if log.exists():
                tail = "\n".join(log.read_text(errors="replace").splitlines()[-10:])
            self.db.execute("UPDATE deployments SET status='failed', error=?, stopped_at=? WHERE id=?",
                            (f"The server exited.\n{tail}".strip()[:4000], now(), row["id"]))
            self.db.execute("UPDATE resources SET state='terminated', stopped_at=? WHERE owner_kind='deployment' AND owner_id=? AND stopped_at IS NULL",
                            (now(), row["id"]))
            return
        config = row["config"] or {}
        if row["provider"] == "runpod":
            rate = config.get("hourly_rate_usd") or 0
            cost = rate * (now() - row["created_at"]) / 3600
            if now() >= config.get("auto_stop_at", float("inf")) or (config.get("cost_cap_usd") and cost >= config["cost_cap_usd"]):
                self.stop_deployment(row["id"])
                self.db.execute("UPDATE deployments SET error=? WHERE id=?", ("Stopped automatically at its time or cost limit.", row["id"]))
                return
        if row["status"] == "starting":
            health = row["endpoint_url"] + ("/health" if row["provider"] == "local" else "/v1/models")
            key = self.deployment(row["id"], with_key=True)["api_key"]  # type: ignore[index]
            try:
                request = urllib.request.Request(health, headers={"Authorization": f"Bearer {key}"})
                with urllib.request.urlopen(request, timeout=5) as response:
                    if response.status == 200:
                        self.db.execute("UPDATE deployments SET status='ready', error=NULL WHERE id=?", (row["id"],))
            except (OSError, urllib.error.URLError):
                pass

    def chat(self, deployment_id: str, body: dict[str, Any]) -> dict[str, Any]:
        row = self.deployment(deployment_id, with_key=True)
        if not row:
            raise KeyError(deployment_id)
        if row["status"] != "ready":
            raise ValidationError(f"The deployment is {row['status']}.")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValidationError("Send at least one message.")
        payload = {"model": (row["config"] or {}).get("model_name", row["name"]), "messages": messages,
                   "max_tokens": int(body.get("max_tokens") or 256), "temperature": float(body.get("temperature") or 0)}
        request = urllib.request.Request(row["endpoint_url"] + "/v1/chat/completions", data=json.dumps(payload).encode(), method="POST",
                                         headers={"Authorization": f"Bearer {row['api_key']}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise ValidationError(f"The model server returned HTTP {error.code}: {error.read()[:300].decode(errors='replace')}") from None
        except OSError as error:
            raise ValidationError(f"Could not reach the model server: {error}") from None

    # ================================================================ resources
    def resources(self, include_untracked: bool = True) -> dict[str, Any]:
        tracked = self.db.all("SELECT * FROM resources ORDER BY started_at DESC LIMIT 500")
        untracked: list[dict[str, Any]] = []
        error = None
        if include_untracked and self.settings.runpod_api_key:
            try:
                known = {row["external_id"] for row in tracked if row["provider"] == "runpod"}
                untracked = [item.as_dict() for item in self.runpod.list() if item.id not in known]
            except ProviderError as problem:
                error = str(problem)
        total = sum((row["hourly_rate_usd"] or 0) * ((row["stopped_at"] or now()) - row["started_at"]) / 3600 for row in tracked)
        return {"tracked": tracked, "untracked_runpod": untracked, "runpod_error": error, "estimated_spend_usd": round(total, 4)}

    def terminate_resource(self, provider: str, external_id: str, confirm: str) -> None:
        if confirm != external_id:
            raise ValidationError("Type the resource id to confirm.")
        self._provider(provider).terminate(external_id)
        self.db.execute("UPDATE resources SET state='terminated', stopped_at=? WHERE provider=? AND external_id=? AND stopped_at IS NULL",
                        (now(), provider, external_id))


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
