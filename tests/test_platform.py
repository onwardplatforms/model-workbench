"""End-to-end tests through the HTTP API, the worker, the runner agent and the providers.

They use the simulated executor and a fake RunPod API, so they need no GPU, no ML
libraries, no network and no money.
"""

import json
import os
import unittest
from pathlib import Path

from tests.fake_runpod import FakeRunpod
from tests.helpers import EXAMPLES, RunningServer, TempHome, fake_hub, free_port, request, wait_for
from workbench.events import runner_token
from workbench.providers.base import ProviderDisabled, TransientProviderError
from workbench.providers.runpod import RunpodProvider, normalize_gpu_catalog


def seed_via_api(base: str, wb, executor: str = "simulate", config: dict | None = None, providers=None):
    model = wb.add_model("example-org/tiny-chat", fetch=fake_hub())
    status, dataset = request(base, "POST", "/api/datasets?name=Orders&filename=orders.jsonl", raw=(EXAMPLES / "order-extraction.train.jsonl").read_bytes())
    assert status == 200, dataset
    status, suite = request(base, "POST", "/api/suites?name=Checks", raw=(EXAMPLES / "order-extraction.suite.jsonl").read_bytes())
    assert status == 200, suite
    status, recipe = request(base, "POST", "/api/recipes", {
        "name": "Sim", "executor": executor, "suite_id": suite["id"], "providers": providers or ["local", "runpod"],
        "config": config or {"steps": 12, "checkpoints": 3, "seconds_per_step": 0.01},
    })
    assert status == 200, recipe
    return model, dataset, suite, recipe


class LocalEndToEnd(unittest.TestCase):
    def setUp(self):
        self.home = TempHome(WORKBENCH_PORT=str(free_port()))
        self.wb = self.home.workbench()

    def tearDown(self):
        self.home.cleanup()

    def test_simulated_run_completes_with_checkpoints_selection_and_artifacts(self):
        with RunningServer(self.wb) as server:
            model, dataset, suite, recipe = seed_via_api(server.base, self.wb)
            status, run = request(server.base, "POST", "/api/runs", {"model_id": model["id"], "recipe_id": recipe["id"],
                                                                      "dataset_id": dataset["id"], "provider": "local"})
            self.assertEqual(status, 200, run)
            self.assertEqual(run["snapshot"]["dataset"]["digest"], dataset["digest"])
            done = wait_for(lambda: request(server.base, "GET", f"/api/runs/{run['id']}")[1]["status"] in ("completed", "failed") and
                            request(server.base, "GET", f"/api/runs/{run['id']}")[1], timeout=60)
            self.assertEqual(done["status"], "completed", done.get("error"))
            self.assertEqual([c["step"] for c in done["checkpoints"]], [4, 8, 12])
            self.assertEqual(sum(c["is_best"] for c in done["checkpoints"]), 1)
            self.assertEqual(done["best_step"], next(c["step"] for c in done["checkpoints"] if c["is_best"]))
            targets = {e["target"] for e in done["evaluations"]}
            self.assertEqual(targets, {"base", "checkpoint:4", "checkpoint:8", "checkpoint:12"})
            self.assertTrue(done["artifacts"] and all(a["verified"] for a in done["artifacts"]))
            status, events = request(server.base, "GET", f"/api/runs/{run['id']}/events")
            seqs = [e["seq"] for e in events]
            self.assertEqual(seqs, list(range(1, len(seqs) + 1)))
            self.assertEqual(sum(1 for e in events if e["type"] == "metric"), 12)
            wait_for(lambda: self.wb.db.one("SELECT stopped_at FROM resources WHERE owner_id=?", (run["id"],))["stopped_at"], timeout=30)
            # Editing the recipe never changes the past run.
            request(server.base, "PUT", f"/api/recipes/{recipe['id']}", {"config": {"steps": 99}})
            self.assertEqual(self.wb.run(run["id"])["snapshot"]["config"]["steps"], 12)

    def test_stop_cancels_a_running_job(self):
        with RunningServer(self.wb) as server:
            model, dataset, _, recipe = seed_via_api(server.base, self.wb, config={"steps": 2000, "seconds_per_step": 0.05})
            _, run = request(server.base, "POST", "/api/runs", {"model_id": model["id"], "recipe_id": recipe["id"], "dataset_id": dataset["id"]})
            wait_for(lambda: self.wb.run(run["id"])["status"] == "running", timeout=30)
            request(server.base, "POST", f"/api/runs/{run['id']}/stop")
            final = wait_for(lambda: self.wb.run(run["id"])["status"] in ("cancelled", "failed", "completed") and self.wb.run(run["id"]), timeout=30)
            self.assertEqual(final["status"], "cancelled")

    def test_trainer_failure_is_reported(self):
        with RunningServer(self.wb) as server:
            model, dataset, _, recipe = seed_via_api(server.base, self.wb, config={"steps": 30, "fail_at_step": 5, "seconds_per_step": 0})
            _, run = request(server.base, "POST", "/api/runs", {"model_id": model["id"], "recipe_id": recipe["id"], "dataset_id": dataset["id"]})
            final = wait_for(lambda: self.wb.run(run["id"])["status"] in ("failed", "completed") and self.wb.run(run["id"]), timeout=30)
            self.assertEqual(final["status"], "failed")
            self.assertIn("Simulated failure", final["error"])

    def test_api_guards(self):
        with RunningServer(self.wb) as server:
            status, body = request(server.base, "POST", "/api/recipes", {"name": "x"}, headers={"X-Workbench": ""})
            self.assertEqual(status, 403)
            status, _ = request(server.base, "GET", "/api/system", headers={"Host": "attacker.example"})
            self.assertEqual(status, 421)
            status, body = request(server.base, "POST", "/api/runs", {"model_id": "nope", "recipe_id": "nope", "dataset_id": "nope"})
            self.assertEqual(status, 400)
            self.assertEqual(body["issues"][0]["field"], "recipe")
            status, _ = request(server.base, "GET", "/static/../../workbench.db")
            self.assertEqual(status, 404)
            status, page = request(server.base, "GET", "/")
            self.assertEqual(status, 200)

    def test_runner_endpoints_require_a_live_run_token(self):
        with RunningServer(self.wb) as server:
            model, dataset, _, recipe = seed_via_api(server.base, self.wb, config={"steps": 3, "seconds_per_step": 0})
            run = self.wb.create_run({"model_id": model["id"], "recipe_id": recipe["id"], "dataset_id": dataset["id"]})
            self.wb.request_stop(run["id"])  # cancel while queued
            events = {"events": [{"seq": 1, "type": "heartbeat"}]}
            status, _ = request(server.base, "POST", f"/api/runner/runs/{run['id']}/events", events, headers={"Authorization": "Bearer wrong"})
            self.assertEqual(status, 401)
            token = runner_token(self.wb.settings.runner_secret, run["id"])
            status, _ = request(server.base, "POST", f"/api/runner/runs/{run['id']}/events", events, headers={"Authorization": f"Bearer {token}"})
            self.assertEqual(status, 409)


class RunpodProviderTests(unittest.TestCase):
    def setUp(self):
        self.home = TempHome(RUNPOD_API_KEY="rp-test", WORKBENCH_RUNPOD_ENABLED="1")

    def tearDown(self):
        self.home.cleanup()

    def test_catalog_normalization(self):
        from tests.fake_runpod import CATALOG

        options = normalize_gpu_catalog(CATALOG, min_vram_gb=20)
        self.assertEqual([o["id"] for o in options], ["NVIDIA A100 80GB PCIe", "NVIDIA H200"])
        self.assertTrue(options[0]["available"])
        self.assertFalse(options[1]["available"])

    def test_launch_payload_and_idempotency(self):
        from workbench.providers.base import LaunchSpec

        fake = FakeRunpod(flaky=2)
        provider = RunpodProvider(self.home.settings(), transport=fake, sleep=lambda s: None)
        spec = LaunchSpec(owner_kind="run", owner_id="r1", name="wb-train-r1", env={"A": "1"}, gpu_type="NVIDIA RTX A4000",
                          image="img:1", args="echo hi", disk_gb=80, idempotency_key="run-r1")
        first = provider.launch(spec)
        second = provider.launch(spec)
        self.assertEqual(first.id, second.id)
        creates = [r for r in fake.requests if r[0] == "POST" and r[1] == "/pods"]
        self.assertEqual(len(creates), 1)
        method, path, body, headers = creates[0]
        self.assertEqual(body["gpu"], {"id": "NVIDIA RTX A4000", "count": 1})
        self.assertEqual((body["cloud"], body["disk"], body["image"], body["args"]), ("SECURE", 80, "img:1", "echo hi"))
        self.assertEqual(headers["Idempotency-Key"], "run-r1")
        self.assertEqual(headers["Authorization"], "Bearer rp-test")
        provider.terminate(first.id)
        self.assertIsNone(provider.get(first.id))
        provider.terminate(first.id)  # already gone is fine

    def test_mutations_are_disabled_by_default(self):
        provider = RunpodProvider(self.home.settings(WORKBENCH_RUNPOD_ENABLED="0"), transport=FakeRunpod())
        from workbench.providers.base import LaunchSpec

        with self.assertRaises(ProviderDisabled):
            provider.launch(LaunchSpec(owner_kind="run", owner_id="r", name="n", env={}, gpu_type="g", image="i"))
        self.assertIn("RunPod launches are switched off (set WORKBENCH_RUNPOD_ENABLED=1).", provider.blockers())

    def test_persistent_outage_is_transient(self):
        fake = FakeRunpod(flaky=100)
        provider = RunpodProvider(self.home.settings(), transport=fake, sleep=lambda s: None, retries=2)
        with self.assertRaises(TransientProviderError):
            provider.list()
        self.assertEqual(len(fake.requests), 3)

    def test_non_idempotent_posts_are_not_retried(self):
        fake = FakeRunpod(flaky=1)
        provider = RunpodProvider(self.home.settings(), transport=fake, sleep=lambda s: None)
        with self.assertRaises(Exception):
            provider._request("POST", "/pods/x/action", {"action": "stop"})
        self.assertEqual(len(fake.requests), 1)


class RunpodEndToEnd(unittest.TestCase):
    """A RunPod run where the fake pod executes the real start command and bootstrap."""

    def setUp(self):
        gateway = free_port()
        self.home = TempHome(WORKBENCH_PORT=str(free_port()), WORKBENCH_GATEWAY_PORT=str(gateway), RUNPOD_API_KEY="rp-test",
                             WORKBENCH_RUNPOD_ENABLED="1", WORKBENCH_PUBLIC_URL="https://pods.example.test")
        self.pod_home = self.home.path / "pod"
        self.pod_home.mkdir()
        self.fake = FakeRunpod(execute=True, home=str(self.pod_home))
        settings = self.home.settings()
        self.wb = self.home.workbench(runpod=RunpodProvider(settings, transport=self.fake, sleep=lambda s: None))
        self.gateway_url = f"http://127.0.0.1:{gateway}"

    def tearDown(self):
        self.fake.close()
        self.home.cleanup()

    def test_launch_requires_confirmation_cap_and_quote(self):
        with RunningServer(self.wb, gateway=True) as server:
            model, dataset, _, recipe = seed_via_api(server.base, self.wb)
            base = {"model_id": model["id"], "recipe_id": recipe["id"], "dataset_id": dataset["id"], "provider": "runpod",
                    "gpu_type": "NVIDIA RTX A4000", "cost_cap_usd": 1}
            for missing, field in (({"confirm": "LAUNCH", "cost_cap_usd": None}, "cost_cap_usd"), ({}, "confirm"),
                                   ({"confirm": "LAUNCH", "gpu_type": ""}, "gpu_type")):
                status, body = request(server.base, "POST", "/api/runs", {**base, **missing})
                self.assertEqual(status, 400, body)
                self.assertEqual(body["issues"][0]["field"], field)
            status, body = request(server.base, "POST", "/api/runs", {**base, "confirm": "LAUNCH", "accepted_hourly_rate_usd": 0.1})
            self.assertEqual(status, 400)
            self.assertIn("price changed", body["error"].lower())
            status, body = request(server.base, "POST", "/api/runs", {**base, "confirm": "LAUNCH", "gpu_type": "NVIDIA H200"})
            self.assertEqual(status, 502)
            self.assertFalse([r for r in self.fake.requests if r[0] == "POST" and r[1] == "/pods"])

    def test_remote_run_reports_through_gateway_uploads_artifacts_and_is_torn_down(self):
        # The fake pod reaches the gateway directly instead of through a public tunnel.
        self.wb.settings.public_url = self.gateway_url
        with RunningServer(self.wb, gateway=True) as server:
            model, dataset, _, recipe = seed_via_api(server.base, self.wb)
            status, run = request(server.base, "POST", "/api/runs", {
                "model_id": model["id"], "recipe_id": recipe["id"], "dataset_id": dataset["id"], "provider": "runpod",
                "gpu_type": "NVIDIA RTX A4000", "cost_cap_usd": 2, "confirm": "LAUNCH", "accepted_hourly_rate_usd": 0.25})
            self.assertEqual(status, 200, run)
            final = wait_for(lambda: self.wb.run(run["id"])["status"] in ("completed", "failed", "cancelled") and self.wb.run(run["id"]), timeout=90)
            logs = "\n".join(p.read_text() for p in self.pod_home.glob("pod-*.log"))
            self.assertEqual(final["status"], "completed", (final.get("error"), logs[-3000:]))
            detail = self.wb.run_detail(run["id"])
            self.assertTrue(detail["artifacts"])
            for artifact in detail["artifacts"]:
                self.assertTrue(artifact["verified"], artifact)
                self.assertTrue(Path(self.wb.events.output_dir(run["id"]) / artifact["name"]).is_file())
            # The pod is deleted and its spend recorded once the run ends.
            wait_for(lambda: not self.fake.pods, timeout=30)
            resource = wait_for(lambda: self.wb.db.one("SELECT * FROM resources WHERE owner_id=? AND stopped_at IS NOT NULL", (run["id"],)), timeout=30)
            self.assertEqual(resource["hourly_rate_usd"], 0.25)
            created = [r for r in self.fake.requests if r[0] == "POST" and r[1] == "/pods"][0][2]
            self.assertNotIn("RUNPOD_API_KEY", json.dumps(created["env"]))
            self.assertNotIn("HF_TOKEN", created["env"])
            self.assertEqual(created["env"]["WB_REQUIRES_ML"], "0")
            # The gateway serves runner endpoints only, and the ended run's token is closed.
            status, _ = request(self.gateway_url, "GET", "/api/system")
            self.assertEqual(status, 404)
            status, _ = request(self.gateway_url, "GET", f"/api/runner/runs/{run['id']}/bundle",
                                headers={"Authorization": "Bearer " + runner_token(self.wb.settings.runner_secret, run["id"])})
            self.assertEqual(status, 409)

    def test_cost_cap_stops_the_pod(self):
        self.wb.settings.public_url = self.gateway_url
        with RunningServer(self.wb, gateway=True) as server:
            model, dataset, _, recipe = seed_via_api(server.base, self.wb, config={"steps": 5000, "seconds_per_step": 0.05})
            status, run = request(server.base, "POST", "/api/runs", {
                "model_id": model["id"], "recipe_id": recipe["id"], "dataset_id": dataset["id"], "provider": "runpod",
                "gpu_type": "NVIDIA RTX A4000", "cost_cap_usd": 0.0001, "confirm": "LAUNCH"})
            self.assertEqual(status, 200, run)
            final = wait_for(lambda: self.wb.run(run["id"])["status"] in ("completed", "failed", "cancelled") and self.wb.run(run["id"]), timeout=90)
            self.assertEqual(final["status"], "cancelled")
            self.assertIn("spending cap", final["error"])
            wait_for(lambda: not self.fake.pods, timeout=30)


if __name__ == "__main__":
    unittest.main()
