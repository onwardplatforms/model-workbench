import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tests.helpers import EXAMPLES, TempHome, fake_hub, free_port
from workbench.events import EventError, runner_token, safe_output_path, verify_runner_token
from workbench.runner.agent import Agent
from workbench.runner.protocol import parse


def seed(wb, executor="simulate", config=None):
    model = wb.add_model("example-org/tiny-chat", fetch=fake_hub())
    dataset = wb.datasets.create("Orders", (EXAMPLES / "order-extraction.train.jsonl").read_bytes())
    suite = wb.suites.create("Checks", (EXAMPLES / "order-extraction.suite.jsonl").read_bytes())
    recipe = wb.recipes.create({"name": f"r-{executor}", "executor": executor, "config": config or {}, "suite_id": suite["id"]})
    return model, dataset, suite, recipe


class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.home = TempHome()
        self.wb = self.home.workbench()
        model, dataset, _, recipe = seed(self.wb)
        self.run = self.wb.create_run({"model_id": model["id"], "recipe_id": recipe["id"], "dataset_id": dataset["id"], "provider": "local"})

    def tearDown(self):
        self.home.cleanup()

    def test_ingestion_is_idempotent_and_ordered(self):
        events = [
            {"seq": 1, "type": "phase", "payload": {"phase": "training", "progress": 0.1}},
            {"seq": 2, "type": "metric", "payload": {"step": 1, "values": {"loss": 2.0}}},
            {"seq": 4, "type": "checkpoint", "payload": {"step": 10, "path": "checkpoint-10", "eval_loss": 1.1}},
        ]
        first = self.wb.events.ingest(self.run["id"], events)
        self.assertEqual((first["ack"], first["applied"]), (2, 3))  # seq 3 is missing, so ack stops at 2
        again = self.wb.events.ingest(self.run["id"], events + [{"seq": 3, "type": "heartbeat"}])
        self.assertEqual((again["ack"], again["applied"]), (4, 1))
        run = self.wb.run(self.run["id"])
        self.assertEqual((run["status"], run["phase"]), ("running", "training"))
        self.assertEqual(self.wb.db.one("SELECT eval_loss FROM checkpoints WHERE run_id=?", (run["id"],))["eval_loss"], 1.1)

    def test_terminal_events_close_the_run(self):
        self.wb.events.ingest(self.run["id"], [
            {"seq": 1, "type": "evaluation", "payload": {"target": "checkpoint:5", "step": 5, "metrics": {"score": 0.5}}},
            {"seq": 2, "type": "checkpoint", "payload": {"step": 5}},
            {"seq": 3, "type": "selection", "payload": {"best_step": 5, "metric": "suite_score", "value": 0.5}},
            {"seq": 4, "type": "failed", "payload": {"error": "boom"}},
            {"seq": 5, "type": "completed", "payload": {}},
        ])
        run = self.wb.run(self.run["id"])
        self.assertEqual((run["status"], run["error"], run["best_step"]), ("failed", "boom", 5))

    def test_rejects_bad_events(self):
        for bad in ([{"seq": 0, "type": "log"}], [{"seq": 1, "type": "rm -rf"}], [{"type": "log"}],
                    [{"seq": 1, "type": "log", "payload": "x"}], [{"seq": 1, "type": "log", "payload": {"m": "x" * 300_000}}]):
            with self.assertRaises(EventError):
                self.wb.events.ingest(self.run["id"], bad)

    def test_artifact_paths_cannot_escape(self):
        root = Path(self.home.path) / "out"
        for bad in ("../x", "/etc/passwd", "a/../../b", ""):
            with self.assertRaises(EventError):
                safe_output_path(root, bad)
        self.assertEqual(safe_output_path(root, "final/adapter.bin"), (root / "final/adapter.bin").resolve())

    def test_runner_tokens_are_per_run(self):
        token = runner_token("secret", "run1")
        self.assertTrue(verify_runner_token("secret", "run1", token))
        self.assertFalse(verify_runner_token("secret", "run2", token))
        self.assertFalse(verify_runner_token("other", "run1", token))
        self.assertFalse(verify_runner_token("secret", "run1", ""))

    def test_local_children_do_not_inherit_secrets(self):
        from workbench.providers.local import child_environment

        os.environ["RUNPOD_API_KEY"] = "should-not-leak"
        try:
            env = child_environment({"WB_TOKEN": "explicit"})
        finally:
            del os.environ["RUNPOD_API_KEY"]
        self.assertNotIn("RUNPOD_API_KEY", env)
        self.assertEqual(env["WB_TOKEN"], "explicit")

    def test_protocol_parse(self):
        self.assertEqual(parse('@@wb {"type": "log", "payload": {"message": "x"}}')["type"], "log")
        self.assertIsNone(parse("plain output"))
        self.assertIsNone(parse("@@wb not json"))
        self.assertIsNone(parse('@@wb {"type": "log", "payload": []}'))


class FlakyCollector:
    """A tiny event endpoint that fails the first few requests."""

    def __init__(self, failures: int = 3, stop_after: int | None = None):
        self.failures = failures
        self.stop_after = stop_after
        self.events: dict[int, dict] = {}
        self.requests = 0
        collector = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                collector.requests += 1
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if collector.failures > 0:
                    collector.failures -= 1
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                assert self.headers["Authorization"] == "Bearer tok"
                for event in body["events"]:
                    collector.events.setdefault(event["seq"], event)
                ack = 0
                while ack + 1 in collector.events:
                    ack += 1
                stop = collector.stop_after is not None and len(collector.events) >= collector.stop_after
                data = json.dumps({"ack": ack, "stop": stop}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", free_port()), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


TRAINER = """
import sys, time
from workbench.runner.protocol import emit
print("hello from the trainer", flush=True)
for step in range(1, int(sys.argv[1]) + 1):
    emit("metric", step=step, values={"loss": 1.0 / step})
    time.sleep(float(sys.argv[2]))
emit("completed", summary={"ok": True})
"""


class AgentTests(unittest.TestCase):
    def setUp(self):
        os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        self.home = TempHome()
        self.script = self.home.path / "trainer.py"
        self.script.write_text(TRAINER)

    def tearDown(self):
        self.home.cleanup()

    def agent(self, url, steps=5, delay=0.0, workdir="w"):
        return Agent(url, "run1", "tok", self.home.path / workdir, [sys.executable, str(self.script), str(steps), str(delay)],
                     heartbeat_seconds=0.2, flush_timeout=30, retry_base=0.01)

    def test_delivers_everything_in_order_through_outages(self):
        collector = FlakyCollector(failures=3)
        code = self.agent(collector.url).run()
        self.assertEqual(code, 0)
        seqs = sorted(collector.events)
        self.assertEqual(seqs, list(range(1, len(seqs) + 1)))
        types = [collector.events[s]["type"] for s in seqs]
        self.assertEqual(types[0], "phase")
        self.assertIn("log", types)
        self.assertEqual(types[-1], "completed")
        self.assertEqual(sum(1 for t in types if t == "metric"), 5)
        collector.server.shutdown()

    def test_spool_survives_and_replays(self):
        workdir = self.home.path / "w2"
        workdir.mkdir()
        events = [{"seq": 1, "type": "phase", "ts": 1, "payload": {}}, {"seq": 2, "type": "completed", "ts": 2, "payload": {}}]
        (workdir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        (workdir / "events.ack").write_text("1")
        collector = FlakyCollector(failures=0)
        collector.events[1] = events[0]
        code = self.agent(collector.url, workdir="w2").run()
        self.assertEqual(code, 0)
        self.assertEqual(collector.events[2]["type"], "completed")
        collector.server.shutdown()

    def test_stop_request_cancels_the_trainer(self):
        collector = FlakyCollector(failures=0, stop_after=3)
        started = time.time()
        self.agent(collector.url, steps=200, delay=0.05).run()
        self.assertLess(time.time() - started, 15)
        last = collector.events[max(collector.events)]
        self.assertEqual(last["type"], "cancelled")
        collector.server.shutdown()

    def test_trainer_crash_is_reported_with_output(self):
        self.script.write_text("print('something broke'); raise SystemExit(4)")
        collector = FlakyCollector(failures=0)
        code = self.agent(collector.url).run()
        self.assertEqual(code, 1)
        last = collector.events[max(collector.events)]
        self.assertEqual(last["type"], "failed")
        self.assertIn("code 4", last["payload"]["error"])
        self.assertIn("something broke", last["payload"]["error"])
        collector.server.shutdown()


if __name__ == "__main__":
    unittest.main()
