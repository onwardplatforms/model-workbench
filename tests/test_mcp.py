import json
import os
import subprocess
import sys
import unittest

from tests.helpers import EXAMPLES, ROOT, RunningServer, TempHome, fake_hub, free_port, wait_for
from workbench.mcp import Client, McpServer, Tools


class McpToolTests(unittest.TestCase):
    def setUp(self):
        self.home = TempHome(WORKBENCH_PORT=str(free_port()))
        self.wb = self.home.workbench()
        self.model = self.wb.add_model("example-org/tiny-chat", fetch=fake_hub())
        self.replies = []
        self.server = McpServer(Tools(Client(self.wb.settings.local_url)), self.replies.append)

    def tearDown(self):
        self.home.cleanup()

    def call(self, tool, /, **arguments):
        reply = self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
        result = reply["result"]
        text = result["content"][0]["text"]
        return result["isError"], (text if result["isError"] else json.loads(text))

    def test_initialize_and_list(self):
        reply = self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                    "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}})
        self.assertEqual(reply["result"]["protocolVersion"], "2025-03-26")
        self.assertIn("tools", reply["result"]["capabilities"])
        self.assertIsNone(self.server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        tools = self.server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
        names = {tool["name"] for tool in tools}
        self.assertTrue({"start_training_run", "wait_for_run", "evaluate", "deploy", "chat", "create_dataset"} <= names)
        for tool in tools:
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertTrue(tool["description"])
        unknown = self.server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "nope", "arguments": {}}})
        self.assertEqual(unknown["error"]["code"], -32602)
        self.assertEqual(self.server.handle({"jsonrpc": "2.0", "id": 4, "method": "bogus"})["error"]["code"], -32601)

    def test_training_lifecycle_through_tools(self):
        with RunningServer(self.wb):
            error, status = self.call("workbench_status")
            self.assertFalse(error)
            self.assertIn("executors", status)

            error, dataset = self.call("create_dataset", name="Orders", path=str(EXAMPLES / "order-extraction.train.jsonl"))
            self.assertFalse(error, dataset)
            self.assertEqual(dataset["format"], "chat/v1")
            error, page = self.call("browse_dataset", dataset_id=dataset["id"], limit=3, query="Oslo")
            self.assertFalse(error)
            self.assertLessEqual(len(page["items"]), 3)

            error, bad = self.call("create_dataset", name="Broken", content='{"messages": [{"role": "user", "content": "hi"}]}\n')
            self.assertTrue(error)
            self.assertIn("assistant", bad)

            error, suite = self.call("create_suite", name="Checks", path=str(EXAMPLES / "order-extraction.suite.jsonl"))
            self.assertFalse(error, suite)

            error, recipe = self.call("create_recipe", name="sim", executor="simulate", suite_id=suite["id"],
                                      config={"steps": 30, "checkpoints": 3, "seconds_per_step": 0.01})
            self.assertFalse(error, recipe)
            error, check = self.call("check_compatibility", model_id=self.model["id"], recipe_id=recipe["id"], dataset_id=dataset["id"])
            self.assertTrue(check["ok"], check)

            error, run = self.call("start_training_run", model_id=self.model["id"], recipe_id=recipe["id"], dataset_id=dataset["id"])
            self.assertFalse(error, run)
            error, done = self.call("wait_for_run", run_id=run["id"], timeout_seconds=60)
            self.assertTrue(done["finished"], done)
            self.assertEqual(done["status"], "completed")
            self.assertEqual(len(done["checkpoints"]), 3)
            self.assertIsNotNone(done["best_step"])
            self.assertEqual(done["dataset"]["digest"], dataset["digest"])

            error, metrics = self.call("get_run_metrics", run_id=run["id"])
            self.assertGreater(len(metrics["metrics"]), 10)
            self.assertIn("loss", metrics["metrics"][0])
            error, runs = self.call("list_runs", kind="train")
            self.assertEqual(runs[0]["id"], run["id"])
            error, results = self.call("list_evaluation_results", suite_id=suite["id"])
            self.assertTrue(results)
            self.assertNotIn("samples", results[0])

            # A slow run can be stopped by the agent.
            error, slow = self.call("start_training_run", model_id=self.model["id"], recipe_id=recipe["id"], dataset_id=dataset["id"],
                                    config_overrides={"steps": 1000, "seconds_per_step": 0.05})
            wait_for(lambda: self.wb.run(slow["id"])["status"] == "running", 30)
            error, stopped = self.call("stop_run", run_id=slow["id"])
            self.assertFalse(error, stopped)
            error, final = self.call("wait_for_run", run_id=slow["id"], timeout_seconds=60)
            self.assertEqual(final["status"], "cancelled")

    def test_billable_actions_need_confirmation(self):
        with RunningServer(self.wb):
            self.call("load_examples")
            recipe = next(r for r in self.wb.recipes.list() if r["executor"] == "sft")
            dataset = self.wb.datasets.list()[0]
            error, message = self.call("start_training_run", model_id=self.model["id"], recipe_id=recipe["id"], dataset_id=dataset["id"],
                                       provider="runpod", gpu_type="NVIDIA A40", cost_cap_usd=1)
            self.assertTrue(error)
            self.assertFalse(self.wb.runs())
            error, message = self.call("publish_run", run_id="missing", repo="me/x", confirm="PUBLISH")
            self.assertTrue(error)


class McpStdioTests(unittest.TestCase):
    def test_stdio_session(self):
        home = TempHome(WORKBENCH_PORT=str(free_port()))
        try:
            env = {**os.environ, **home.env, "PYTHONPATH": str(ROOT)}
            messages = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                                                              "clientInfo": {"name": "test", "version": "0"}}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "load_examples", "arguments": {}}},
            ]
            process = subprocess.run([sys.executable, "-m", "workbench", "mcp"], input="".join(json.dumps(m) + "\n" for m in messages),
                                     capture_output=True, text=True, env=env, timeout=60, cwd=home.path)
            replies = {r["id"]: r for r in map(json.loads, process.stdout.splitlines())}
            self.assertEqual(set(replies), {1, 2, 3}, process.stderr)
            self.assertEqual(replies[1]["result"]["serverInfo"]["name"], "model-workbench")
            self.assertGreater(len(replies[2]["result"]["tools"]), 20)
            self.assertFalse(replies[3]["result"]["isError"], replies[3])
            self.assertIn("embedded workbench", process.stderr)
        finally:
            home.cleanup()


if __name__ == "__main__":
    unittest.main()
