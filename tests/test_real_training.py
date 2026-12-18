"""Optional: real fine-tuning, evaluation and serving with a small public model.

Skipped unless WORKBENCH_TEST_ML_PYTHON points at a Python with torch, transformers and
peft. The model is read from the Hugging Face cache; set HF_HUB_OFFLINE=1 to guarantee
no downloads. Example:

    WORKBENCH_TEST_ML_PYTHON=/path/to/venv/bin/python HF_HOME=~/.cache/huggingface HF_HUB_OFFLINE=1 \
    WORKBENCH_TEST_MODEL=Qwen/Qwen2.5-0.5B-Instruct python -m unittest tests.test_real_training -v
"""

import os
import time
import unittest

from tests.helpers import EXAMPLES, RunningServer, TempHome, free_port, request, wait_for

ML_PYTHON = os.environ.get("WORKBENCH_TEST_ML_PYTHON", "")
MODEL = os.environ.get("WORKBENCH_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


@unittest.skipUnless(ML_PYTHON, "set WORKBENCH_TEST_ML_PYTHON to run real training")
class RealTraining(unittest.TestCase):
    def test_lora_train_evaluate_and_serve(self):
        env = {"WORKBENCH_PORT": str(free_port()), "WORKBENCH_PYTHON": ML_PYTHON}
        for key in ("HF_HOME", "HF_HUB_OFFLINE", "HF_TOKEN"):
            if os.environ.get(key):
                env[key] = os.environ[key]
        home = TempHome(**env)
        wb = home.workbench()
        try:
            with RunningServer(wb) as server:
                offline = os.environ.get("HF_HUB_OFFLINE") == "1"
                status, model = request(server.base, "POST", "/api/models", {"repo": MODEL, "offline": offline})
                self.assertEqual(status, 200, model)
                self.assertEqual(model["interface"], "causal-lm")
                _, dataset = request(server.base, "POST", "/api/datasets?name=Orders", raw=(EXAMPLES / "order-extraction.train.jsonl").read_bytes())
                _, suite = request(server.base, "POST", "/api/suites?name=Checks", raw=(EXAMPLES / "order-extraction.suite.jsonl").read_bytes())
                status, recipe = request(server.base, "POST", "/api/recipes", {
                    "name": "tiny-lora", "executor": "sft", "suite_id": suite["id"], "providers": ["local"],
                    "config": {"max_steps": 40, "batch_size": 4, "max_length": 256, "checkpoints": 2, "learning_rate": 3e-4,
                               "suite_max_items": 16, "max_new_tokens": 64}})
                self.assertEqual(status, 200, recipe)
                status, check = request(server.base, "POST", "/api/compatibility", {
                    "model_id": model["id"], "recipe_id": recipe["id"], "dataset_id": dataset["id"], "provider": "local"})
                self.assertTrue(check["ok"], check)
                started = time.time()
                status, run = request(server.base, "POST", "/api/runs", {
                    "model_id": model["id"], "recipe_id": recipe["id"], "dataset_id": dataset["id"], "provider": "local"})
                self.assertEqual(status, 200, run)
                done = wait_for(lambda: wb.run(run["id"])["status"] in ("completed", "failed", "cancelled") and wb.run_detail(run["id"]), timeout=1800, interval=2)
                self.assertEqual(done["status"], "completed", done.get("error"))
                print(f"\ntraining took {time.time() - started:.0f}s")
                scores = {e["target"]: e["metrics"].get("score") for e in done["evaluations"]}
                print("suite scores:", scores)
                self.assertIn("base", scores)
                self.assertEqual(len(done["checkpoints"]), 2)
                self.assertTrue(all(c["eval_loss"] is not None for c in done["checkpoints"]))
                best = max(v for k, v in scores.items() if k != "base")
                self.assertGreaterEqual(best, scores["base"], "fine-tuning should not be worse than the base model on its own task")
                self.assertTrue(all(a["verified"] for a in done["artifacts"]))
                self.assertTrue(any(a["name"] == "final/adapter_model.safetensors" for a in done["artifacts"]))

                status, evaluation = request(server.base, "POST", "/api/evaluations", {
                    "target": "checkpoint", "run_id": run["id"], "suite_id": suite["id"], "config": {"max_items": 8, "max_new_tokens": 64}})
                self.assertEqual(status, 200, evaluation)
                finished = wait_for(lambda: wb.run(evaluation["id"])["status"] in ("completed", "failed") and wb.run_detail(evaluation["id"]), timeout=900, interval=2)
                self.assertEqual(finished["status"], "completed", finished.get("error"))
                self.assertEqual(finished["evaluations"][0]["target"], f"checkpoint:{done['best_step']}")

                status, deployment = request(server.base, "POST", "/api/deployments", {"run_id": run["id"], "provider": "local"})
                self.assertEqual(status, 200, deployment)
                wait_for(lambda: wb.deployment(deployment["id"])["status"] in ("ready", "failed"), timeout=600, interval=1)
                self.assertEqual(wb.deployment(deployment["id"])["status"], "ready", wb.deployment(deployment["id"]).get("error"))
                status, reply = request(server.base, "POST", f"/api/deployments/{deployment['id']}/chat", {"messages": [
                    {"role": "system", "content": "Extract the order from the message. Reply with only JSON using the keys item, color, quantity, city and deadline. Use null for anything not mentioned."},
                    {"role": "user", "content": "Send 4 green kettles to Oslo by Monday."}], "max_tokens": 64})
                self.assertEqual(status, 200, reply)
                text = reply["choices"][0]["message"]["content"]
                print("playground reply:", text)
                self.assertIn("kettle", text.lower())
                request(server.base, "POST", f"/api/deployments/{deployment['id']}/stop")
                self.assertEqual(wb.deployment(deployment["id"])["status"], "stopped")
        finally:
            for row in wb.db.all("SELECT * FROM deployments WHERE status IN ('starting','ready')"):
                wb.stop_deployment(row["id"])
            home.cleanup()


if __name__ == "__main__":
    unittest.main()
