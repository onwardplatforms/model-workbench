import json
import os
import unittest

from tests.helpers import EXAMPLES, TempHome, fake_hub
from workbench import hf
from workbench.datasets import DatasetError, detect_format, is_eval_row, parse_records, prepare
from workbench.recipes import EXECUTORS, check_compatibility, estimate_memory_gb
from workbench.scoring import extract_json, score


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.home = TempHome()
        self.wb = self.home.workbench()

    def tearDown(self):
        self.home.cleanup()

    def test_mixed_formats_are_reported_clearly(self):
        from workbench.datasets import DatasetError, detect_format

        with self.assertRaises(DatasetError) as caught:
            detect_format([{"messages": []}, {"messages": []}, {"prompt": "x", "completion": "y"}])
        self.assertIn("record 3", str(caught.exception))
        self.assertIn("mix", str(caught.exception))

    def test_detects_formats(self):
        self.assertEqual(detect_format([{"messages": []}]), "chat/v1")
        self.assertEqual(detect_format([{"prompt": "a", "completion": "b"}]), "instruction/v1")
        self.assertEqual(detect_format([{"instruction": "a", "output": "b"}]), "instruction/v1")
        self.assertEqual(detect_format([{"text": "a"}]), "text/v1")
        with self.assertRaises(DatasetError):
            detect_format([{"question": "a"}])

    def test_csv_and_alpaca_rows_are_normalized(self):
        records = parse_records("instruction,input,output\nAdd,2 and 2,4\nSay hi,,hello\n", "rows.csv")
        fmt, train, held_out = prepare(records, None, 0)
        self.assertEqual(fmt, "instruction/v1")
        self.assertEqual(json.loads(train[0]), {"prompt": "Add\n\n2 and 2", "completion": "4"})
        self.assertEqual(held_out, [])

    def test_invalid_rows_are_reported_with_positions(self):
        rows = [{"messages": [{"role": "user", "content": "hi"}]}, {"messages": [{"role": "robot", "content": "x"}, {"role": "assistant", "content": "y"}]}]
        with self.assertRaises(DatasetError) as caught:
            prepare(rows, "chat/v1", 0.1)
        self.assertIn("record 1", caught.exception.errors[0])
        self.assertIn("last message must be from the assistant", caught.exception.errors[0])
        self.assertIn("unknown role", caught.exception.errors[1])

    def test_split_is_deterministic_and_versions_are_immutable(self):
        content = (EXAMPLES / "order-extraction.train.jsonl").read_bytes()
        first = self.wb.datasets.create("Orders", content, eval_fraction=0.1)
        second = self.wb.datasets.create("Orders", content, eval_fraction=0.1)
        self.assertEqual((first["version"], second["version"]), (1, 2))
        self.assertEqual(first["digest"], second["digest"])
        self.assertEqual(first["train_rows"] + first["eval_rows"], 600)
        self.assertTrue(20 < first["eval_rows"] < 110)
        with self.assertRaises(PermissionError):
            open(os.path.join(first["path"], "train.jsonl"), "a").close()
        page = self.wb.datasets.items(first["id"], "train", 0, 5, "lisbon")
        self.assertTrue(all("lisbon" in json.dumps(item).lower() for item in page["items"]))
        self.assertGreater(page["total"], 0)

    def test_eval_split_membership_depends_only_on_content(self):
        self.assertEqual(is_eval_row('{"text":"a"}', 0.5), is_eval_row('{"text":"a"}', 0.5))
        self.assertFalse(is_eval_row('{"text":"a"}', 0))

    def test_suite_validation(self):
        suite = self.wb.suites.create("Checks", (EXAMPLES / "order-extraction.suite.jsonl").read_bytes())
        self.assertEqual(suite["items"], 60)
        with self.assertRaises(DatasetError):
            self.wb.suites.create("Bad", '{"prompt": "x"}\n')
        with self.assertRaises(DatasetError):
            self.wb.suites.create("Bad", '{"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}], "expected": "y"}\n')


class ScoringTests(unittest.TestCase):
    def test_scorers(self):
        self.assertEqual(score("  Paris ", "paris", "exact"), 1.0)
        self.assertEqual(score("It is Paris.", ["paris", "lyon"], "contains"), 1.0)
        self.assertEqual(score("id-42", r"id-\d+", "regex"), 1.0)
        expected = {"item": "mug", "quantity": 3, "city": None}
        self.assertEqual(score('```json\n{"item": "mug", "quantity": 3, "city": null}\n```', expected, "json"), 1.0)
        self.assertAlmostEqual(score('{"item": "mug", "quantity": 4}', expected, "json"), 2 / 3)
        self.assertEqual(score("no json here", expected, "json"), 0.0)
        self.assertEqual(extract_json('Sure! {"a": 1} done'), {"a": 1})


class HubTests(unittest.TestCase):
    def test_normalizes_repo_ids(self):
        self.assertEqual(hf.normalize_repo("https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/main"), "Qwen/Qwen2.5-0.5B")
        for bad in ("", "noslash", "a/b/c", "../x/y"):
            with self.assertRaises(hf.HubError):
                hf.normalize_repo(bad)

    def test_lookup_pins_commit_and_detects_interface(self):
        fetch = fake_hub()
        info = hf.lookup_model("example-org/tiny-chat", "main", fetch=fetch)
        self.assertEqual(info.sha, "a" * 40)
        self.assertEqual(info.interface, "causal-lm")
        self.assertEqual(info.license, "apache-2.0")
        self.assertIn("/api/models/example-org/tiny-chat/revision/main", fetch.calls[0])

    def test_unsupported_architecture_and_errors(self):
        info = hf.lookup_model("o/vision", fetch=fake_hub({"id": "o/vision", "sha": "b" * 40, "config": {"architectures": ["ViTModel"]}}))
        self.assertEqual(info.interface, "unsupported")
        with self.assertRaises(hf.HubError) as caught:
            hf.lookup_model("o/private", fetch=fake_hub(status=401))
        self.assertIn("HF_TOKEN", str(caught.exception))

    def test_parameter_estimate_from_config(self):
        estimate = hf.estimate_parameters({"hidden_size": 896, "num_hidden_layers": 24, "vocab_size": 151936, "intermediate_size": 4864})
        self.assertTrue(350e6 < estimate < 650e6)

    def test_dataset_import_rejects_unsupported_files(self):
        with self.assertRaises(hf.HubError):
            hf.download_dataset_file("o/d", "data.parquet", fetch=fake_hub())
        with self.assertRaises(hf.HubError):
            hf.download_dataset_file("o/d", "../../etc/passwd.json", fetch=fake_hub())


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.home = TempHome()
        self.wb = self.home.workbench()

    def tearDown(self):
        self.home.cleanup()

    def test_recipe_validation_and_revisions(self):
        recipe = self.wb.recipes.create({"name": "LoRA", "executor": "sft", "config": {"epochs": "2", "method": "lora"}})
        self.assertEqual(recipe["config"]["epochs"], 2.0)
        self.assertEqual(recipe["config"]["lora_r"], 16)
        self.assertEqual(recipe["providers"], ["local", "runpod"])
        updated = self.wb.recipes.update(recipe["id"], {"config": {**recipe["config"], "learning_rate": 1e-4}})
        self.assertEqual(updated["revision"], 2)
        for bad in ({"name": "x", "executor": "sft", "config": {"epochs": -1}},
                    {"name": "x", "executor": "sft", "config": {"unknown": 1}},
                    {"name": "x", "executor": "sft", "config": {"method": "magic"}},
                    {"name": "x", "executor": "simulate", "providers": ["aws"]},
                    {"name": "x", "executor": "evaluate"},
                    {"name": "", "executor": "sft"},
                    {"name": "LoRA", "executor": "sft"}):
            with self.assertRaises(ValueError, msg=bad):
                self.wb.recipes.create(bad)

    def test_compatibility_uses_contracts(self):
        recipe = self.wb.recipes.create({"name": "LoRA", "executor": "sft"})
        model = {"repo": "o/m", "interface": "causal-lm", "parameters": 500_000_000, "gated": 0}
        dataset = {"format": "chat/v1"}
        ok = check_compatibility(model=model, recipe=recipe, dataset=dataset, provider="local", ml_ready=True)
        self.assertTrue(ok["ok"], ok)
        self.assertIsNotNone(ok["estimated_memory_gb"])
        vision = check_compatibility(model={**model, "interface": "unsupported"}, recipe=recipe, dataset=dataset, provider="local", ml_ready=True)
        self.assertEqual(vision["issues"][0]["field"], "model")
        no_ml = check_compatibility(model=model, recipe=recipe, dataset=dataset, provider="local", ml_ready=False)
        self.assertEqual(no_ml["issues"][0]["field"], "provider")
        runpod = check_compatibility(model=model, recipe=recipe, dataset=dataset, provider="runpod", runpod_blockers=["no key"])
        self.assertEqual(runpod["issues"], [{"field": "provider", "message": "no key"}])

    def test_memory_estimate_orders_methods(self):
        self.assertLess(estimate_memory_gb(7e9, "lora"), estimate_memory_gb(7e9, "full"))
        self.assertIsNone(estimate_memory_gb(None))

    def test_executor_registry_is_allowlisted(self):
        self.assertEqual(set(EXECUTORS), {"sft", "simulate", "evaluate"})
        self.assertFalse(EXECUTORS["evaluate"].selectable)


if __name__ == "__main__":
    unittest.main()
