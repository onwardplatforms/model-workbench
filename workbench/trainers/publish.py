"""Upload a trained model folder to the Hugging Face Hub.

Creates the repository if needed (private by default), uploads the folder with a
generated model card, and prints the resulting commit as JSON on the last line.

Run: python -m workbench.trainers.publish --folder DIR --repo ORG/NAME [--public] --base REPO --base-revision SHA
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

CARD = """---
base_model: {base}
library_name: {library}
tags:
- model-workbench
---

# {repo}

Fine-tuned from [`{base}`](https://huggingface.co/{base}) (revision `{revision}`) with Model Workbench.

- Method: {method}
- Selected checkpoint: step {step} (by {metric})

Describe the training data, intended use and limitations here before sharing this model.
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--base", required=True)
    parser.add_argument("--base-revision", required=True)
    options = parser.parse_args()
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set", file=sys.stderr)
        return 2
    folder = Path(options.folder)
    manifest_path = folder / "workbench-manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    best = manifest.get("best") or {}
    readme = folder / "README.md"
    if not readme.exists():
        readme.write_text(CARD.format(
            base=options.base, revision=options.base_revision, repo=options.repo,
            library="peft" if (folder / "adapter_config.json").exists() else "transformers",
            method=manifest.get("method", "unknown"), step=best.get("step", "?"), metric=best.get("metric", "?"),
        ))
    api = HfApi(token=token)
    api.create_repo(options.repo, private=not options.public, exist_ok=True, repo_type="model")
    info = api.repo_info(options.repo, repo_type="model")
    if not options.public and not getattr(info, "private", False):
        print(f"Refusing to upload: {options.repo} already exists and is public.", file=sys.stderr)
        return 3
    commit = api.upload_folder(folder_path=str(folder), repo_id=options.repo, repo_type="model",
                               commit_message="Upload from Model Workbench")
    revision = getattr(commit, "oid", None) or str(commit)
    print(json.dumps({"repo": options.repo, "revision": revision, "private": not options.public}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
