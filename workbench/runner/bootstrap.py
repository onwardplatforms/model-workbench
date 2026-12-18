"""Bootstrap for a remote pod. Served by the control plane and run with python3.

Environment (set by the control plane when it creates the pod):
WB_API_URL, WB_RUN_ID, WB_TOKEN, WB_MODULE, WB_REQUIRES_ML and optionally HF_TOKEN.

Steps: download the authenticated bundle (runner code, spec, data), extract it safely,
install the training libraries if missing, then run the runner agent in upload mode.
If setup fails, the failure is still reported through the agent so the run ends cleanly.
Afterwards the script waits, so the control plane (not a container restart) ends the pod.
"""

import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

API = os.environ["WB_API_URL"].rstrip("/")
RUN = os.environ["WB_RUN_ID"]
TOKEN = os.environ["WB_TOKEN"]
MODULE = os.environ.get("WB_MODULE", "workbench.trainers.sft")
HEADERS = {"Authorization": "Bearer " + TOKEN, "User-Agent": "model-workbench-runner/0.1"}
PACKAGES = ["transformers>=4.45", "peft>=0.13", "safetensors>=0.4", "huggingface_hub>=0.25", "accelerate>=0.34"]


def fetch(path, target, attempts=8):
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(API + path, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=300) as response, open(target, "wb") as handle:
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        return
                    handle.write(block)
        except OSError as error:
            print("bootstrap: download failed (%s), retrying" % error, flush=True)
            time.sleep(min(60, 2 ** attempt))
    raise SystemExit("bootstrap: could not download " + path)


def safe_extract(archive, destination):
    root = destination.resolve()
    for member in archive.getmembers():
        target = (destination / member.name).resolve()
        if root not in target.parents and target != root:
            raise SystemExit("bootstrap: unsafe path in bundle: " + member.name)
        if not (member.isfile() or member.isdir()):
            raise SystemExit("bootstrap: unexpected entry in bundle: " + member.name)
    archive.extractall(destination)


def main():
    base = Path("/workspace") if Path("/workspace").is_dir() else Path.home()
    workdir = base / "workbench" / RUN
    workdir.mkdir(parents=True, exist_ok=True)
    bundle = workdir / "bundle.tar.gz"
    if not (workdir / "spec.json").exists():
        fetch("/api/runner/runs/%s/bundle" % RUN, bundle)
        with tarfile.open(bundle) as archive:
            safe_extract(archive, workdir)
    os.environ["PYTHONPATH"] = str(workdir)
    os.environ.setdefault("HF_HOME", str(base / "hf-cache"))
    trainer = [sys.executable, "-m", MODULE, str(workdir / "spec.json")]
    needs_ml = os.environ.get("WB_REQUIRES_ML", "1") == "1"
    probe = subprocess.run([sys.executable, "-c", "import torch, transformers, peft"], capture_output=True) if needs_ml else None
    if probe is not None and probe.returncode != 0:
        print("bootstrap: installing training libraries", flush=True)
        install = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *PACKAGES], capture_output=True, text=True)
        if install.returncode != 0:
            message = "Installing training libraries failed:\n" + install.stderr[-1500:]
            trainer = [sys.executable, "-c", "import sys; print(sys.argv[1]); sys.exit(1)", message]
    agent = [sys.executable, "-m", "workbench.runner.agent", "--api", API, "--run", RUN, "--workdir", str(workdir),
             "--output-dir", str(workdir / "output"), "--upload", "--", *trainer]
    code = subprocess.call(agent, cwd=workdir)
    print("bootstrap: runner finished with code %s; waiting for the control plane to end this pod" % code, flush=True)
    time.sleep(6 * 3600)


if __name__ == "__main__":
    main()
