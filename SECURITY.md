# Security

## Reporting a vulnerability

Please report security issues privately through GitHub's **Report a vulnerability**
(Security → Advisories) on this repository rather than in a public issue. Include steps
to reproduce. We aim to acknowledge reports within a few working days.

## Security model

Model Workbench is a **single-user tool for your own computer**.

- **No login.** The app binds to `127.0.0.1`. Anyone who can reach the app port can
  start runs, read your data and spend your RunPod credit. Do not bind it to a network
  interface or tunnel it.
- **DNS rebinding and CSRF.** Requests with an unexpected `Host` header are rejected, and
  state-changing API calls must carry an `X-Workbench: 1` header, which other websites
  cannot add to cross-site requests.
- **Strict Content Security Policy.** Only the app's own scripts and styles load, and the
  UI never inserts data as HTML.
- **Runner gateway.** For RunPod, only the gateway port is exposed. It serves the runner
  endpoints and `/api/health`, nothing else. Each run gets an HMAC token bound to that
  run, compared in constant time, and the token stops working when the run ends.
- **Uploads are verified.** Artifact paths cannot escape the run folder, and every upload
  must match its declared size and SHA-256. Bundles are extracted on the pod with path
  checks.
- **Secrets stay server-side.** `RUNPOD_API_KEY` is only sent to RunPod. Local trainers
  and model servers do not inherit it. `HF_TOKEN` goes to a pod only if you tick the box
  for that run. Deployment API keys are never returned to the browser.
- **Billable actions are gated.** RunPod launches need `WORKBENCH_RUNPOD_ENABLED=1`, a
  typed confirmation, the current price, and a spending cap.
- **Data at rest** lives unencrypted in `~/.model-workbench` (mode 0700). Protect it like
  any other private data on your disk.

## Things to know

- Executors run as your user with your file permissions. Only run recipes and code you trust.
- Loading a model from Hugging Face can execute code only if `trust_remote_code` is
  enabled, and the workbench never enables it.
- Third-party models and datasets can be malicious or unlicensed. Check their source.
