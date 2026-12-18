# Deploying and publishing

## Try it locally

On **Deploy**, choose a finished run (or a base model) and **This computer**. A small
server loads the base model plus your adapter on `127.0.0.1` with a random API key, and the
**Playground** lets you chat with it. It is meant for checking behavior, not for serving
traffic. Requests are handled one at a time.

## Publish to Hugging Face

On a finished run, **Publish to Hugging Face** uploads the selected checkpoint (the LoRA
adapter or the full model, plus a model card) to a repository you name.

Requirements:

- `HF_TOKEN` with write access to the target namespace
- `WORKBENCH_HF_PUBLISHING_ENABLED=1`
- typing `PUBLISH` to confirm

Repositories are **private** unless you tick *Make it public*. If the repository already
exists and is public while you asked for private, the upload is refused. Review the model
card and the base model's license before making anything public.

## Serve on RunPod

RunPod deployments run [vLLM](https://github.com/vllm-project/vllm) and expose an
OpenAI-compatible API at `https://<pod-id>-8000.proxy.runpod.net/v1`, protected by an API
key that the workbench generates and keeps.

1. Publish the run to Hugging Face first. The pod downloads the model from there.
2. On **Deploy**, choose the run, **RunPod**, a GPU type id (shown on the New run page),
   a spending cap and an auto-stop time (default 2 hours).
3. If the repository is private, tick *Give the pod my Hugging Face token*.

LoRA runs are served as an adapter on top of the pinned base model (`--enable-lora`).
Full fine-tunes are served directly from the published repository. Base models can be
served without publishing anything.

The Playground works for RunPod deployments too. The workbench proxies the request, so the
key never reaches the browser. The deployment stops automatically at its time or cost limit,
or when you press Stop.

The vLLM path has been tested against the fake RunPod API only. Check the
[vLLM documentation](https://docs.vllm.ai) for the model architectures and LoRA ranks it
supports, and pin `WORKBENCH_RUNPOD_SERVE_IMAGE` to a tested tag.
