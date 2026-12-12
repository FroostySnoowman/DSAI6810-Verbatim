"""Serves the stock Llama 3.2 1B, untouched, as the control.

This exists because the first comparison I ran was not a comparison. The base
arm was Qwen 7B and the tuned arm was Llama 1B, so any difference between them
is a mix of training and model, and there's no way to tell which from the
numbers. A result like that is worse than no result, because it looks like one.

Same llama.cpp build, same flags, same grammar, same questions as the tuned
server. The only difference is the weights, which is the point.

    modal deploy gpu/serve_base_app.py
"""

import subprocess

import modal

PORT = 8080
GPU_TYPE = "T4"
CACHE_DIR = "/cache"
SCALEDOWN_SECONDS = 120

# The same checkpoint the LoRA was trained on, in GGUF, with nothing of mine in
# it. llama-server pulls it itself so there's no export step to go wrong.
BASE_REPO = "unsloth/Llama-3.2-1B-Instruct-GGUF"
BASE_QUANT = "Q4_K_M"

PARALLEL_SLOTS = 4
CONTEXT_PER_SLOT = 8192

LLAMA_CPP_VERSION = "b11636"
LLAMA_CPP_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_VERSION}/llama-{LLAMA_CPP_VERSION}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-runtime-ubuntu24.04", add_python="3.11"
    )
    .apt_install("curl", "libgomp1", "libcurl4-openssl-dev")
    .run_commands(
        "mkdir -p /opt/llama",
        f"curl -fsSL {LLAMA_CPP_URL} -o /tmp/llama.tar.gz",
        "tar -xzf /tmp/llama.tar.gz -C /opt/llama --strip-components=1",
        "rm /tmp/llama.tar.gz",
        "/opt/llama/llama-server --version",
    )
    .env({"LD_LIBRARY_PATH": "/opt/llama", "LLAMA_CACHE": CACHE_DIR})
)

app = modal.App("verbatim-serve-base", image=image)
cache = modal.Volume.from_name("verbatim-base-cache", create_if_missing=True)


@app.function(
    gpu=GPU_TYPE,
    volumes={CACHE_DIR: cache},
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=900,
    max_containers=1,
    secrets=[modal.Secret.from_name("hw7-api-key")],
)
@modal.concurrent(max_inputs=PARALLEL_SLOTS)
@modal.web_server(PORT, startup_timeout=900)
def serve():
    import os

    subprocess.Popen(
        [
            "/opt/llama/llama-server",
            "-hf",
            f"{BASE_REPO}:{BASE_QUANT}",
            "--host",
            "0.0.0.0",
            "--port",
            str(PORT),
            "--api-key",
            os.environ["LLAMA_API_KEY"],
            "--ctx-size",
            str(PARALLEL_SLOTS * CONTEXT_PER_SLOT),
            "--parallel",
            str(PARALLEL_SLOTS),
            "--n-gpu-layers",
            "99",
            "--alias",
            "llama-3.2-1b-base",
        ]
    )
