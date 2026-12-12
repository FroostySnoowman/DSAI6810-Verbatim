"""Serves the fine tuned model with llama.cpp, so the grammar can be enforced.

The grammar has to be applied at sampling time, which means the server owns it,
which means llama.cpp. The adapter was merged into a q4_k_m GGUF during training
rather than served separately, because the merged path is the one that already
worked in assignment 7 and this is not the week to debug a new one.

No `--grammar-file` here, unlike assignment 9. That server had one grammar for
its whole life. This one gets a different grammar on every request, built from
whatever retrieval returned, so it arrives in the request body instead.

    modal deploy gpu/serve_app.py
"""

import subprocess

import modal

PORT = 8080
GPU_TYPE = "T4"
MODEL_DIR = "/model"
SCALEDOWN_SECONDS = 120

# Found by searching the volume rather than hardcoded, because unsloth decides
# the directory name and it isn't the one you hand it.
MODEL_GLOB = "*.Q4_K_M.gguf"

# Four slots, and the context split between them. Setting the slots without
# raising the context would quietly give each request a quarter of the room,
# which is the trap I walked into in assignment 11.
PARALLEL_SLOTS = 4
CONTEXT_PER_SLOT = 8192

LLAMA_CPP_VERSION = "b11636"
LLAMA_CPP_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_VERSION}/llama-{LLAMA_CPP_VERSION}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)

image = (
    # The CUDA runtime image and not debian_slim. The CUDA build of llama.cpp
    # is compiled against GLIBC 2.38 and Debian 12 ships 2.36, which cost me an
    # afternoon in assignment 9 and fails at startup rather than at build.
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-runtime-ubuntu24.04", add_python="3.11"
    )
    .apt_install("curl", "libgomp1", "libcurl4-openssl-dev")
    .run_commands(
        "mkdir -p /opt/llama",
        f"curl -fsSL {LLAMA_CPP_URL} -o /tmp/llama.tar.gz",
        "tar -xzf /tmp/llama.tar.gz -C /opt/llama --strip-components=1",
        "rm /tmp/llama.tar.gz",
        # Fails the build rather than the deploy if the binary can't run.
        "/opt/llama/llama-server --version",
    )
    .env({"LD_LIBRARY_PATH": "/opt/llama"})
)

app = modal.App("verbatim-serve", image=image)
weights = modal.Volume.from_name("verbatim-weights", create_if_missing=True)


@app.function(
    gpu=GPU_TYPE,
    volumes={MODEL_DIR: weights},
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=900,
    max_containers=1,
    secrets=[modal.Secret.from_name("hw7-api-key")],
)
@modal.concurrent(max_inputs=PARALLEL_SLOTS)
@modal.web_server(PORT, startup_timeout=900)
def serve():
    import os
    import pathlib

    found = sorted(pathlib.Path(MODEL_DIR).rglob(MODEL_GLOB))
    if not found:
        raise RuntimeError(f"no {MODEL_GLOB} on the weights volume, train first")
    model_path = str(found[0])
    print(f"serving {model_path}")

    subprocess.Popen(
        [
            "/opt/llama/llama-server",
            "--model",
            model_path,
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
            "verbatim-1b",
        ]
    )
