"""Serves the demo as a Modal ASGI app.

No GPU on this container. It holds a web server and calls the two that do have
one. The API key stays in a Modal secret and never reaches a laptop, which is
the same reason the optimizer ran here in assignment 10.

The questions are drawn once at startup from the held out split, so the demo
asks the same things the numbers in `notes/` were measured on.

    modal deploy gpu/demo_app.py
"""

import modal

SCALEDOWN_SECONDS = 300
# Modal cancels an input at 300s by default and a cold GPU behind this can take
# longer, so the container would kill its own request. Assignment 11 taught me
# that one by serving a page that never answered.
REQUEST_TIMEOUT = 900
CONCURRENCY = 8

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("gradio==6.32.0", "requests==2.32.3", "datasets==5.0.1")
    .add_local_dir("src", "/root/src")
)

app = modal.App("verbatim-demo", image=image)


@app.function(
    secrets=[modal.Secret.from_name("hw7-api-key")],
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=REQUEST_TIMEOUT,
    max_containers=1,
)
@modal.concurrent(max_inputs=CONCURRENCY)
@modal.asgi_app()
def ui():
    from fastapi import FastAPI
    from gradio.routes import mount_gradio_app

    from src.demo import build_app, load_questions

    return mount_gradio_app(
        app=FastAPI(), blocks=build_app(load_questions(n=12)), path="/"
    )
