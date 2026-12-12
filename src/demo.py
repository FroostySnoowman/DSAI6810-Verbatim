"""The browser demo, which exists to make the grammar visible.

The whole argument of this project is invisible in a normal chat window. An
answer with citations looks the same whether the citations were guaranteed or
merely requested, which is the point I kept making about the rendered HTML in
assignment 11. So this shows the generated grammar next to the answer, because
the grammar is the thing that changed and it's different on every question.

Three controls that matter. The model switch is base against tuned, which is the
measured result from `notes/three-arms.md`. The claim cap is live, because the
model spends whatever it's given and watching that happen is more convincing
than my table saying so. And "hide the answer" strips the passages that contain
it, which is the abstention experiment: the system then cites, confidently and
verbatim, something irrelevant.

The ask function is injected so the tests hand over a fake and CI needs no GPU.
"""

import html as html_mod

from src import dataset, evaluate, grammar

TUNED = "Fine tuned 1B"
BASE = "Untouched 1B"

MODELS = {
    TUNED: "https://froostysnoowman--verbatim-serve-serve.us-east.modal.run",
    BASE: "https://froostysnoowman--verbatim-serve-base-serve.us-east.modal.run",
}

TITLE = "Verbatim: citations the sampler enforces"
BLURB = (
    "Every quote below is a sentence from one of the numbered sources, attributed "
    "to the source it came from. Not because the output was checked, but because "
    "the grammar on the right was built from those passages and nothing else was "
    "reachable. Pick a question, then try raising the cap or hiding the answer."
)

WAKING = (
    "The GPU is waking up. It scales to zero, so the first question after an idle "
    "spell waits on a model loading."
)


# A cold container boots and loads a model before it answers anything, and
# llama.cpp says so with a 503 rather than by waiting. Reporting that to the
# viewer and stopping means the first click after an idle spell always fails,
# which is the same thing that made my assignment 11 front end look broken.
COLD_ATTEMPTS = 30
COLD_SECONDS = 10


def ask_server(url, prompt, gbnf, key, timeout=300, sleep=None):  # pragma: no cover
    import time

    import requests

    sleep = sleep or time.sleep
    body = {"prompt": prompt, "n_predict": 500, "temperature": 0.0}
    if gbnf:
        body["grammar"] = gbnf

    for attempt in range(COLD_ATTEMPTS):
        response = requests.post(
            f"{url}/completion",
            headers={"Authorization": f"Bearer {key}"},
            json=body,
            timeout=timeout,
        )
        if response.status_code == 503 and attempt < COLD_ATTEMPTS - 1:
            sleep(COLD_SECONDS)
            continue
        response.raise_for_status()
        return response.json().get("content", "")
    raise RuntimeError("503 the server never finished loading")


def load_questions(n=12, seed=3, loader=None):  # pragma: no cover - network
    from datasets import load_dataset

    rows = dataset.load_rows(n=n, seed=seed, loader=loader or load_dataset)
    return [dataset.example(row) for row in rows]


def strip_gold(item):
    """Remove the passages that contain the answer, keeping the distractors."""
    keep = {title for title, _ in item["gold"]}
    sources = [(i, s) for i, s in item["sources"] if item["titles"][i] not in keep]
    return {**item, "sources": sources}


def render_sources(item):
    rows = []
    for source_id, sentences in item["sources"]:
        title = html_mod.escape(item["titles"][source_id])
        body = html_mod.escape(" ".join(sentences))
        rows.append(
            f"<p style='margin:.4em 0'><b>[{source_id}] {title}</b><br>"
            f"<span style='opacity:.75'>{body}</span></p>"
        )
    return "".join(rows) or "<p>No sources left.</p>"


def render_answer(parsed, item):
    """The answer with each quote shown under the source it's bound to."""
    if parsed["abstained"]:
        return "<p><b>Declined to answer.</b></p>"
    answer = html_mod.escape(parsed["answer"]) or "(no answer)"
    gold = item["gold"]
    parts = [f"<p style='font-size:1.1em'><b>{answer}</b></p>"]
    for source_id, quote in parsed["quotes"]:
        index = evaluate.locate(quote, source_id, item["sources"])
        title = item["titles"].get(source_id, "?")
        right = (title, index) in gold
        mark = "correct source" if right else "not a supporting fact"
        color = "#1a7f37" if right else "#9a6700"
        parts.append(
            f"<blockquote style='border-left:3px solid {color};margin:.5em 0;"
            f"padding:.2em .8em'>{html_mod.escape(quote)}<br>"
            f"<small style='color:{color}'>[{source_id}] "
            f"{html_mod.escape(title)} &mdash; {mark}</small></blockquote>"
        )
    return "".join(parts)


def answer_question(item, model, cap, hide_answer, ask, key):
    """One question, one grammar, one call. Returns panels for the UI."""
    if hide_answer:
        item = strip_gold(item)
    if not item["sources"]:
        return "<p>Every source was hidden.</p>", "", "", ""

    gbnf = grammar.build(item["sources"], max_claims=cap, allow_abstain=hide_answer)
    try:
        raw = ask(MODELS[model], dataset.prompt(item), gbnf, key)
    except Exception as exc:  # noqa: BLE001 - edge of the app, a popup helps nobody
        note = WAKING if "503" in str(exc) else f"{type(exc).__name__}: {exc}"
        return f"<p>{html_mod.escape(note)}</p>", gbnf, render_sources(item), ""

    parsed = grammar.parse(raw)
    scored = evaluate.score(item, parsed)
    verdict = (
        f"quote fidelity {scored['quote_fidelity']:.2f} &middot; "
        f"citation F1 {scored['citation_f1']:.2f} &middot; "
        f"{scored['n_quotes']} quotes, cap {cap}"
    )
    return render_answer(parsed, item), gbnf, render_sources(item), verdict


def build_app(questions, ask=ask_server, key_getter=None):  # pragma: no cover - gradio
    import os

    import gradio as gr

    key_getter = key_getter or (lambda: os.environ["LLAMA_API_KEY"])
    labels = [f"{i + 1}. {q['question']}" for i, q in enumerate(questions)]

    def run(label, model, cap, hide):
        item = questions[labels.index(label)]
        return answer_question(item, model, int(cap), hide, ask, key_getter())

    with gr.Blocks(title=TITLE) as app:
        gr.Markdown(f"# {TITLE}\n\n{BLURB}")
        with gr.Row():
            question = gr.Dropdown(labels, value=labels[0], label="Question", scale=3)
            model = gr.Radio(list(MODELS), value=TUNED, label="Model")
        with gr.Row():
            cap = gr.Slider(1, 8, value=4, step=1, label="Claim cap")
            hide = gr.Checkbox(label="Hide the answer from the sources")
            go = gr.Button("Ask", variant="primary")
        verdict = gr.Markdown()
        with gr.Row():
            answer = gr.HTML(label="Answer")
            gbnf = gr.Code(label="The grammar built for this question", language=None)
        sources = gr.HTML(label="Sources")

        go.click(
            run,
            inputs=[question, model, cap, hide],
            outputs=[answer, gbnf, sources, verdict],
            api_name="ask",
        )
    return app
