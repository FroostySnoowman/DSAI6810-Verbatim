"""Runs the evaluation on Modal, where the key lives and the GPU is.

The loop is small on purpose. Build the grammar for one question, send it with
the prompt, parse what comes back, score it against HotpotQA's own answer key,
average. Everything interesting is in `src/`, and this file only moves data
between those pieces and the server.

It runs here rather than on my laptop for the same reason assignment 10's
optimizer did. The API key is a Modal secret, and running it locally would mean
exporting it into a shell, which is how I ended up rotating a key in assignment 7.

    modal run gpu/eval_app.py --n 20
"""

import json

import modal

# Mirrors grammar.MAX_CLAIMS. Spelled out because src/ only exists inside the
# image, and there's a test that fails if the two ever drift apart.
DEFAULT_CLAIMS = 6

# Pinned. The point of this run is a number I'm going to quote, and a silently
# different library version is a silently different number.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("requests==2.32.3", "datasets==5.0.1")
    .add_local_dir("src", "/root/src")
)

app = modal.App("verbatim-eval", image=image)
results = modal.Volume.from_name("verbatim-results", create_if_missing=True)

TIMEOUT = 3600
RESULTS_DIR = "/results"


@app.function(
    secrets=[modal.Secret.from_name("hw7-api-key")],
    volumes={RESULTS_DIR: results},
    timeout=TIMEOUT,
)
def run(
    base_url,
    model_label,
    n=20,
    seed=0,
    allow_abstain=False,
    drop_gold=False,
    max_claims=DEFAULT_CLAIMS,
    use_grammar=True,
):
    """Score `n` held out questions and hand back the summary.

    `drop_gold` removes the passages HotpotQA says contain the answer, which
    leaves the question unanswerable from what's retrieved. That's the arm that
    asks what the constraint costs when there's nothing right to cite, and it's
    the only way to find out whether a grammar that always demands a citation
    can ever decline to give one.
    """
    import os
    import time

    import requests

    from src import dataset, evaluate, grammar

    headers = {"Authorization": f"Bearer {os.environ['LLAMA_API_KEY']}"}

    # llama.cpp answers 503 while it loads a model off the volume. That's a
    # normal cold start and not a failure, so it gets waited out before the run
    # starts rather than counted as an error partway through.
    for _ in range(60):
        probe = requests.post(
            f"{base_url}/completion",
            headers=headers,
            json={"prompt": "hi", "n_predict": 1},
            timeout=300,
        )
        if probe.status_code != 503:
            break
        time.sleep(10)

    rows = dataset.load_rows(n=n, seed=seed)
    scores, transcript = [], []

    for row in rows:
        item = dataset.example(row)
        sources = item["sources"]
        if drop_gold:
            keep = {t for t, _ in item["gold"]}
            sources = [(i, s) for i, s in sources if item["titles"][i] not in keep]
            if not sources:
                continue

        gbnf = grammar.build(
            sources, max_claims=max_claims, allow_abstain=allow_abstain
        )
        # The counterfactual. Every other number in this project is measured
        # with the grammar on, which means nothing measures what it prevents.
        # Here the format is asked for in words instead and the output gets
        # scored twice: as it arrives, and after snapping each quote onto the
        # sentence it was reaching for.
        body = {
            "prompt": dataset.prompt(
                {**item, "sources": sources}, spell_out_format=not use_grammar
            ),
            "n_predict": 500,
            "temperature": 0.0,
        }
        if use_grammar:
            body["grammar"] = gbnf
        started = time.time()
        response = requests.post(
            f"{base_url}/completion", headers=headers, json=body, timeout=1200
        )
        response.raise_for_status()
        content = response.json().get("content", "")
        parsed = grammar.parse(content)

        scoring_item = {**item, "sources": sources}
        scored = evaluate.score(scoring_item, parsed)
        scored["seconds"] = round(time.time() - started, 1)
        if not use_grammar:
            fixed, exact = evaluate.repair(parsed["quotes"], sources)
            scored["exact_before_repair"] = (
                exact / len(parsed["quotes"]) if parsed["quotes"] else 1.0
            )
            repaired = evaluate.score(scoring_item, {**parsed, "quotes": fixed})
            scored["citation_f1_repaired"] = repaired["citation_f1"]
            scored["quotes_kept_after_repair"] = len(fixed)
        scores.append(scored)
        transcript.append(
            {
                "id": item["id"],
                "question": item["question"],
                "gold": item["answer"],
                "output": content,
                "score": scored,
            }
        )

    summary = evaluate.aggregate(scores)
    summary["model"] = model_label
    summary["allow_abstain"] = allow_abstain
    summary["drop_gold"] = drop_gold
    summary["max_claims"] = max_claims
    summary["use_grammar"] = use_grammar
    # Wall clock per question, so the constrained and unconstrained arms can
    # be compared on cost as well as quality. Grammar construction is folded
    # in; it is around a tenth of a millisecond and invisible next to decode.
    times = [s["seconds"] for s in scores if "seconds" in s]
    if times:
        summary["seconds_mean"] = sum(times) / len(times)
        summary["seconds_max"] = max(times)
        print(f"  {'seconds_mean':<26} {summary['seconds_mean']:.1f}")
        print(f"  {'seconds_max':<26} {summary['seconds_max']:.1f}")
    for extra in (
        "exact_before_repair",
        "citation_f1_repaired",
        "quotes_kept_after_repair",
    ):
        values = [s[extra] for s in scores if extra in s]
        if values:
            summary[extra] = sum(values) / len(values)
            print(f"  {extra:<26} {summary[extra]:.3f}")

    name = (
        f"{model_label}-claims{max_claims}"
        f"-abstain{int(allow_abstain)}-dropgold{int(drop_gold)}"
        f"-grammar{int(use_grammar)}"
    )
    with open(f"{RESULTS_DIR}/{name}.json", "w") as handle:
        json.dump({"summary": summary, "transcript": transcript}, handle, indent=2)
    results.commit()

    print(f"\n=== {name} ===")
    print(evaluate.report(summary))
    return summary


@app.function(
    secrets=[modal.Secret.from_name("hw7-api-key")],
    volumes={RESULTS_DIR: results},
    timeout=TIMEOUT,
)
def sweep(base_url: str, model_label: str, caps: str = "2,3,4,6", n: int = 20):
    """The same questions at several claim caps.

    The first run emitted exactly MAX_CLAIMS quotes on every question, which is
    the model finding out that citing everything maximizes recall. The cap is
    therefore not a detail, it's the precision knob, so it gets measured instead
    of picked.
    """
    # Modal hands CLI arguments over as strings unless the signature is
    # annotated, so the first run of this iterated the characters of "2,3,4,6"
    # and sliced a list with a string. Parsed here rather than trusted.
    out = {}
    for cap in [int(c) for c in str(caps).split(",") if c.strip()]:
        out[cap] = run.local(
            base_url=base_url, model_label=model_label, n=n, max_claims=cap
        )
    print(
        f"\n{'cap':>4} {'prec':>6} {'recall':>7} {'f1':>6} {'quotes':>7} {'verbatim':>9}"
    )
    for cap, s in out.items():
        print(
            f"{cap:>4} {s['citation_precision']:>6.3f} {s['citation_recall']:>7.3f} "
            f"{s['citation_f1']:>6.3f} {s['n_quotes']:>7.2f} {s['quote_fidelity']:>9.3f}"
        )
    return out


@app.local_entrypoint()
def main(
    base_url: str = "https://froostysnoowman--hw10-serve-plain-serve.us-east.modal.run",
    model_label: str = "qwen2.5-7b",
    n: int = 20,
    allow_abstain: bool = False,
    drop_gold: bool = False,
    use_grammar: bool = True,
):
    run.remote(
        base_url=base_url,
        model_label=model_label,
        n=n,
        allow_abstain=allow_abstain,
        drop_gold=drop_gold,
        use_grammar=use_grammar,
    )
