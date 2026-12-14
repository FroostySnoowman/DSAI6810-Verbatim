"""Turning HotpotQA's train split into rows that teach the grammar's format.

The target for each row is the output I wish the model had produced: the short
gold answer, then one quote per supporting fact and nothing else. That's aimed
squarely at the thing the cap sweep exposed, which is that the model spends the
whole claim budget on every question because the grammar lets it. The grammar
can't say "cite two", only "cite at most six", so the only place that can come
from is training.

The important constraint on a target is that the sampler has to be able to emit
it. A target containing a character the word rule forbids teaches the model to
produce something it will then be prevented from producing, which is worse than
not training on that row. So rows get checked against the grammar's own alphabet
and dropped when they don't fit, and the drop rate gets reported rather than
quietly absorbed.

Unsloth only imports where there's a CUDA device, same as assignment 6, so it's
imported inside the functions. Everything above `load_base_model` runs on CPU,
which is what lets the tests cover it.
"""

import re

from src import dataset, grammar

BASE_MODEL = "unsloth/Llama-3.2-1B-Instruct"
MAX_SEQ_LENGTH = 8192

# Roughly four characters to a token. Used to drop rows that wouldn't fit
# rather than let the trainer truncate them, because truncation cuts the end
# off the target, which is where the quotes are.
CHARS_PER_TOKEN = 4

# Assignment 6's settings, which came from Unsloth's own notebook. The only one
# I've changed is the sequence length, because ten Wikipedia paragraphs and a
# grammar's worth of output do not fit in 1024 tokens.
LORA_RANK = 16
LEARNING_RATE = 2e-4
BATCH_SIZE = 1
GRAD_ACCUM = 8
EPOCHS = 2

INSTRUCTION_PART = "<|start_header_id|>user<|end_header_id|>\n\n"
RESPONSE_PART = "<|start_header_id|>assistant<|end_header_id|>\n\n"

# Not re.escape'd. These constants are character class fragments already, with
# ranges in them, and escaping turns `a-zA-Z0-9` into three literal letters and
# a hyphen. The first version did exactly that and rejected the word "yes".
_WORD = re.compile(
    rf"^[{grammar.WORD_START}][{grammar.WORD_BODY}]"
    rf"{{0,{grammar.MAX_WORD_BODY}}}[{grammar.WORD_END}]?$"
)


def representable(answer):
    """Can the grammar's answer rule actually emit this string?

    HotpotQA answers include accents, currency and the odd piece of punctuation
    the word rule doesn't allow. Those rows get dropped rather than taught.
    """
    words = answer.split()
    return bool(words) and all(_WORD.match(w) for w in words)


def target(item):
    """The output I want: short answer, then exactly the supporting facts."""
    lines = [f"<answer>{item['answer']}</answer>"]
    by_title = {title: source_id for source_id, title in item["titles"].items()}
    for title, index in sorted(item["gold"], key=lambda g: (g[0], g[1])):
        source_id = by_title.get(title)
        if source_id is None:
            continue
        sentences = dict(item["sources"]).get(source_id, [])
        if index < len(sentences):
            lines.append(f'<quote src="{source_id}">{sentences[index]}</quote>')
    return "\n".join(lines) + "\n"


def usable(item, text, max_claims=grammar.MAX_CLAIMS):
    """A target is only worth training on if the grammar could produce it.

    Three ways it can fail. The quotes might not be in the sources, which the
    construction should prevent but the dataset gets a vote. The target might
    have no quotes at all. And it might have more quotes than the claim cap
    allows, which is the one that caught me: HotpotQA has questions with seven
    supporting facts and the cap is six, so those targets teach an output the
    sampler is going to refuse.
    """
    parsed = grammar.parse(text)
    if not parsed["quotes"] or len(parsed["quotes"]) > max_claims:
        return False
    allowed = {(i, s) for i, sentences in item["sources"] for s in sentences}
    return all(q in allowed for q in parsed["quotes"])


def build_rows(rows, max_rows=None, max_seq_length=MAX_SEQ_LENGTH):
    """Prompt and target pairs, with the ones the grammar can't emit removed."""
    kept, dropped = [], {"answer": 0, "target": 0, "too_long": 0}
    budget = max_seq_length * CHARS_PER_TOKEN
    for row in rows:
        item = dataset.example(row)
        if not representable(item["answer"]):
            dropped["answer"] += 1
            continue
        text = target(item)
        if not usable(item, text):
            dropped["target"] += 1
            continue
        prompt = dataset.prompt(item)
        if len(prompt) + len(text) > budget:
            dropped["too_long"] += 1
            continue
        kept.append({"prompt": prompt, "target": text})
        if max_rows is not None and len(kept) >= max_rows:
            break
    return kept, dropped


def as_chat(row):
    return [
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": row["target"]},
    ]


def load_base_model(model_name=BASE_MODEL, max_seq_length=MAX_SEQ_LENGTH):
    from unsloth import FastLanguageModel  # pragma: no cover - needs CUDA

    return FastLanguageModel.from_pretrained(  # pragma: no cover - needs CUDA
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
