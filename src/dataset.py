"""Loading HotpotQA and turning one row into something the grammar can use.

HotpotQA's distractor split hands over ten paragraphs per question, two of which
are relevant and eight of which are there on purpose to be wrong. That's why I
picked it. The retrieval problem is built in, and `supporting_facts` names the
sentences that should have been cited, by title and index, so the answer key for
citations already exists and I don't have to invent one.

One thing worth being honest about. The dataset is from 2018 and is certainly in
Llama's pretraining, so a memorized answer is possible. The citation numbers are
the ones I trust, because the source ids are assigned per request. A model that
remembers the answer still has no way to know the passage it wants is number 3
today and number 7 tomorrow.
"""

import random

SPLIT_TRAIN = "train"
SPLIT_EVAL = "validation"
DATASET = "hotpotqa/hotpot_qa"
CONFIG = "distractor"


def load_rows(split=SPLIT_EVAL, n=100, seed=0, loader=None):
    """Pull n rows, shuffled with a fixed seed so a rerun scores the same set.

    `loader` is an argument so the tests can hand over something that doesn't
    download 600MB.
    """
    if loader is None:  # pragma: no cover - the real loader needs the network
        from datasets import load_dataset

        loader = load_dataset

    rows = list(loader(DATASET, CONFIG, split=split))
    random.Random(int(seed)).shuffle(rows)
    return rows[: int(n)]


def gold_citations(row):
    """The (title, sentence index) pairs HotpotQA says should be cited."""
    facts = row["supporting_facts"]
    return set(zip(facts["title"], facts["sent_id"], strict=True))


def example(row):
    """One row, flattened into what the rest of the pipeline wants."""
    from src.grammar import sources_from_hotpot

    sources, titles = sources_from_hotpot(row["context"])
    return {
        "id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "sources": sources,
        "titles": titles,
        "gold": gold_citations(row),
    }


def prompt(item, spell_out_format=False):
    """The prompt that goes with the grammar.

    The answer field is asked for short on purpose. The model's instinct is to
    recite the passage into it, which the first probe showed clearly, and the
    quotes are what carry the evidence.
    """
    lines = ["Answer the question using only the sources below.", ""]
    for source_id, sentences in item["sources"]:
        lines.append(
            f"[{source_id}] {item['titles'][source_id]}: {' '.join(sentences)}"
        )
    lines += [
        "",
        f"Question: {item['question']}",
        "",
        "Give the shortest answer that is correct, a few words at most, then quote",
        "the sentences you used. Do not repeat the sources inside the answer.",
    ]
    if spell_out_format:
        # Only for the unconstrained arm. With the grammar on, the format is
        # enforced by the sampler and saying it again in the prompt would make
        # the two arms differ by more than the one thing being compared.
        lines += [
            "",
            "Reply in exactly this format and nothing else:",
            "<answer>your short answer</answer>",
            '<quote src="N">a sentence copied exactly from source N</quote>',
            "Copy each quoted sentence word for word. Do not paraphrase.",
        ]
    lines.append("")
    return "\n".join(lines)
