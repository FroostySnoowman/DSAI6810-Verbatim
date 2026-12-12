"""Scoring one answer against what HotpotQA says it should have been.

Four numbers, and they are not equally interesting.

Quote fidelity and attribution validity should both come out at 100%, because the
grammar makes anything else unsamplable. I report them anyway. A guarantee nobody
checks is just a claim, and if either ever drops below 100 it means the grammar
didn't load and the whole result is void.

Citation F1 is the real number. It asks whether the sentences the model chose are
the ones `supporting_facts` says support the answer, and the grammar has nothing
to say about that. I expect it to be mediocre and I'd rather publish a mediocre
number than a guaranteed one.

Answer EM and F1 are the standard HotpotQA metrics, included so there's something
comparable to the literature.
"""

import re
import string
from collections import Counter

ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize(text):
    """Lowercase, strip punctuation and articles, collapse whitespace.

    This is HotpotQA's own normalization, which is SQuAD's. Worth matching
    exactly, because "the Millennium Falcon" and "Millennium Falcon" scoring
    differently would make my numbers incomparable to everyone else's.
    """
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(predicted, gold):
    return float(normalize(predicted) == normalize(gold))


def token_f1(predicted, gold):
    pred_tokens = normalize(predicted).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)

    shared = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(shared.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def locate(quote, source_id, sources):
    """Which sentence index this quote is, inside the source it claims.

    Returns None when the quote isn't in that source, which under a working
    grammar cannot happen, so None is the signal that something is wrong rather
    than an ordinary outcome.
    """
    for candidate_id, sentences in sources:
        if candidate_id == source_id:
            for index, sentence in enumerate(sentences):
                if sentence == quote:
                    return index
    return None


def cited_facts(quotes, sources, titles):
    """Turn (source id, quote) into the (title, index) pairs HotpotQA scores."""
    found = set()
    for source_id, quote in quotes:
        index = locate(quote, source_id, sources)
        if index is not None and source_id in titles:
            found.add((titles[source_id], index))
    return found


def prf(predicted, gold):
    if not predicted and not gold:
        return 1.0, 1.0, 1.0
    if not predicted or not gold:
        return 0.0, 0.0, 0.0
    hit = len(predicted & gold)
    precision = hit / len(predicted)
    recall = hit / len(gold)
    f1 = 0.0 if hit == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def verbatim(quotes, sources):
    """Fraction of quotes that really are sentences of the source they claim."""
    if not quotes:
        return 1.0
    allowed = {(i, s) for i, sentences in sources for s in sentences}
    return sum(1 for q in quotes if q in allowed) / len(quotes)


def score(item, parsed):
    """Everything measurable about one answer."""
    quotes = parsed["quotes"]
    predicted = cited_facts(quotes, item["sources"], item["titles"])
    precision, recall, f1 = prf(predicted, item["gold"])
    return {
        "id": item["id"],
        "abstained": parsed["abstained"],
        "answer_em": exact_match(parsed["answer"], item["answer"]),
        "answer_f1": token_f1(parsed["answer"], item["answer"]),
        "citation_precision": precision,
        "citation_recall": recall,
        "citation_f1": f1,
        "quote_fidelity": verbatim(quotes, item["sources"]),
        "n_quotes": len(quotes),
    }


NUMERIC = (
    "answer_em",
    "answer_f1",
    "citation_precision",
    "citation_recall",
    "citation_f1",
    "quote_fidelity",
    "n_quotes",
)


def aggregate(scores):
    if not scores:
        return {}
    out = {key: sum(s[key] for s in scores) / len(scores) for key in NUMERIC}
    out["abstention_rate"] = sum(1 for s in scores if s["abstained"]) / len(scores)
    out["n"] = len(scores)
    return out


def report(summary):
    """One block of text for the writeup, in a fixed order."""
    if not summary:
        return "no results"
    lines = [f"n = {summary['n']}"]
    for key in NUMERIC:
        value = summary[key]
        lines.append(
            f"  {key:<20} {value:.3f}"
            if key != "n_quotes"
            else f"  {key:<20} {value:.2f}"
        )
    lines.append(f"  {'abstention_rate':<20} {summary['abstention_rate']:.3f}")
    return "\n".join(lines)


def nearest_sentence(quote, sources, floor=0.6):
    """The source sentence a quote most resembles, if any is close enough.

    This is the post hoc repair arm. FullCite reports that snapping a nearly
    right quote back onto the real sentence beats constraining the sampler, so
    it needs measuring rather than assuming. Token F1 is the similarity, which
    is crude next to a proper alignment but is the same scorer used everywhere
    else here and has no extra dependency.
    """
    best, best_score = None, floor
    for source_id, sentences in sources:
        for index, sentence in enumerate(sentences):
            score = token_f1(quote, sentence)
            if score > best_score:
                best, best_score = (source_id, index, sentence), score
    return best


def repair(quotes, sources, floor=0.6):
    """Snap each quote onto the real sentence it was reaching for.

    Returns the repaired quotes and how many were already exact. A quote with
    nothing close enough is dropped, because inventing an attribution for it
    would be the failure this project is about.
    """
    repaired, exact = [], 0
    allowed = {(i, s) for i, sentences in sources for s in sentences}
    for source_id, quote in quotes:
        if (source_id, quote) in allowed:
            repaired.append((source_id, quote))
            exact += 1
            continue
        found = nearest_sentence(quote, sources, floor=floor)
        if found is not None:
            repaired.append((found[0], found[2]))
    return repaired, exact
