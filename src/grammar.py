"""Builds a GBNF grammar out of whatever retrieval just returned.

This is the part of the project that does the actual work. Assignment 9 loaded one
grammar file at startup and every request decoded under the same rules. Here the
grammar is different for every question, because it's built from that question's
retrieved passages, and each source gets its own rule whose only alternatives are
that source's sentences spelled out literally.

Two things fall out of that and neither needs checking afterwards. A quote is always
a real sentence from a real retrieved passage, and it's always attributed to the
passage it came from. There is no token sequence that produces anything else.

What it does not do is make the model pick a *useful* sentence, and the first thing
I learned writing this is that it will happily pick the same one forever. My first
version used `claim+` with no upper bound and got the same sentence fourteen times,
because once you're in a loop every continuation is still perfectly grammatical. A
grammar will guarantee you a well formed infinite loop if you let it.
"""

import re

# Six is enough for a multi-hop answer and low enough that the repetition loop
# terminates. This is a bound on how many quotes, not how good they are.
MAX_CLAIMS = 6

# The prose part of the answer, bounded in words and not characters.
#
# My first version was `[^<>&"\n\r]{1,400}` and the probe caught two things wrong
# with it. A negated class allows every character that isn't one of those five, so
# the model wandered out of English and emitted a Chinese word mid-sentence. And a
# character cap cuts wherever it lands, so one answer ended partway through a word,
# which is the same mistake I made with a text cap in assignment 9 and got told
# about. Counting words fixes both: the alphabet is an allowlist, and the bound can
# only fall on a space.
ANSWER_WORDS = 40

ABSTENTION = "The retrieved sources do not answer this question."

# A word is alphanumeric, may carry an internal hyphen or apostrophe, and may end
# with one piece of punctuation. Punctuation can't sit in the middle, which is
# what stops a "word" from swallowing the whole answer and deleting the spaces.
# These live as constants because the training targets have to be checked against
# them: teaching the model an answer the sampler can't emit would be worse than
# not training at all.
WORD_START = "a-zA-Z0-9"
WORD_BODY = "a-zA-Z0-9'-"
WORD_END = ".,;:?!"
MAX_WORD_BODY = 23


def word_rule():
    return f"word ::= [{WORD_START}] [{WORD_BODY}]{{0,{MAX_WORD_BODY}}} [{WORD_END}]?"


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def escape(text):
    """Turn a sentence into something that can sit inside a GBNF string literal.

    Order matters. Backslashes first, or the escapes added for quotes get escaped
    a second time and the grammar stops matching the sentence it came from.
    """
    out = text.replace("\\", "\\\\").replace('"', '\\"')
    return out.replace("\n", " ").replace("\r", " ").replace("\t", " ")


def split_sentences(passage):
    """Split a passage on sentence boundaries, dropping anything empty.

    Deliberately simple. HotpotQA already ships its contexts pre-split, so this is
    only here for corpora that don't, and a smarter splitter would mean the quote
    offsets no longer line up with the dataset's own sentence indices.
    """
    return [s.strip() for s in _SENTENCE_END.split(passage.strip()) if s.strip()]


def source_rules(sources):
    """One rule per source, binding its quotes to its own id."""
    lines = []
    for source_id, sentences in sources:
        alternatives = " | ".join(f'"{escape(s)}"' for s in sentences)
        lines.append(
            f'c{source_id} ::= "<quote src=\\"{source_id}\\">" '
            f'q{source_id} "</quote>\\n"'
        )
        lines.append(f"q{source_id} ::= {alternatives}")
    return lines


def build(
    sources, max_claims=MAX_CLAIMS, allow_abstain=False, answer_words=ANSWER_WORDS
):
    """The grammar for one request.

    `sources` is a sequence of (id, [sentences]). A source with no sentences is
    dropped, because an empty alternation is a syntax error and llama-server
    refuses to start rather than telling you which rule is wrong.

    `allow_abstain` adds a path that produces no quotes at all. It's off by
    default because the whole point is that every claim is grounded, but a
    grammar that requires a citation also makes "I don't know" unreachable, and
    that's the thing I want to be able to measure rather than assume.
    """
    usable = [(i, list(s)) for i, s in sources if s]
    if not usable:
        raise ValueError("no sources with sentences, so there is nothing to quote")

    claim_names = " | ".join(f"c{i}" for i, _ in usable)
    grounded = '"<answer>" text "</answer>\\n" claim{1,' + str(max_claims) + "}"

    lines = []
    if allow_abstain:
        lines.append("root ::= grounded | abstention")
        lines.append(f'abstention ::= "<answer>{escape(ABSTENTION)}</answer>\\n"')
        lines.append(f"grounded ::= {grounded}")
    else:
        lines.append(f"root ::= {grounded}")

    lines.append(f"claim ::= {claim_names}")
    lines.extend(source_rules(usable))
    lines.append(f'text ::= word (" " word){{0,{max(answer_words - 1, 0)}}}')
    lines.append(word_rule())
    return "\n".join(lines) + "\n"


def sources_from_hotpot(context, limit=None):
    """HotpotQA hands over context as parallel title and sentence lists.

    Returns (sources, titles) where sources is what `build` wants and titles maps
    a source id back to its Wikipedia title, which is how `supporting_facts`
    names the passages it expects to be cited.
    """
    titles = context["title"] if isinstance(context, dict) else [t for t, _ in context]
    sentence_lists = (
        context["sentences"] if isinstance(context, dict) else [s for _, s in context]
    )
    pairs = list(zip(titles, sentence_lists, strict=True))
    if limit is not None:
        pairs = pairs[:limit]

    sources, back = [], {}
    for index, (title, sentences) in enumerate(pairs, start=1):
        cleaned = [s.strip() for s in sentences if s.strip()]
        if cleaned:
            sources.append((index, cleaned))
            back[index] = title
    return sources, back


def parse(output):
    """Pull the answer and the (source_id, quote) pairs back out of a response.

    The grammar means this can't really fail on well formed output, so the regex
    is deliberately loose: if it ever sees something the grammar shouldn't have
    allowed, I want that visible in the parse rather than silently dropped.
    """
    answer = re.search(r"<answer>(.*?)</answer>", output, re.DOTALL)
    quotes = [
        (int(src), text)
        for src, text in re.findall(
            r'<quote src="(\d+)">(.*?)</quote>', output, re.DOTALL
        )
    ]
    return {
        "answer": answer.group(1).strip() if answer else "",
        "quotes": quotes,
        "abstained": bool(answer) and answer.group(1).strip() == ABSTENTION,
    }
