"""Tests for the per-request grammar builder.

Nothing in here talks to llama.cpp. What can be checked locally is whether the
grammar is well formed, whether it says what I think it says, and whether the
escaping survives the kind of punctuation Wikipedia is full of. Whether the
sampler actually honors it is a question for the GPU, and there's a separate
script for that.

The repetition bound has its own test because the unbounded version is what my
first probe shipped, and it produced the same sentence fourteen times.
"""

import re

import pytest

from src import grammar

SOURCES = [
    (1, ["Scott Derrickson is an American director.", "He lives in Los Angeles."]),
    (2, ["Edward Davis Wood Jr. was an American filmmaker."]),
]


def rules(text):
    """Rule name to right hand side, for the rules the builder emitted."""
    found = {}
    for line in text.splitlines():
        if "::=" in line:
            name, body = line.split("::=", 1)
            found[name.strip()] = body.strip()
    return found


# --- shape -------------------------------------------------------------------


def test_every_rule_referenced_is_defined():
    # A typo in a rule name doesn't fail here, it makes llama-server refuse to
    # start, and the error doesn't say which rule. Same check I ended up adding
    # in assignment 9, for the same reason.
    text = grammar.build(SOURCES)
    defined = set(rules(text))
    body = " ".join(rules(text).values())
    body = re.sub(r'"(?:[^"\\]|\\.)*"', " ", body)
    body = re.sub(r"\[\^?(?:[^\]\\]|\\.)*\]", " ", body)
    used = set(re.findall(r"[a-z][a-z0-9_]*", body))
    assert used - defined == set()


def test_each_source_gets_its_own_quote_rule():
    found = rules(grammar.build(SOURCES))
    assert "c1" in found and "c2" in found
    assert "q1" in found and "q2" in found
    assert found["claim"] == "c1 | c2"


def test_a_quote_rule_only_offers_its_own_sources_sentences():
    # This is the attribution guarantee. If q1 ever listed a sentence belonging
    # to source 2, the model could put the right words under the wrong number
    # and the grammar would be fine with it.
    found = rules(grammar.build(SOURCES))
    assert "Scott Derrickson" in found["q1"]
    assert "Edward Davis Wood" not in found["q1"]
    assert "Edward Davis Wood" in found["q2"]
    assert "Scott Derrickson" not in found["q2"]


def test_the_claim_count_is_bounded():
    # The bug from the first probe. `claim+` is legal and loops forever, because
    # repeating a sentence is still perfectly grammatical.
    text = grammar.build(SOURCES, max_claims=4)
    assert "claim{1,4}" in text
    assert "claim+" not in text


def test_the_answer_text_cannot_open_a_tag():
    # The prose half has to stay prose. If it could emit a `<` the model could
    # write its own quote element and sidestep the source binding completely.
    alphabet = rules(grammar.build(SOURCES))["word"]
    for forbidden in '<>&"':
        assert forbidden not in alphabet


def test_the_answer_alphabet_is_an_allowlist_and_not_a_negation():
    # The probe caught this. `[^<>&"\n\r]` permits every character that isn't one
    # of those five, including every other script, and the model wandered out of
    # English and emitted a Chinese word mid-sentence. An allowlist can't.
    alphabet = rules(grammar.build(SOURCES))["word"]
    assert alphabet.startswith("[") and not alphabet.startswith("[^")


def test_the_answer_is_bounded_in_words_so_it_cannot_stop_mid_word():
    # The other half of the same finding, and the same mistake I made with a
    # character cap in assignment 9. A word bound can only land on a space.
    found = rules(grammar.build(SOURCES, answer_words=10))
    assert found["text"] == 'word (" " word){0,9}'


# --- escaping ----------------------------------------------------------------


@pytest.mark.parametrize(
    "sentence",
    [
        'He said "hello" and left.',
        "A backslash \\ in the middle.",
        'Both \\ and " together.',
        "Tabs\tand\nnewlines.",
    ],
)
def test_punctuation_survives_escaping(sentence):
    text = grammar.build([(1, [sentence])])
    quoted = rules(text)["q1"]
    assert quoted.startswith('"') and quoted.endswith('"')
    # The literal has to be balanced, which means every quote inside it escaped.
    inner = quoted[1:-1]
    assert not re.search(r'(?<!\\)"', inner)


def test_escaping_a_backslash_does_not_double_escape_the_quotes():
    # Order of operations. Escaping quotes before backslashes turns \" into
    # \\" and the grammar stops matching the sentence it was built from.
    assert grammar.escape('a \\ and a "') == 'a \\\\ and a \\"'


def test_newlines_become_spaces_rather_than_breaking_the_rule():
    assert "\n" not in grammar.escape("one\ntwo")


# --- the inputs --------------------------------------------------------------


def test_a_source_with_no_sentences_is_dropped():
    # An empty alternation is a syntax error, and llama-server fails at startup
    # without naming the rule, so this is cheaper to handle here.
    text = grammar.build([(1, []), (2, ["Something real."])])
    found = rules(text)
    assert "q1" not in found
    assert found["claim"] == "c2"


def test_no_usable_sources_is_an_error_and_not_a_broken_grammar():
    with pytest.raises(ValueError, match="nothing to quote"):
        grammar.build([(1, []), (2, [])])


def test_split_sentences_handles_the_usual_terminators():
    out = grammar.split_sentences("One. Two! Three?  Four.")
    assert out == ["One.", "Two!", "Three?", "Four."]


def test_split_sentences_drops_empties():
    assert grammar.split_sentences("   ") == []


def test_sources_from_hotpot_numbers_passages_and_keeps_their_titles():
    context = {
        "title": ["Scott Derrickson", "Ed Wood"],
        "sentences": [["He is a director.", "He lives in LA."], ["He made films."]],
    }
    sources, titles = grammar.sources_from_hotpot(context)
    assert sources == [
        (1, ["He is a director.", "He lives in LA."]),
        (2, ["He made films."]),
    ]
    assert titles == {1: "Scott Derrickson", 2: "Ed Wood"}


def test_sources_from_hotpot_can_be_limited():
    context = {"title": ["A", "B", "C"], "sentences": [["a."], ["b."], ["c."]]}
    sources, titles = grammar.sources_from_hotpot(context, limit=2)
    assert len(sources) == 2
    assert set(titles) == {1, 2}


# --- abstention ---------------------------------------------------------------


def test_abstention_is_off_by_default():
    assert "abstention" not in grammar.build(SOURCES)


def test_abstention_adds_a_path_with_no_quotes_in_it():
    # The honest version of the guarantee. A grammar that always requires a
    # citation also makes "the sources don't say" unreachable, so this is the
    # arm that lets the model get out, and the point is to measure the gap.
    found = rules(grammar.build(SOURCES, allow_abstain=True))
    assert found["root"] == "grounded | abstention"
    assert "quote" not in found["abstention"]


# --- reading the output back --------------------------------------------------


def test_parse_pulls_out_the_answer_and_its_quotes():
    out = (
        "<answer>Both were American.</answer>\n"
        '<quote src="1">Scott Derrickson is an American director.</quote>\n'
        '<quote src="2">Edward Davis Wood Jr. was an American filmmaker.</quote>\n'
    )
    parsed = grammar.parse(out)
    assert parsed["answer"] == "Both were American."
    assert parsed["quotes"] == [
        (1, "Scott Derrickson is an American director."),
        (2, "Edward Davis Wood Jr. was an American filmmaker."),
    ]
    assert not parsed["abstained"]


def test_parse_recognizes_an_abstention():
    out = f"<answer>{grammar.ABSTENTION}</answer>\n"
    parsed = grammar.parse(out)
    assert parsed["abstained"]
    assert parsed["quotes"] == []


def test_parse_returns_empties_rather_than_raising_on_junk():
    parsed = grammar.parse("this is not the format at all")
    assert parsed == {"answer": "", "quotes": [], "abstained": False}


def test_a_word_cannot_swallow_the_whole_answer():
    # The second probe caught this one. My first allowlist had commas and periods
    # inside the word class and the class was unbounded, so one "word" could be
    # `sixteenbooks,televisionwriter,filmdirector,and...` and no space was ever
    # required. The answer came back as one run-on string with the spaces gone.
    alphabet = rules(grammar.build(SOURCES))["word"]
    body = alphabet.split("]", 1)[1]
    for mid_word in [",", ";", ":"]:
        assert mid_word not in body.split("{")[0]
    assert "+" not in alphabet


def test_every_word_is_length_bounded():
    # Bounded so a single word can't run forever even where punctuation can't.
    alphabet = rules(grammar.build(SOURCES))["word"]
    assert "{0,23}" in alphabet
