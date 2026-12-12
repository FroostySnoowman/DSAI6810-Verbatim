"""Tests for the scoring, which is the part that decides what the project found.

These matter more than they look. If the citation scorer is wrong I don't get an
error, I get a number, and I publish it. So most of what's here is checking that
a wrong answer actually scores zero, because a metric that can't fail is the same
bug I shipped in assignment 10 when every candidate tied and the search quietly
stopped searching.
"""

import pytest

from src import dataset, evaluate

SOURCES = [
    (1, ["Scott Derrickson is an American director.", "He lives in Los Angeles."]),
    (2, ["Edward Davis Wood Jr. was an American filmmaker."]),
]
TITLES = {1: "Scott Derrickson", 2: "Ed Wood"}
ITEM = {
    "id": "x1",
    "question": "Were they the same nationality?",
    "answer": "yes",
    "sources": SOURCES,
    "titles": TITLES,
    "gold": {("Scott Derrickson", 0), ("Ed Wood", 0)},
}


def parsed(answer="yes", quotes=(), abstained=False):
    return {"answer": answer, "quotes": list(quotes), "abstained": abstained}


# --- answer scoring ----------------------------------------------------------


@pytest.mark.parametrize(
    "predicted, gold, expected",
    [
        ("yes", "yes", 1.0),
        ("Yes.", "yes", 1.0),
        ("The Millennium Falcon", "Millennium Falcon", 1.0),
        ("no", "yes", 0.0),
    ],
)
def test_exact_match_normalizes_the_way_hotpotqa_does(predicted, gold, expected):
    # Articles, case and punctuation all stripped. If I diverge from their
    # normalization my numbers stop being comparable to anybody else's.
    assert evaluate.exact_match(predicted, gold) == expected


def test_token_f1_gives_partial_credit():
    # Precision 2/4, recall 2/2, so 0.667. I wrote 0.8 the first time and the
    # test caught me rather than the code.
    assert evaluate.token_f1(
        "Adriana Trigiani wrote it", "Adriana Trigiani"
    ) == pytest.approx(2 / 3)


def test_both_empty_counts_as_agreement():
    # Line 85's case. Nothing cited and nothing expected is a match, not a miss,
    # which matters once abstention is on and the right move is to cite nothing.
    assert evaluate.prf(set(), set()) == (1.0, 1.0, 1.0)


def test_token_f1_is_zero_when_nothing_overlaps():
    assert evaluate.token_f1("completely different", "Adriana Trigiani") == 0.0


def test_an_empty_answer_scores_zero_rather_than_crashing():
    assert evaluate.token_f1("", "yes") == 0.0
    assert evaluate.exact_match("", "yes") == 0.0


# --- citation scoring --------------------------------------------------------


def test_citing_exactly_the_supporting_facts_scores_one():
    quotes = [
        (1, "Scott Derrickson is an American director."),
        (2, "Edward Davis Wood Jr. was an American filmmaker."),
    ]
    result = evaluate.score(ITEM, parsed(quotes=quotes))
    assert result["citation_f1"] == 1.0
    assert result["citation_precision"] == 1.0
    assert result["citation_recall"] == 1.0


def test_citing_a_real_but_wrong_sentence_scores_zero():
    # The failure the grammar cannot prevent, and the whole reason this metric
    # exists. The quote is verbatim and correctly attributed and still useless.
    quotes = [(1, "He lives in Los Angeles.")]
    result = evaluate.score(ITEM, parsed(quotes=quotes))
    assert result["quote_fidelity"] == 1.0
    assert result["citation_f1"] == 0.0


def test_citing_half_the_sources_costs_recall_and_not_precision():
    quotes = [(1, "Scott Derrickson is an American director.")]
    result = evaluate.score(ITEM, parsed(quotes=quotes))
    assert result["citation_precision"] == 1.0
    assert result["citation_recall"] == 0.5


def test_padding_with_extra_citations_costs_precision():
    quotes = [
        (1, "Scott Derrickson is an American director."),
        (2, "Edward Davis Wood Jr. was an American filmmaker."),
        (1, "He lives in Los Angeles."),
    ]
    result = evaluate.score(ITEM, parsed(quotes=quotes))
    assert result["citation_recall"] == 1.0
    assert result["citation_precision"] == pytest.approx(2 / 3)


def test_the_same_quote_twice_is_not_counted_twice():
    # The repetition failure mode from the first probe. If duplicates inflated
    # recall, looping would look like a good strategy.
    quotes = [(1, "Scott Derrickson is an American director.")] * 5
    result = evaluate.score(ITEM, parsed(quotes=quotes))
    assert result["citation_recall"] == 0.5


def test_citing_nothing_scores_zero_against_a_nonempty_gold():
    assert evaluate.prf(set(), {("A", 0)}) == (0.0, 0.0, 0.0)


# --- the guarantees ----------------------------------------------------------


def test_quote_fidelity_is_one_when_every_quote_is_real():
    quotes = [(1, "He lives in Los Angeles.")]
    assert evaluate.verbatim(quotes, SOURCES) == 1.0


def test_quote_fidelity_catches_a_fabricated_quote():
    # Unreachable under a working grammar, which is exactly why it's measured.
    # If this ever drops below 1.0 the grammar didn't load and the run is void.
    quotes = [(1, "A sentence that is nowhere in the sources.")]
    assert evaluate.verbatim(quotes, SOURCES) == 0.0


def test_quote_fidelity_catches_the_right_words_under_the_wrong_number():
    # Source 2's sentence attributed to source 1. Also unsamplable, also checked.
    quotes = [(1, "Edward Davis Wood Jr. was an American filmmaker.")]
    assert evaluate.verbatim(quotes, SOURCES) == 0.0


def test_a_misattributed_quote_earns_no_citation_credit():
    quotes = [(2, "Scott Derrickson is an American director.")]
    result = evaluate.score(ITEM, parsed(quotes=quotes))
    assert result["citation_f1"] == 0.0


def test_locate_returns_none_for_a_quote_that_is_not_there():
    assert evaluate.locate("not a real sentence", 1, SOURCES) is None


# --- aggregation -------------------------------------------------------------


def test_aggregate_averages_each_metric():
    scores = [
        evaluate.score(
            ITEM, parsed(quotes=[(1, "Scott Derrickson is an American director.")])
        ),
        evaluate.score(ITEM, parsed(answer="no", quotes=[])),
    ]
    summary = evaluate.aggregate(scores)
    assert summary["n"] == 2
    assert summary["answer_em"] == 0.5
    assert summary["citation_recall"] == 0.25


def test_aggregate_tracks_how_often_it_refused_to_answer():
    scores = [
        evaluate.score(ITEM, parsed(abstained=True)),
        evaluate.score(ITEM, parsed(abstained=False)),
    ]
    assert evaluate.aggregate(scores)["abstention_rate"] == 0.5


def test_aggregate_of_nothing_is_empty_rather_than_a_divide_by_zero():
    assert evaluate.aggregate([]) == {}
    assert evaluate.report({}) == "no results"


def test_report_names_every_metric_it_prints():
    summary = evaluate.aggregate([evaluate.score(ITEM, parsed())])
    text = evaluate.report(summary)
    for key in evaluate.NUMERIC:
        assert key in text
    assert "abstention_rate" in text


# --- the dataset side --------------------------------------------------------


ROW = {
    "id": "x1",
    "question": "Were they the same nationality?",
    "answer": "yes",
    "context": {
        "title": ["Scott Derrickson", "Ed Wood"],
        "sentences": [
            ["Scott Derrickson is an American director.", "He lives in Los Angeles."],
            ["Edward Davis Wood Jr. was an American filmmaker."],
        ],
    },
    "supporting_facts": {"title": ["Scott Derrickson", "Ed Wood"], "sent_id": [0, 0]},
}


def test_an_example_carries_its_sources_and_its_answer_key():
    item = dataset.example(ROW)
    assert item["sources"] == SOURCES
    assert item["titles"] == TITLES
    assert item["gold"] == {("Scott Derrickson", 0), ("Ed Wood", 0)}


def test_load_rows_is_deterministic_for_a_seed():
    rows = [{"id": str(i)} for i in range(50)]
    first = dataset.load_rows(n=5, seed=7, loader=lambda *a, **k: rows)
    second = dataset.load_rows(n=5, seed=7, loader=lambda *a, **k: rows)
    assert first == second
    assert len(first) == 5


def test_a_different_seed_picks_a_different_sample():
    rows = [{"id": str(i)} for i in range(50)]
    a = dataset.load_rows(n=5, seed=1, loader=lambda *x, **k: rows)
    b = dataset.load_rows(n=5, seed=2, loader=lambda *x, **k: rows)
    assert a != b


def test_the_prompt_lists_every_source_with_its_number():
    text = dataset.prompt(dataset.example(ROW))
    assert "[1] Scott Derrickson:" in text
    assert "[2] Ed Wood:" in text
    assert ROW["question"] in text


def test_the_prompt_asks_for_a_short_answer():
    # The first probe had the model reciting the whole passage into the answer
    # field. The grammar can't fix that, so the prompt has to try.
    text = dataset.prompt(dataset.example(ROW))
    assert "shortest answer" in text
    assert "Do not repeat the sources" in text


def test_the_eval_runners_claim_cap_matches_the_grammars():
    # gpu/eval_app.py can't import src at module scope, because src only exists
    # inside the Modal image, so the default is written out twice. If they drift
    # the sweep silently reports the wrong cap.
    import pathlib
    import re

    from src import grammar

    source = pathlib.Path("gpu/eval_app.py").read_text(encoding="utf-8")
    found = re.search(r"^DEFAULT_CLAIMS = (\d+)", source, re.MULTILINE)
    assert found, "eval_app should state its default claim cap"
    assert int(found.group(1)) == grammar.MAX_CLAIMS


def test_load_rows_copes_with_numbers_arriving_as_strings():
    # Modal passes CLI arguments through as strings, which took down the first
    # sweep when `n` came in as "20" and got used as a slice index.
    rows = [{"id": str(i)} for i in range(50)]
    out = dataset.load_rows(n="5", seed="7", loader=lambda *a, **k: rows)
    assert len(out) == 5


# --- the post hoc repair arm --------------------------------------------------


def test_an_exact_quote_is_left_alone_and_counted_as_exact():
    quotes = [(1, "Scott Derrickson is an American director.")]
    repaired, exact = evaluate.repair(quotes, SOURCES)
    assert repaired == quotes
    assert exact == 1


def test_a_nearly_right_quote_is_snapped_back_onto_the_real_sentence():
    # The case FullCite says matters: constrained decoding is unnecessary if a
    # few tokens off can just be repaired afterwards.
    quotes = [(1, "Scott Derrickson is an american director")]
    repaired, exact = evaluate.repair(quotes, SOURCES)
    assert repaired == [(1, "Scott Derrickson is an American director.")]
    assert exact == 0


def test_repair_fixes_the_source_number_too():
    # A quote attributed to the wrong source gets moved to the right one, which
    # the grammar would have prevented outright.
    quotes = [(2, "Scott Derrickson is an American director.")]
    repaired, _ = evaluate.repair(quotes, SOURCES)
    assert repaired == [(1, "Scott Derrickson is an American director.")]


def test_a_quote_with_nothing_close_is_dropped_not_guessed():
    quotes = [(1, "Completely unrelated invented text about penguins.")]
    repaired, exact = evaluate.repair(quotes, SOURCES)
    assert repaired == []
    assert exact == 0


def test_nearest_sentence_returns_none_below_the_floor():
    assert evaluate.nearest_sentence("penguins in antarctica", SOURCES) is None


def test_repair_cannot_rescue_a_wholly_fabricated_citation():
    # The thing being measured. If repair could fix anything, the grammar would
    # have no job, and a test that can't fail would hide that.
    quotes = [(1, "The Millennium Falcon made the Kessel Run.")]
    assert evaluate.repair(quotes, SOURCES)[0] == []


def test_the_prompt_only_spells_out_the_format_for_the_unconstrained_arm():
    # With the grammar on, the sampler enforces the shape and repeating it in
    # the prompt would make the two arms differ by more than the one variable.
    item = dataset.example(ROW)
    constrained = dataset.prompt(item)
    unconstrained = dataset.prompt(item, spell_out_format=True)
    assert "<quote src=" not in constrained
    assert "<quote src=" in unconstrained
    assert "word for word" in unconstrained
