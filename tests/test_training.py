"""Tests for the training data.

The one that matters most is that every target is something the grammar can
actually emit. Training the model toward an output the sampler will then forbid
is worse than not training at all, and it fails silently: the loss goes down,
the eval comes back flat, and nothing tells you why.
"""

from src import grammar, training

ROW = {
    "id": "x1",
    "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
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


# --- the target --------------------------------------------------------------


def test_the_target_cites_exactly_the_supporting_facts():
    # The whole point of the fine tune. The cap sweep showed the model spending
    # its entire claim budget every time, and the grammar can only say "at most
    # six", never "exactly the two that matter".
    from src import dataset

    item = dataset.example(ROW)
    text = training.target(item)
    parsed = grammar.parse(text)
    assert parsed["answer"] == "yes"
    assert len(parsed["quotes"]) == 2
    assert (1, "Scott Derrickson is an American director.") in parsed["quotes"]
    assert (2, "Edward Davis Wood Jr. was an American filmmaker.") in parsed["quotes"]


def test_the_target_does_not_cite_the_distractor_sentence():
    from src import dataset

    text = training.target(dataset.example(ROW))
    assert "He lives in Los Angeles." not in text


def test_the_target_is_something_the_grammar_could_emit():
    from src import dataset

    item = dataset.example(ROW)
    assert training.usable(item, training.target(item))


def test_a_target_quoting_something_absent_is_rejected():
    from src import dataset

    item = dataset.example(ROW)
    forged = '<answer>yes</answer>\n<quote src="1">Not in the sources.</quote>\n'
    assert not training.usable(item, forged)


def test_a_target_with_no_quotes_is_rejected():
    from src import dataset

    item = dataset.example(ROW)
    assert not training.usable(item, "<answer>yes</answer>\n")


# --- answers the grammar cannot spell ----------------------------------------


def test_a_plain_answer_is_representable():
    assert training.representable("yes")
    assert training.representable("Adriana Trigiani")
    assert training.representable("Saint-Exupery")
    assert training.representable("1941.")


def test_an_answer_with_characters_outside_the_alphabet_is_not():
    # These are real HotpotQA answers. Training on them would teach the model a
    # string the sampler is going to refuse.
    assert not training.representable("Camille Saint-Saëns")
    assert not training.representable("$5 million")
    assert not training.representable("Beyoncé")


def test_an_empty_answer_is_not_representable():
    assert not training.representable("")
    assert not training.representable("   ")


def test_a_single_very_long_token_is_not_representable():
    assert not training.representable("a" * 40)


def test_representable_tracks_the_grammars_own_alphabet():
    # If the word rule ever widens, this is what notices that the filter is
    # still rejecting rows the sampler would now accept.
    assert grammar.WORD_START in "a-zA-Z0-9"
    for char in "'-":
        assert char in grammar.WORD_BODY
    assert training.representable("it's")
    assert training.representable("well-known")


# --- building the set --------------------------------------------------------


def test_build_rows_keeps_a_good_row_and_pairs_prompt_with_target():
    rows, dropped = training.build_rows([ROW])
    assert len(rows) == 1
    assert dropped == {"answer": 0, "target": 0, "too_long": 0}
    assert ROW["question"] in rows[0]["prompt"]
    assert "<quote src=" in rows[0]["target"]


def test_build_rows_drops_an_unrepresentable_answer_and_counts_it():
    bad = {**ROW, "answer": "Camille Saint-Saëns"}
    rows, dropped = training.build_rows([bad])
    assert rows == []
    assert dropped["answer"] == 1


def test_build_rows_drops_a_row_whose_gold_points_at_a_missing_passage():
    # HotpotQA's supporting_facts occasionally name a title that isn't in the
    # ten paragraphs, which leaves a target with no quotes in it.
    orphan = {
        **ROW,
        "supporting_facts": {"title": ["Some Other Article"], "sent_id": [0]},
    }
    rows, dropped = training.build_rows([orphan])
    assert rows == []
    assert dropped["target"] == 1


def test_build_rows_respects_a_row_limit():
    rows, _ = training.build_rows([ROW] * 10, max_rows=3)
    assert len(rows) == 3


def test_as_chat_puts_the_prompt_in_the_user_turn():
    rows, _ = training.build_rows([ROW])
    chat = training.as_chat(rows[0])
    assert [m["role"] for m in chat] == ["user", "assistant"]
    assert chat[1]["content"] == rows[0]["target"]


def test_the_sequence_length_fits_ten_paragraphs():
    # Assignment 6 used 1024, which was right for one trick question and is not
    # right for ten Wikipedia paragraphs plus a grammar's worth of output.
    assert training.MAX_SEQ_LENGTH >= 4096


def test_a_target_with_more_quotes_than_the_cap_is_rejected():
    # Real HotpotQA questions have up to seven supporting facts and the cap is
    # six, so these targets teach an output the sampler will refuse. The loss
    # still goes down, which is what makes it worth a test.
    from src import dataset

    item = dataset.example(ROW)
    many = "<answer>yes</answer>\n" + (
        '<quote src="1">Scott Derrickson is an American director.</quote>\n' * 7
    )
    assert not training.usable(item, many, max_claims=6)
    assert training.usable(item, many, max_claims=7)


def test_a_row_too_long_for_the_sequence_is_dropped_not_truncated():
    # Truncation cuts the end off the target, which is exactly where the quotes
    # live, so a truncated row teaches an answer with no citations.
    rows, dropped = training.build_rows([ROW], max_seq_length=10)
    assert rows == []
    assert dropped["too_long"] == 1
