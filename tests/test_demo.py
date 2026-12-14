"""Tests for the demo logic, with no browser and no GPU in sight.

The gradio layer is a few lines at the bottom of the file and isn't mine to
test. What is mine is the bit that decides what appears on screen, and the one
thing worth guarding hardest is that the two switches really do switch: a demo
where the model picker quietly hits the same server would look identical and
say nothing.
"""

import pytest

from src import dataset, demo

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
ITEM = dataset.example(ROW)
GOOD = (
    "<answer>yes</answer>\n"
    '<quote src="1">Scott Derrickson is an American director.</quote>\n'
)


def faker(reply=GOOD, log=None):
    def ask(url, prompt, gbnf, key, timeout=300):
        if log is not None:
            log.append({"url": url, "gbnf": gbnf, "prompt": prompt})
        return reply

    return ask


def test_the_model_switch_reaches_two_different_servers():
    log = []
    demo.answer_question(ITEM, demo.TUNED, 4, False, faker(log=log), "k")
    demo.answer_question(ITEM, demo.BASE, 4, False, faker(log=log), "k")
    assert log[0]["url"] != log[1]["url"]
    assert len({demo.MODELS[demo.TUNED], demo.MODELS[demo.BASE]}) == 2


def test_the_cap_slider_actually_changes_the_grammar():
    log = []
    demo.answer_question(ITEM, demo.TUNED, 2, False, faker(log=log), "k")
    demo.answer_question(ITEM, demo.TUNED, 7, False, faker(log=log), "k")
    assert "claim{1,2}" in log[0]["gbnf"]
    assert "claim{1,7}" in log[1]["gbnf"]


def test_hiding_the_answer_removes_the_supporting_passages():
    stripped = demo.strip_gold(ITEM)
    titles = {stripped["titles"][i] for i, _ in stripped["sources"]}
    assert "Scott Derrickson" not in titles
    assert "Ed Wood" not in titles


def test_hiding_the_answer_opens_the_abstention_path():
    # Without a quote free path the model would be forced to cite something
    # irrelevant, which is the experiment, but the demo should at least let it
    # out so a viewer can see that it still doesn't take the exit.
    #
    # Needs a distractor to survive the strip. Real HotpotQA rows have eight of
    # them; the two paragraph fixture above is all gold, so hiding the answer
    # correctly leaves nothing and never reaches the server.
    with_distractor = {
        **ROW,
        "context": {
            "title": ["Scott Derrickson", "Ed Wood", "Tyler Bates"],
            "sentences": [
                ["Scott Derrickson is an American director."],
                ["Edward Davis Wood Jr. was an American filmmaker."],
                ["Tyler Bates is a composer."],
            ],
        },
    }
    log = []
    demo.answer_question(
        dataset.example(with_distractor), demo.TUNED, 4, True, faker(log=log), "k"
    )
    assert "abstention" in log[0]["gbnf"]
    assert "Tyler Bates is a composer." in log[0]["gbnf"]
    assert "Scott Derrickson is an American director." not in log[0]["gbnf"]


def test_a_quote_that_is_a_supporting_fact_is_marked_correct():
    answer, _, _, _ = demo.answer_question(ITEM, demo.TUNED, 4, False, faker(), "k")
    assert "correct source" in answer
    assert "Scott Derrickson" in answer


def test_a_real_but_irrelevant_quote_is_marked_as_not_supporting():
    off = '<answer>yes</answer>\n<quote src="1">He lives in Los Angeles.</quote>\n'
    answer, _, _, _ = demo.answer_question(ITEM, demo.TUNED, 4, False, faker(off), "k")
    assert "not a supporting fact" in answer


def test_the_verdict_reports_fidelity_and_the_cap():
    _, _, _, verdict = demo.answer_question(ITEM, demo.TUNED, 5, False, faker(), "k")
    assert "quote fidelity 1.00" in verdict
    assert "cap 5" in verdict


def test_a_cold_server_explains_itself_instead_of_raising():
    def cold(*args, **kwargs):
        raise RuntimeError("503 Loading model")

    answer, _, _, _ = demo.answer_question(ITEM, demo.TUNED, 4, False, cold, "k")
    assert "waking up" in answer
    assert "Traceback" not in answer


def test_any_other_failure_is_readable_too():
    def boom(*args, **kwargs):
        raise ValueError("connection reset")

    answer, _, _, _ = demo.answer_question(ITEM, demo.TUNED, 4, False, boom, "k")
    assert "connection reset" in answer


def test_an_abstention_is_shown_as_a_refusal():
    reply = f"<answer>{__import__('src.grammar', fromlist=['x']).ABSTENTION}</answer>\n"
    answer, _, _, _ = demo.answer_question(
        ITEM, demo.TUNED, 4, False, faker(reply), "k"
    )
    assert "Declined" in answer


def test_source_text_is_escaped_so_it_cannot_inject_markup():
    nasty = {
        **ROW,
        "context": {
            "title": ["<script>alert(1)</script>"],
            "sentences": [["A plain sentence."]],
        },
        "supporting_facts": {"title": ["<script>alert(1)</script>"], "sent_id": [0]},
    }
    rendered = demo.render_sources(dataset.example(nasty))
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


@pytest.mark.parametrize("hide", [True, False])
def test_every_panel_is_a_string_whatever_happens(hide):
    out = demo.answer_question(ITEM, demo.TUNED, 4, hide, faker(), "k")
    assert len(out) == 4
    assert all(isinstance(panel, str) for panel in out)


def test_hiding_everything_says_so_rather_than_building_an_empty_grammar():
    # grammar.build raises on no sources, which would be a popup in a browser.
    only_gold = {
        **ROW,
        "context": {"title": ["Scott Derrickson"], "sentences": [["A sentence."]]},
        "supporting_facts": {"title": ["Scott Derrickson"], "sent_id": [0]},
    }
    answer, _, _, _ = demo.answer_question(
        dataset.example(only_gold), demo.TUNED, 4, True, faker(), "k"
    )
    assert "hidden" in answer


def test_the_demo_waits_out_a_cold_gpu_instead_of_giving_up():
    # The first version reported "waking up" and stopped, so the first click
    # after an idle spell always failed and the viewer had to guess that
    # clicking again would work. Assignment 11 had the same bug.
    assert demo.COLD_ATTEMPTS * demo.COLD_SECONDS >= 300
