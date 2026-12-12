# Verbatim

Retrieval question answering where the citations are enforced by the sampler
instead of checked afterwards. The grammar the model decodes under is built
fresh for every request out of the passages retrieval just returned, so a
fabricated quote is not improbable, it is unreachable.

Final project for USU DSAI-6810, Fall 2026.

**Demo:** https://froostysnoowman--verbatim-demo-ui.us-east.modal.run

A normal question. Each quote is checked against HotpotQA's own answer key and
marked, and the grammar that produced it sits beside the answer:

![the demo answering a question, with the generated grammar beside it](notes/img/demo-answer.png)

The same question with the answer deleted from the sources. The verdict reads
`quote fidelity 1.00 · citation F1 0.00`: four quotes, every one a real sentence
correctly attributed, every one irrelevant. Line 2 of the grammar is the
abstention rule, so declining was reachable, and the model didn't take it:

![the same question with the answer hidden, citing irrelevant passages with perfect fidelity](notes/img/demo-answer-hidden.png)

---

## The claim, stated narrowly

Two things are true of every answer this system produces, by construction and
without being checked:

1. Every quote is a verbatim sentence from one of the retrieved passages.
2. Every quote is attributed to the passage it actually came from.

Across every run in this project, with two model families, three checkpoints,
four claim caps and a condition where the answer was deliberately removed from
the sources, quote fidelity has been 1.000. It has never once been anything
else.

A third thing is **not** true and the grammar cannot make it true: that the
quoted sentence has anything to do with the question. That is what the fine
tune and the evaluation are for, and it is where all the interesting failure
lives.

## How it works

```
question
   |
   v
HotpotQA distractor row: 10 paragraphs, 2 relevant, 8 there to be wrong
   |
   v
grammar.build(sources)  ->  GBNF, one rule per source, that source's sentences
   |                        as the only alternatives for its quotes
   v
llama.cpp /completion with `grammar` in the request body
   |
   v
<answer>short answer</answer>
<quote src="4">...a sentence that exists, under the number it came from...</quote>
   |
   v
evaluate.score() against HotpotQA's own supporting_facts
```

The grammar for a two source question looks like this. Each source gets a rule
whose alternatives are its own sentences, spelled out, which is what binds the
quote to the number:

```
root ::= "<answer>" text "</answer>\n" claim{1,6}
claim ::= c1 | c2
c1 ::= "<quote src=\"1\">" q1 "</quote>\n"
q1 ::= "Scott Derrickson is an American director." | "He lives in Los Angeles."
c2 ::= "<quote src=\"2\">" q2 "</quote>\n"
q2 ::= "Edward Davis Wood Jr. was an American filmmaker."
text ::= word (" " word){0,39}
word ::= [a-zA-Z0-9] [a-zA-Z0-9'-]{0,23} [.,;:?!]?
```

On ten real Wikipedia paragraphs that comes to about 4 to 7 KB of GBNF, builds
in a tenth of a millisecond, and costs nothing measurable at sampling time.

## The sampling method

Grammar constrained decoding, applied per request. llama.cpp compiles the GBNF
into a token mask at each step, so tokens that would break the grammar are
removed from the distribution before sampling rather than rejected after.

The difference from assignment 9, where I used the same technique: that server
loaded **one** grammar at startup with `--grammar-file` and every request
decoded under it. Here the grammar is different for every question, because it
is synthesized from that question's retrieved passages, and it arrives in the
request body.

Temperature is 0 throughout so the numbers are reproducible.

## Results

Full writeups are in [`notes/`](notes/). The short version:

**What the grammar prevents.** Same model, same questions, the format asked for
in words instead of enforced. ([`without-the-grammar.md`](notes/without-the-grammar.md))

| | grammar off | grammar on |
|---|---|---|
| quote fidelity | 0.911 | 1.000 |
| citation F1 | 0.257 | 0.555 |
| answer exact match | 0.000 | 0.360 |
| outputs with no `<answer>` element | 100% | 0% |
| quote tags with a non-numeric src | 678 | 0 |
| outputs over the claim cap | 89% | 0% |
| outputs repeating a quote | 48% | 37% |

Without the grammar roughly one citation in eleven is fabricated, every single
output omits the answer element, and 678 quote tags carry a source id that isn't
a number, mostly the literal `N` copied out of my own prompt example. Three of
those failures go to exactly zero because they are unreachable. The fourth,
repetition, only improves, and that is a real limitation of what I built.

**The fine tune is the only thing that taught it to stop over-citing.**
100 held out questions, same grammar, claim cap 6.

| | Llama 1B base | Llama 1B tuned |
|---|---|---|
| answer exact match | 0.030 | 0.360 |
| citation F1 | 0.178 | 0.555 |
| quotes emitted | 5.99 | 4.33 |
| quote fidelity | 1.000 | 1.000 |

**The cap is secretly the precision knob, and the model always spends it.**
The model emits exactly the cap at every setting, so the bound I added to stop
an infinite loop turned out to decide precision. ([`claim-cap-sweep.md`](notes/claim-cap-sweep.md))

| cap | precision | recall | F1 | quotes |
|---|---|---|---|---|
| 2 | 0.675 | 0.608 | 0.635 | 2.00 |
| 3 | 0.575 | 0.708 | 0.628 | 3.00 |
| 4 | 0.517 | 0.708 | 0.585 | 4.00 |
| 6 | 0.461 | 0.825 | 0.568 | 6.00 |

**When the answer isn't in the sources, the guarantee manufactures the
appearance of grounding.** Gold passages removed, 60 questions.
([`abstention.md`](notes/abstention.md))

| | tuned, no exit | tuned, exit offered | base, exit offered |
|---|---|---|---|
| abstention rate | 0.000 | 0.000 | 0.000 |
| citation F1 | 0.000 | 0.000 | 0.000 |
| quote fidelity | 1.000 | 1.000 | 1.000 |
| answer exact match | 0.167 | 0.167 | 0.000 |

Sixty questions, sixty well formed answers, every citation genuine and every
one irrelevant. Neither model ever declined, 0 out of 120, including when the
grammar was changed to make declining reachable.

## Where this departs from the plan

The plan said Qdrant would do retrieval. There is no Qdrant here, and that was
a deliberate change rather than something I ran out of time for.

HotpotQA's distractor rows already ship ten paragraphs with two relevant and
eight chosen to mislead, which is a retrieval setting with a published answer
key attached. Putting my own embedding search in front of that would add
retrieval error on top, and retrieval error and citation error are not
separable once they're mixed: a wrong citation could be the model picking badly
or the retriever never surfacing the right passage. Since the question this
project asks is what the *grammar* does, holding retrieval fixed and perfect is
the measurement that answers it.

The cost is that the numbers describe a system with an oracle retriever, which
no deployed system has. The `drop_gold` arm is the other end of that: retrieval
that returns nothing useful at all. Real retrieval lives between those two, and
I have the ends and not the middle.

## Evaluation

HotpotQA, distractor configuration, validation split, never trained on.

It was chosen because `supporting_facts` names the sentences that should have
been cited by title and index, so the answer key for **citations** already
exists and I did not have to invent one. Citation F1 compares the (title,
sentence index) pairs the model cited against that set. Answer EM and F1 use
HotpotQA's own normalization so the numbers are comparable to published ones.

**Contamination, measured rather than worried about.** HotpotQA is from 2018 and
is in Llama's pretraining. The tuned model answers 16.7% of questions correctly
*after the passages containing those answers were deleted*, so it is recalling,
not reading, and a meaningful slice of the 0.360 headline is memory. The
citation metrics do not have this problem: source ids are assigned per request,
and no amount of memorization tells the model that the passage it wants is
number 3 today.

**A known cost.** 8% of training rows are dropped because the gold answer
contains characters the word rule cannot emit, such as accents in
`Camille Saint-Saëns` or currency in `$5 million`. Binding the answer alphabet
this tightly is what keeps the model from drifting out of English, and this is
what it costs.

## Layout

| | |
|---|---|
| `src/grammar.py` | builds the GBNF for one request, parses the output back |
| `src/dataset.py` | HotpotQA loading, flattening, the prompt |
| `src/training.py` | training targets, and the checks that they are emittable |
| `src/evaluate.py` | the four metrics, scored against `supporting_facts` |
| `src/demo.py` | the browser demo's logic, with the LM injected |
| `gpu/train_app.py` | LoRA training on an A10G, exports a merged GGUF |
| `gpu/serve_app.py` | serves the tuned model with llama.cpp |
| `gpu/serve_base_app.py` | serves the untouched 1B as the control |
| `gpu/eval_app.py` | the evaluation runner and the cap sweep |
| `gpu/demo_app.py` | the demo as an ASGI app |
| `notes/` | results, and the things that went wrong |

## Model and training

Llama 3.2 1B Instruct, rank 16 LoRA on the attention and MLP projections,
2 epochs over 2000 HotpotQA train rows, learning rate 2e-4, trained with
Unsloth on an A10G and merged to a q4_k_m GGUF for serving.

Every training target is the short gold answer followed by one quote per
supporting fact and nothing else, which aims at the one thing the grammar cannot
express. A grammar can say "at most six" and never "exactly the two that
matter".

Targets are checked against the grammar before training. A target the sampler
could not emit teaches the model an output it will then be forbidden, and that
fails silently: the loss goes down, the eval comes back flat, and nothing says
why. Rows with more quotes than the claim cap, with unspellable answers, or too
long for the sequence are dropped and counted.

## Running it

```bash
uv sync --all-groups

uv run pytest                       # 90 tests, no GPU, no network
uv run modal deploy gpu/serve_app.py
uv run modal run gpu/eval_app.py --n 100 \
    --base-url https://froostysnoowman--verbatim-serve-serve.us-east.modal.run \
    --model-label verbatim-1b-tuned
uv run modal deploy gpu/demo_app.py
```

Training, if the weights volume is empty:

```bash
uv run modal run gpu/train_app.py --rows 2000
```

## What I would do next

Train on abstention. Every one of the 2000 targets contains citations and not
one declines, so the model has never seen refusal modeled. Making it reachable
in the grammar changed nothing, and the untuned model behaves the same way, so
the honest claim today is narrow: a grammar can make declining possible, and
possible is not the same as likely.
