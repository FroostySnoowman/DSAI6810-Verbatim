# What the grammar does, and what it can't

Three models, one grammar, the same 20 held out HotpotQA questions, claim cap 6,
temperature 0.

```
                    Qwen 7B base   Llama 1B base   Llama 1B tuned
answer_em              0.500           0.000           0.500
answer_f1              0.631           0.076           0.583
citation_precision     0.461           0.167           0.520
citation_recall        0.825           0.433           0.658
citation_f1            0.568           0.239           0.564
n_quotes                6.00            6.00            4.00
quote_fidelity         1.000           1.000           1.000
```

## The middle column is the finding

The untouched 1B has perfect quote fidelity and perfect attribution. It never
fabricated a quote and never put one under the wrong source number, because the
grammar makes both unreachable.

It also got every single answer wrong. Exact match 0.000.

That is the whole argument in one column. Constrained decoding bought a model
that cannot answer the question an output that is structurally beyond reproach.
Every citation is real, every attribution is correct, and the thing is useless.
A guarantee about form says nothing at all about whether the system works.

## What the fine tune actually did

Both untrained models emit exactly six quotes, which is the cap. The tuned one
emits four. The grammar can say "at most six" and cannot say "the two that
matter", so this is the one thing in the table that had to come from training,
and it is the one thing that moved.

Citation F1 went from 0.239 to 0.564 and answer EM from 0.000 to 0.500, which
puts a 1B level with a 7B that is seven times its size. I'd rather credit the
training than the architecture here, because the only difference between columns
two and three is 2000 rows of supervision.

## Why there are three columns and not two

The first version of this compared Qwen 7B against the tuned 1B, which changes
the model and the training at the same time and cannot tell you which did what.
It looked like a result. Adding the untouched 1B is what made the LoRA claim
something I can defend rather than something I'd hope nobody asked about.

## The number that never moves

Quote fidelity is 1.000 in all three columns, as it was in all four rows of the
cap sweep. Across every run in this project, with two model families, three
checkpoints and four claim caps, it has never once been anything else. That is
what a sampler level guarantee looks like, and it is also exactly as much as it
is worth.
