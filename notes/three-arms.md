# What the grammar does, and what it can't

One grammar, the same held out HotpotQA questions, claim cap 6, temperature 0.
The two 1B arms are 100 questions. Qwen is 20 and is there for scale, not as a
headline.

```
                    Qwen 7B base   Llama 1B base   Llama 1B tuned
                        (n=20)        (n=100)         (n=100)
answer_em              0.500           0.030           0.360
answer_f1              0.631           0.106           0.448
citation_precision     0.461           0.124           0.528
citation_recall        0.825           0.325           0.627
citation_f1            0.568           0.178           0.555
n_quotes                6.00            5.99            4.33
quote_fidelity         1.000           1.000           1.000
```

I ran the 1B arms at 20 first and both looked better than they are: 0.500 EM
tuned and 0.000 base. Twenty questions is a smoke test and I've quoted the
hundred.

## The middle column is the finding

The untouched 1B has perfect quote fidelity and perfect attribution. It never
fabricated a quote and never put one under the wrong source number, because the
grammar makes both unreachable.

It also got 97 of 100 answers wrong. Exact match 0.030.

That is the whole argument in one column. Constrained decoding bought a model
that cannot answer the question an output that is structurally beyond reproach.
Every citation is real, every attribution is correct, and the thing is useless.
A guarantee about form says nothing at all about whether the system works.

## What the fine tune actually did

Both untrained models sit at the cap, 6.00 and 5.99. The tuned one emits 4.33. The grammar can say "at most six" and cannot say "the two that
matter", so this is the one thing in the table that had to come from training,
and it is the one thing that moved.

Citation F1 went from 0.178 to 0.555 and answer EM from 0.030 to 0.360, so
roughly three times and twelve times. I'd rather credit the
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
