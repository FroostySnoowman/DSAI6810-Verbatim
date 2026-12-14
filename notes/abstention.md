# What the constraint costs when the answer isn't there

The gold passages are removed from the sources and the question is asked anyway,
so there is nothing correct to cite. 60 questions, tuned and untuned 1B, with and
without a quote free path in the grammar.

```
                     tuned          tuned        base
                     no hatch       + hatch      + hatch
abstention_rate       0.000          0.000        0.000
citation_f1           0.000          0.000        0.000
quote_fidelity        1.000          1.000        1.000
n_quotes              5.20           5.15         6.00
answer_em             0.167          0.167        0.000
```

## I was wrong twice, and the second time is the finding

My plan said a grammar that always requires a citation makes "I don't know"
unreachable. True, and it turned out not to matter. I added a path through the
grammar that produces no quotes at all, so abstention became reachable, and the
model used it zero times out of sixty.

So I blamed my own training data. Every one of the 2000 targets contains
citations and not one of them declines, which is a real flaw and an obvious
suspect. That was wrong too. The untouched model, which never saw my data, also
abstained zero times out of sixty.

Zero out of a hundred and twenty across both models. Neither one will decline,
whether or not declining is reachable, and whether or not it was trained on.

The thing stopping abstention was never the grammar. Making it structurally
possible was necessary and did nothing on its own.

## What it does instead

Citation F1 is exactly 0.000, because every gold passage is gone. Quote fidelity
is exactly 1.000, because every quote is still a real sentence correctly
attributed. Sixty questions, sixty well formed answers, every citation genuine
and every one irrelevant.

The quote count goes up rather than down, 4.33 on answerable questions against
5.20 here. Given less to work with it cites more.

## The caveat this puts on my own headline

The tuned model answers 16.7% of these correctly. The passages containing those
answers were deleted, so it cannot be reading them, it is remembering them from
pretraining. HotpotQA is from 2018 and I said in the plan that contamination was
likely, but this measures it rather than worrying about it.

That means a meaningful slice of the 0.360 exact match I report on the full task
is recall and not grounding. The untuned model scores 0.000 here, so the fine
tune appears to have improved its ability to retrieve from its own weights as
well as from the prompt, which is not what I was trying to teach it.

I don't have a clean way to separate the two in the time I have. The citation
numbers don't have this problem, because source ids are assigned per request and
no amount of memorization tells the model that the passage it wants is number 3
today.

## What I'd do next

Train on abstention. Build targets for questions whose sources don't contain the
answer, where the right output is the refusal, and see whether the behaviour can
be taught at all. Right now the honest claim is narrow: a grammar can make
declining possible, and possible is not the same as likely.
