# The repetition bound is the precision knob

Qwen2.5 7B, no fine tune, 20 held out HotpotQA questions, same questions at every
cap, temperature 0.

```
 cap   prec  recall     f1  quotes  verbatim
   2  0.675   0.608  0.635    2.00     1.000
   3  0.575   0.708  0.628    3.00     1.000
   4  0.517   0.708  0.585    4.00     1.000
   6  0.461   0.825  0.568    6.00     1.000
```

## What the quotes column says

The model emits exactly the cap. Not once, at any setting, did it cite fewer
sentences than the grammar allowed. `claim{1,6}` reads to a human as "up to six"
and to the model as "six".

I added that bound to stop an infinite loop. It turns out to be the thing that
decides precision, which I did not intend and would not have found by reading the
grammar.

## What it costs

Precision falls every time the cap goes up, because the extra citations are noise.
Recall climbs, because spraying sentences eventually hits the right ones. F1 is
best at 2.

Reporting recall alone would have made cap 6 look like the best setting, and it is
the worst one.

## Why I'm not setting it to 2

Two is the best number here because HotpotQA is a two hop dataset and almost every
question has exactly two supporting facts. Hard coding 2 is me encoding the answer
key into the sampler, which would flatter the result and wouldn't survive a corpus
where the number of relevant sentences varies.

So the default stays at 6, and the fine tune's job is to learn to stop early. That
also makes the comparison worth something: under a permissive cap, a model that
cites two good sentences instead of six mediocre ones has demonstrably learned
something the grammar could not enforce.

## The number that didn't move

Quote fidelity is 1.000 in all four rows, and attribution validity with it. That is
the guarantee holding while everything around it degrades, which is the whole
argument of the project in one column.
