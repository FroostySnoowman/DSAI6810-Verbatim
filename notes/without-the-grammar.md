# What the grammar actually prevents

Every other number in this project was measured with the grammar on, which means
none of them measured what it stops. This is the counterfactual: identical
model, identical questions, identical prompt plus the format spelled out in
words, and no grammar in the request.

Tuned 1B, 100 held out questions, temperature 0.

```
                                      grammar OFF    grammar ON
quote fidelity                           0.911         1.000
citation F1                              0.257         0.555
answer exact match                       0.000         0.360
quotes emitted                            7.78          4.33

outputs with no <answer> element      100 (100%)       0 (0%)
quote tags with a non-numeric src          678           0
outputs exceeding the claim cap        89 (89%)         0 (0%)
outputs repeating a quote              48 (48%)       37 (37%)
```

## The headline

Without the grammar, 8.9% of citations are fabricated or misattributed. About
one in eleven. That is the number this whole project was assuming and had never
measured.

## Three things it eliminates completely

**The answer element.** Every single unconstrained output omitted
`<answer>...</answer>` and went straight to quoting. That is why answer exact
match is 0.000: there is no answer to score, not a wrong one. Asking for the
format in words got 0 out of 100 compliance from this model.

**Invented source ids.** 678 quote tags carried a src that wasn't a number. Most
were the literal `N` copied out of the format example in my own prompt. These
are worse than useless because my parser requires digits, so it drops them
silently: they count as neither valid nor invalid, and the 0.911 fidelity figure
above is measured only over the quotes that parsed. The real rate of malformed
citation is higher than that number suggests.

**Spending more than the budget.** 89 of 100 outputs emitted more than six
quotes with no grammar to stop them.

All three go to exactly zero with the grammar, because none of them are
reachable.

## The one it doesn't

37% of constrained outputs still repeat a quote. The cap bounds how many times
the model can loop and does nothing about looping inside the budget, so
`claim{1,6}` turned a fourteen times repeated sentence into a twice repeated
one. That is a real limitation of what I built and the improvement over
unconstrained, 48% to 37%, is modest.

Deduplicating is a one line fix in the scorer and a harder fix in the grammar,
which would need each claim rule to exclude what came before it. I didn't do
either, so it stands as a known flaw.

## Post hoc repair, which did not replicate

FullCite reports that snapping nearly right quotes back onto the real sentence
beats constraining the sampler, 12.80 to 61.87 on their snippet F1. My plan said
I wanted to test that rather than assume it.

Snapping every unconstrained quote onto its nearest source sentence by token F1,
with a similarity floor of 0.6, moved citation F1 from 0.257 to 0.252. Slightly
worse, not better.

I am not claiming this refutes them. My repair is a crude similarity snap and
theirs is a proper span alignment, their benchmark is ASQA and mine is HotpotQA,
and their models are larger. What I can say is that the cheap version of the
idea does not recover what the grammar gives you for free, and that the
expensive version is the obvious next thing to try.

## Cost

Constrained generation was not slower in any run. Building the grammar is about
a tenth of a millisecond on ten paragraphs, and llama.cpp compiles it to a token
mask once per request, so the per token cost is a mask operation that is
invisible next to decode. The unconstrained arm was marginally *slower* in wall
clock, because without a cap it kept generating.
