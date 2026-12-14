# Ways the model stayed inside the grammar and produced nothing useful

Kept because the pattern is the point. Every time I tightened a bound, the model
found the next output that satisfied it and was still worthless. The two things I
actually set out to guarantee, that a quote is verbatim and that it is bound to the
source it came from, held at 100% through all of these without wobbling. Everything
that broke was in the prose I had not constrained.

## 1. Unbounded repetition

Rule: `root ::= "<answer>" text "</answer>\n" claim+`

Fourteen copies of the same sentence. Once it is in a loop every continuation is
still perfectly grammatical, so there is nothing to stop it.

```
<quote src="2">He was known for low-budget horror films.</quote>
<quote src="2">He was known for low-budget horror films.</quote>
<quote src="2">He was known for low-budget horror films.</quote>
... eleven more
```

Fix: `claim{1,6}`.

## 2. A negated character class is not a constraint

Rule: `text ::= [^<>&"\n\r]{1,400}`

Negating five characters permits every other character that exists, including
every other writing system. The model wandered out of English:

```
Trigiani has published a小说</answer>
```

It also stopped mid-word, because a character cap lands wherever it lands. That is
the same mistake I made with a text cap in assignment 9.

Fix: an allowlist, and count words instead of characters so the bound can only fall
on a space.

## 3. Punctuation inside the word class deletes the spaces

Rule: `word ::= [a-zA-Z0-9.,;:'()?!%$-]+`

If a comma is a legal word character and the class is unbounded, one "word" can be
an entire paragraph and a space is never required:

```
sixteenbooks,televisionwriter,filmdirector,ande-entrepreneurbasedinGreenwichVillage,
NewYorkCity.Trivia:Trigianihaspublishedanovelayearsince2000.Trivia:Trigianihas
publishedanovelayearsince2000.1
```

Fix: `word ::= [a-zA-Z0-9] [a-zA-Z0-9'-]{0,23} [.,;:?!]?`. Punctuation only at the
end, so the next word needs a space in front of it.

## 4. What a grammar cannot fix

`sixteenbooks` is still reachable, because no grammar can tell a missing space from
a long word. And the model recites the passage into the answer field rather than
answering the question, which is a prompting problem. Both are left for the prompt
and the fine tune, and both are measured rather than asserted.
