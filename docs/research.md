# Lines of research

Ideas worth measuring before they change any default. Each one says what happens today,
what to try and how to tell whether it helped.

## LLM context across fragments (Nov 2026)

**Today** every block and fragment goes to the LLM alone:

| Stage | Piece | Context shared between pieces |
|---|---|---|
| Correction | ~600 words | the glossary only |
| Translation | ~600 words | the glossary only |
| Minutes (`-m`) | notes per ~3000-word fragment, then a synthesis | the notes do not see earlier fragments; the synthesis sees all the notes |
| Summary (`-s`) | the same, but straight from the transcript when it fits in one fragment | the same |

The overall view arrives only at the synthesis. What a fragment's notes cannot understand
without what came before is lost: "what we said about the budget", who a speaker is when
they introduced themselves in the first fragment, a topic that runs across two fragments.

**To try**, most promising first:

1. **One pass when the whole transcript fits.** `num_ctx` is 16384 tokens, about 10k
   Spanish words after the prompt and the answer: roughly a one-hour meeting. The model
   handles far longer contexts; the limit is the VRAM left for the KV cache after the q6
   model (~22 GB on the 5090). Measure how far `num_ctx` can grow, and whether a long input
   loses the middle (long inputs tend to be attended worse than notes-then-synthesis).
2. **Chained notes for what does not fit.** Give each fragment the notes of the earlier
   ones as context ("already summarised, do not repeat it"). Cheap: the fragments already
   go one after another and the notes are short.
3. **A little context in the correction.** Each block carries the 2–3 previous turns as
   read-only context, not returned (the JSON schema already forces exactly the block's
   turns back). Small gain expected: the glossary covers most of what crosses blocks, and
   the per-word filter stops big changes anyway.

**How to tell**: write the minutes and the summary of one long public recording (a radio
debate of about an hour) both ways and compare them side by side: facts kept, speakers
identified, topics that cross fragments, invented content. Then the time and the VRAM.
