# Knowledge base

Every `.md` or `.txt` file in this folder is loaded, chunked, and embedded
by `rag.py` at startup, then used to ground the voice bot's replies.

## Adding or editing content

1. Add a new `.md`/`.txt` file here, or edit an existing one. Plain
   paragraphs separated by a blank line work best — the chunker splits on
   blank lines first, so keep one topic/fact-group per paragraph rather
   than one giant wall of text.
2. Restart the server (`python main.py`). The index is only rebuilt
   (re-embedded) when the content of this folder actually changed since the
   last run — checked via a content hash in `kb_cache/index_meta.json` — so
   restarting on unchanged files costs nothing and takes no time.
3. To force a rebuild (e.g. after only reordering text with no real content
   change), delete the `kb_cache/` folder and restart.

## Current files

- `accounts.md` — savings/current accounts, fixed deposits, minor accounts
- `loans.md` — home, personal, vehicle loans, settlement, application process
- `cards.md` — debit/credit cards, lost card handling, disputes
- `digital_banking.md` — app/internet banking, balance checks, transfers,
  branch hours

These are **sample/placeholder content** — replace the specific numbers,
rates, and policy details with Hatton National Bank's actual current terms
before this touches a real customer. Anything here that the model is not
meant to say verbatim as fact (rates, fees, limits) should be accurate, or
the bot will confidently repeat it.

## Language

Retrieval works reasonably well cross-lingually with OpenAI embeddings (a
Sinhala question can still match English KB text), but quality is
meaningfully better if the KB has entries in both languages the bot
answers in. If Sinhala accuracy on specific facts (numbers, product names)
matters, consider adding Sinhala versions of these files alongside the
English ones rather than relying on cross-lingual match alone.

## Tuning retrieval

Set these in `.env` (see `.env.example`):

- `RAG_TOP_K` — how many chunks to retrieve per turn (default 3). More
  chunks = more grounding but more tokens/latency on every turn.
- `RAG_MIN_SCORE` — cosine similarity floor (default 0.28) below which a
  chunk is discarded as irrelevant. Raise it if the bot is pulling in
  unrelated KB text on small talk; lower it if it's missing genuinely
  relevant chunks.
- `RAG_ENABLED=False` — disables RAG entirely; the bot falls back to
  answering from the LLM's own knowledge/persona only, same as before this
  was added.
