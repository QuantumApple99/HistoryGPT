# HistoryGPT

[![CI](https://github.com/QuantumApple99/HistoryGPT/actions/workflows/ci.yml/badge.svg)](https://github.com/QuantumApple99/HistoryGPT/actions/workflows/ci.yml)

A language model that writes English in the style of a chosen period (1500–1899), plus a small web app to chat with it. For example, *"Write a letter about the plague, as if it was written in the 17th century."*

**Status: rebuilding after an honest look at v1.** v1 fine-tuned GPT-3.5 on 82 passages and had no real evaluation; the problems are listed below. v2 is being rebuilt data-first:

| Stage | Status |
|---|---|
| Dataset v2: period-balanced corpus with author-level splits | ✅ done |
| Chat instructions for each passage (LLM-labelled topic and form) | code and tests done; labelling run next |
| Evaluation: era classifier, anachronism rate, prompt adherence, blind human comparison | planned |
| Model: LoRA fine-tune of an open-weight model vs prompting and retrieval baselines | planned |

The web app still serves the v1 model. Decisions and progress are logged in [TRACKER.md](TRACKER.md).

## What went wrong in v1

v1 fine-tuned `gpt-3.5-turbo-0125` for 5 epochs on 82 prompt → passage pairs (19 held out). Looking back at the data:

- **Translations labelled with the original's date.** *The Prince*, *Utopia*, the *Decameron* and *Don Quixote* were modern English translations, so the model learned 19th- and 20th-century prose tagged as the 1500s.
- **Imbalanced eras.** 70 of 82 training examples were 16th–17th century; the 18th and 19th centuries had 6 between them.
- **Train/validation leakage.** Several works appeared in both splits (e.g. consecutive lines of *Othello*).
- **No evaluation** beyond the fine-tuning loss, which at this size can't show whether period style was learned.

Each of these drove a design decision in v2.

## Dataset v2

**6,000 passages** of 120–350 words (1.38 M words, 4,737 works), **750 in each of eight 50-year eras** from 1500 to 1899, drawn from EEBO-TCP and ECCO-TCP (books), CLMET 3.1 (literature), the Old Bailey Proceedings (trial records) and Hansard (Parliament). Every passage records its year, era, genre, source, work, author and licence.

- **No translations.** A work is dropped if its title marks it as translated, or if its author is foreign: at least two, and at least half, of their catalogued works are marked as translations (Calvin, Bullinger, Ovid, Plutarch…), or they're on a short hand-made list. This removes 3,466 of 60,572 TCP works (5.7%). A sample of 1,500 surviving title pages found about 9 unmarked translations (under 1%).
- **Splits by author, not by passage.** All work by one author (or one anonymous work, or one court session) lands in a single split, so the test set measures generalization to unseen writers. Train / validation / test: 4,691 / 650 / 659.
- **No late reprints.** Books printed more than 30 years after the author's death (e.g. Chaucer printed in 1602) are dropped, so a passage's date is its writing date.
- **Reproducible.** The build is seeded (`--per-bucket 750 --seed 670`); counts by era, source, split, genre and length are in [data/v2/STATS.md](data/v2/STATS.md).

**Instructions (next step).** Each passage becomes a chat example: a request naming its form, topic and period ("Write a sermon about patience in affliction, as if written in the 1580s.") with the passage as the reply. Claude Haiku labels each passage's topic and form through the Message Batches API (estimated under $1 for all 6,000) and flags translations the title filter missed. Labels are cached, so nothing is paid for twice.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # add OPENAI_API_KEY to chat with the v1 model
python app.py                 # http://127.0.0.1:5000
pytest                        # 66 tests; no network, models are stubbed
```

Rebuild the dataset (≈5.5 GB of source corpora into `data/raw/`, git-ignored):

```bash
pip install -r requirements-data.txt
python scripts/download_corpora.py
python scripts/build_dataset.py
```

Generate instructions (needs `ANTHROPIC_API_KEY`):

```bash
python scripts/generate_prompts.py sample 15   # label 15 passages and print them for review
python scripts/generate_prompts.py submit      # label the rest via the Message Batches API
python scripts/generate_prompts.py collect     # wait for the batch; labels cached in data/v2/labels.jsonl
python scripts/generate_prompts.py build       # data/v2/chat/{train,val,test}.jsonl
```

## How the app works

`POST /api/chat` takes the conversation so far and returns `{"message": "..."}`, or `{"error": "..."}` with status 400 (bad input) or 502 (model unavailable). The server adds the system prompt itself. `historygpt/llm.py` is the only module that calls a model, so swapping in the v2 model is a one-file change (`HISTORYGPT_MODEL`).

```json
{"messages": [{"role": "user", "content": "Write a letter about the plague, as if it was written in the 17th century."}]}
```

## Layout

```
app.py                Flask app: GET / (chat page), POST /api/chat
historygpt/llm.py     the only module that calls a model
historygpt/data/      corpus readers, passage cutting, era/genre labels, splits, prompt templates
scripts/              download_corpora.py, build_dataset.py, generate_prompts.py
tests/                API and data tests
data/v2/              passages.jsonl and STATS.md
templates/, static/   chat front end
```

The v1 notebooks and data are preserved at the [`v1` tag](https://github.com/QuantumApple99/HistoryGPT/tree/v1).

## Limitations

- **No v2 model or evaluation yet.** Nothing here shows period style being learned; that's the next two stages.
- **The translation filter is heuristic.** About 1% of passages may still be unmarked translations; the labelling pass flags them for review.
- **Uneven sources by era.** 1500–1649 is entirely printed books (TCP), while the 1800s mix in literature, trials and Parliament, so era and genre are partly confounded. The evaluation will need per-genre breakdowns.

## Data and license

Code: MIT. Passages keep their source licences, recorded per passage: EEBO-TCP and ECCO-TCP (CC0), CLMET 3.1 (CC BY-NC-SA), Old Bailey Proceedings (CC BY-NC), Hansard (Open Parliament Licence).
