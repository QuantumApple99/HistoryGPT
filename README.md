# HistoryGPT

[![CI](https://github.com/QuantumApple99/HistoryGPT/actions/workflows/ci.yml/badge.svg)](https://github.com/QuantumApple99/HistoryGPT/actions/workflows/ci.yml)

A language model that writes English in the style of a chosen period (1500–1899), plus a small web app for chatting with it. For example: *"Write a letter about the plague, as if it was written in the 17th century."*

Status: v2 is in progress. v1 fine-tuned GPT-3.5 on only 82 passages and was never properly evaluated (the problems are listed below), so I'm rebuilding it starting from the data.

| Stage | Status |
|---|---|
| Dataset v2: period-balanced corpus with author-level splits | Done |
| Chat instructions for each passage (topic and form labelled by an LLM) | Code and tests done; labelling run next |
| Evaluation: era classifier, anachronism rate, prompt adherence, blind human comparison | Planned |
| Model: LoRA fine-tune of an open-weight model, compared with prompting and retrieval baselines | Planned |

The web app still serves the v1 model. Decisions and progress are logged in [TRACKER.md](TRACKER.md).

## What went wrong in v1

v1 fine-tuned `gpt-3.5-turbo-0125` for 5 epochs on 82 prompt → passage pairs (19 held out). Going back over the data, I found four problems:

- Some texts were translations labelled with the original's date. *The Prince*, *Utopia*, the *Decameron* and *Don Quixote* were modern English translations, so the model learned 19th- and 20th-century prose tagged as the 1500s.
- The eras were badly imbalanced. 70 of the 82 training examples came from the 16th and 17th centuries; the 18th and 19th centuries had 6 between them.
- Training and validation data overlapped. Several works appeared in both splits (for example, consecutive lines of *Othello*).
- There was no evaluation beyond the fine-tuning loss, which at this size can't show whether the model learned period style.

Each of these shaped how v2 is built.

## Dataset v2

6,000 passages of 120–350 words (1.38M words from 4,737 works), with 750 in each of eight 50-year eras from 1500 to 1899. They come from EEBO-TCP and ECCO-TCP (books), CLMET 3.1 (literature), the Old Bailey Proceedings (trial records) and Hansard (Parliament). Each passage records its year, era, genre, source, work, author and licence.

- Translations are removed. A work is dropped if its title marks it as a translation, or if its author is foreign. An author counts as foreign if at least two, and at least half, of their catalogued works are marked as translations (Calvin, Bullinger, Ovid, Plutarch and so on), or if they're on a short hand-made list. This removes 3,466 of 60,572 TCP works (5.7%). In a sample of 1,500 remaining title pages, about 9 were unmarked translations (under 1%).
- Splits are by author rather than by passage. Everything by one author (or one anonymous work, or one court session) goes into the same split, so the test set measures how well the model handles writers it hasn't seen. Train / validation / test: 4,691 / 650 / 659.
- Late reprints are dropped. Books printed more than 30 years after the author's death (Chaucer printed in 1602, for example) are excluded, so a passage's date is when it was written.
- The build is reproducible. It's seeded (`--per-bucket 750 --seed 670`), and counts by era, source, split, genre and length are in [data/v2/STATS.md](data/v2/STATS.md).

Next step: instructions. Each passage becomes a chat example: a request naming its form, topic and period ("Write a sermon about patience in affliction, as if written in the 1580s.") with the passage as the reply. Claude Haiku labels each passage's topic and form through the Message Batches API (estimated at under $1 for all 6,000) and flags translations the title filter missed. Labels are cached, so nothing is paid for twice.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # add OPENAI_API_KEY to chat with the v1 model
python app.py                 # http://127.0.0.1:5000
pytest                        # 66 tests; no network, models are stubbed
```

Rebuild the dataset (about 5.5 GB of source corpora go into `data/raw/`, which is git-ignored):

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

`POST /api/chat` takes the conversation so far and returns `{"message": "..."}`, or `{"error": "..."}` with status 400 (bad input) or 502 (model unavailable). The server adds the system prompt itself. `historygpt/llm.py` is the only module that calls a model, so switching to the v2 model means changing one file (`HISTORYGPT_MODEL`).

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

The v1 notebooks and data are kept at the [`v1` tag](https://github.com/QuantumApple99/HistoryGPT/tree/v1).

## Limitations

- There's no v2 model or evaluation yet, so nothing here shows the model learning period style. Those are the next two stages.
- The translation filter is a heuristic. About 1% of passages may still be unmarked translations; the labelling pass flags them for review.
- Sources vary by era. 1500–1649 is entirely printed books (TCP), while the 1800s also include literature, trials and Parliament, so era and genre are partly confounded. The evaluation will need results broken down by genre.

## Data and license

Code: MIT. Passages keep their source licences, recorded per passage: EEBO-TCP and ECCO-TCP (CC0), CLMET 3.1 (CC BY-NC-SA), Old Bailey Proceedings (CC BY-NC), Hansard (Open Parliament Licence).
