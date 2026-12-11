# genai_earnings_call
Multi-User Document Search and Conversational Q&A System built for Publicly Available Earnings Call PDFs belonging to multiple companies.

Plan, experiments that failed, and TODOs: [NOTES.md](NOTES.md).

## Layout

```
earnings_rag/           importable package
  paths.py              every data path, resolved from the repo root
  llm/                  groq_client, gemini_client, prompts
  ingest/               parse_pdfs -> chunk -> embed
  retrieval.py          vector search, rerank, query-rewrite helpers
  pipeline.py           LangGraph RAG (rewrite -> retrieval -> reranker -> generate)
web/                    Flask UI with per-user company access (see web/README.md)
eval/                   questions.json, queries/, corpus/ and their scripts
experiments/            *_experimental.py: earlier or prototype scripts, not part of the pipeline
data/                   gitignored
  01_raw/{company}/fy26_q1.pdf
  02_parsed/{company}/fy26_q1.json
  03_chunks/{company}/fy26_q1.json
  03_chunks_v1_experimental/   output of experiments/chunker_v1_experimental.py
  04_embeddings/{company}/fy26_q1.npz + manifest.json
```

## Run
Create venv Using Python 3.12.16
All commands from the repo root, with `GROQ_API_KEY`, `VOYAGE_API_KEY` and `JEV_API_KEY` in `.env`.

    pip install -r requirements.txt

    python -m earnings_rag.ingest.parse_pdfs    # data/01_raw    -> data/02_parsed
    python -m earnings_rag.ingest.chunk         # data/02_parsed -> data/03_chunks
    python -m earnings_rag.ingest.embed         # data/03_chunks -> data/04_embeddings (skips files already embedded)

    python -m earnings_rag.pipeline             # terminal chat
    python web/app.py                           # web UI at http://127.0.0.1:5000

    -- In progress --
    python eval/build_corpus.py                 # data/03_chunks -> eval/corpus

Experiments run the same way, e.g. `python -m experiments.chunker_regex_experimental`.
