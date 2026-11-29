# Earnings Call Q&A: Web UI

A Flask UI for the LangGraph RAG pipeline (`earnings_rag/pipeline.py`). Each user signs in
with a dummy email and access token and can only query the companies granted to them in
`users.py`.

## Run

    pip install -r requirements.txt
    # GROQ_API_KEY and VOYAGE_API_KEY in the project's .env (same as earnings_rag/pipeline.py)
    python web/app.py       # open http://127.0.0.1:5000

## Demo accounts

| Email             | Token           | Companies                     |
|-------------------|-----------------|-------------------------------|
| alice@example.com | alice-token-123 | hdfc                          |
| bob@example.com   | bob-token-456   | tcs, intellect                |
| carol@example.com | carol-token-789 | reliance                      |
| admin@example.com | admin-token-000 | hdfc, intellect, reliance, tcs |

## How access is enforced

The pipeline is the same as `earnings_rag/pipeline.py` (rewrite -> retrieval -> reranker -> generate,
with memory per conversation). `access_graph.py` reuses its LLM, settings, reranker and generate nodes,
and enforces access in code, not in the prompt:

- **rewrite**: if the question names a company the user can't access ("What did TCS say..."
  for an hdfc-only user), the graph goes to a `deny` node and returns a refusal without searching.
- **retrieval**: searches only the user's companies, or the single company picked in the
  dropdown, and then drops any hit from another company as a final check.
- **app.py** rejects a dropdown value outside the user's companies (HTTP 403).

Each login and each "New conversation" gets its own `thread_id` (prefixed with the email),
so memory is never shared between users.

## Changing access

Edit `USERS` in `users.py`, then restart. Company names must match `data/04_embeddings/manifest.json`;
the app refuses to start if one doesn't.

## Files

- `users.py`: users, tokens and company access
- `access_graph.py`: authentication and the access-controlled LangGraph pipeline
- `app.py`: Flask routes (login, chat, new conversation, logout)
- `templates/`: HTML pages

## Limitations (demo only)

- Tokens are plain text in `users.py` and are listed on the login page.
- Conversation memory is in-process (`InMemorySaver`) and is lost on restart.
- Set `SECRET_KEY` in the environment for anything beyond local use.
