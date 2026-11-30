"""
Access-controlled version of earnings_rag.pipeline for the web UI.

Same pipeline:  rewrite -> retrieval -> reranker -> generate   (memory per thread_id)
with company permissions enforced in code, not left to the LLM:
  - rewrite:   if any sub-query names a company the user may not query, the graph
               ends in `deny` (no search).
  - retrieval: each sub-query searches only its own company, or the user's companies
               (or the one they picked in the UI), and any hit from another company is
               dropped as a final check.
"""
import sys
import uuid
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent
ROOT = WEB_DIR.parent
sys.path.insert(0, str(WEB_DIR))   # web/users.py, regardless of the launch directory
sys.path.append(str(ROOT))         # earnings_rag package

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from users import USERS

import earnings_rag.pipeline as pipe
from earnings_rag.retrieval import (
    COMPANIES,
    drop_intro_and_questioners,
    parse_rewrite,
    vector_search_relaxed,
    plan_queries,
)

# Fail at startup, not mid-chat, if users.py names a company that has no embeddings.
for _email, _user in USERS.items():
    _unknown = set(_user["companies"]) - set(COMPANIES)
    if _unknown:
        raise ValueError(f"users.py: {_email} has unknown companies {sorted(_unknown)}; available: {COMPANIES}")


class State(pipe.State):
    allowed_companies: list[str]
    denied_company: str | None


# ---------------------------------------------------------------- auth
def authenticate(email: str, token: str):
    """Return the user's record if email and token match, else None."""
    user = USERS.get(email.strip().lower())
    if user and user["token"] == token.strip():
        return user
    return None


def new_thread_id(email: str) -> str:
    return f"{email}:{uuid.uuid4()}"


# ---------------------------------------------------------------- nodes
def rewrite(state: State):
    # The rewriter sees every company so it can recognise one the user isn't allowed;
    # access is then checked here in code.
    response = pipe.llm.invoke([
        SystemMessage(pipe.rewrite_prompt()),
        *state["messages"][-(pipe.MAX_HISTORY + 1):],
    ])
    queries, is_comparison = parse_rewrite(response.content, state["messages"][-1].content)

    asked = [q["filters"]["company"] for q in queries if q["filters"].get("company")]
    denied = sorted({c for c in asked if c not in state["allowed_companies"]})
    queries, missing = plan_queries(queries, state["filters"])  # UI-picked company wins
    return {"queries": queries, "is_comparison": is_comparison, "missing": missing,
            "denied_company": ", ".join(denied) or None}


def deny(state: State):
    allowed = ", ".join(state["allowed_companies"])
    return {"messages": [AIMessage(
        f"You don't have access to {state['denied_company']}. You can ask about: {allowed}.")]}


def search_allowed(search_query, filters, allowed):
    filters = dict(filters)
    company = filters.pop("company", None)
    companies = [company] if company else allowed

    if set(companies) == set(COMPANIES):   # no company restriction: one search
        hits = vector_search_relaxed(search_query, pipe.N_CANDIDATES, **filters)
    else:                                   # vector_search takes one company, so search each and merge
        hits = [h for c in companies for h in vector_search_relaxed(search_query, pipe.N_CANDIDATES, company=c, **filters)]
        hits = sorted(hits, key=lambda h: h["vector_score"], reverse=True)[:pipe.N_CANDIDATES]

    hits = [h for h in hits if h["company"] in allowed]   # final guard
    return drop_intro_and_questioners(hits)


def retrieval(state: State):
    allowed = state["allowed_companies"]
    return {"candidates": [search_allowed(q["search_query"], q["filters"], allowed) for q in state["queries"]]}


def source_label(n, c):
    return f"[{n}] {c['company']} FY{c['financial_year']} Q{c['quarter']} · {c['section']} · {pipe.format_speaker(c['speaker'])} · p{c['page_number']}"


def generate(state: State):
    message = pipe.generate(state)["messages"][0]
    # response_metadata is stored with the message but never sent back to the LLM
    message.response_metadata["sources"] = [source_label(n, c) for n, c in enumerate(state["chunks"], 1)]
    return {"messages": [message]}


# ---------------------------------------------------------------- graph
builder = StateGraph(State)
builder.add_node("rewrite", rewrite)
builder.add_node("deny", deny)
builder.add_node("retrieval", retrieval)
builder.add_node("reranker", pipe.reranker_chunks)
builder.add_node("generate", generate)

builder.add_edge(START, "rewrite")
builder.add_conditional_edges("rewrite", lambda s: "deny" if s["denied_company"] else "retrieval", ["deny", "retrieval"])
builder.add_edge("deny", END)
builder.add_edge("retrieval", "reranker")
builder.add_edge("reranker", "generate")
builder.add_edge("generate", END)

graph = builder.compile(checkpointer=InMemorySaver())


# ---------------------------------------------------------------- API used by app.py
def answer(email: str, question: str, thread_id: str, company: str | None = None) -> str:
    """company: optional single company picked in the UI; must be one the user can access."""
    allowed = USERS[email]["companies"]
    if company and company not in allowed:
        raise PermissionError(f"{email} cannot query {company}")
    result = graph.invoke(
        {"messages": [HumanMessage(question)],
         "filters": {"company": company} if company else {},
         "allowed_companies": allowed},
        {"configurable": {"thread_id": thread_id}},
    )
    return result["messages"][-1].content


def history(thread_id: str) -> list[dict]:
    """[{"q", "a", "sources"}] for the conversation, oldest first."""
    messages = graph.get_state({"configurable": {"thread_id": thread_id}}).values.get("messages", [])
    turns = []
    for m in messages:
        if isinstance(m, HumanMessage):
            turns.append({"q": m.content, "a": "", "sources": []})
        elif isinstance(m, AIMessage) and turns:
            turns[-1]["a"] = m.content
            turns[-1]["sources"] = m.response_metadata.get("sources", [])
    return turns
