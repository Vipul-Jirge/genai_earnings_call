import os
import sys
import uuid
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running as a plain script

from dotenv import load_dotenv
from langchain_core.caches import InMemoryCache
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from earnings_rag.llm import prompts
from earnings_rag.paths import ROOT
from earnings_rag.retrieval import (
    COMPANIES,
    PERIODS,
    attach_questions,
    drop_intro_and_questioners,
    parse_rewrite,
    plan_queries,
    rerank_per_query,
    vector_search_relaxed,
)

"""
RAG over earnings-call embeddings with LangGraph.

Every question:   rewrite -> retrieval -> reranker -> generate   (with conversation memory)
rewrite turns the question into one or more standalone search queries, each with its own chunk_tag
filters (JSON) -- one per company / period / ... the user asked about, so comparisons work.
retrieval searches each query and drops intro and questioner chunks; reranker keeps the top chunks
per query and attaches the question asked before each Q&A answer.

    pip install -r requirements.txt
    # GROQ_API_KEY and VOYAGE_API_KEY in .env
    python -m earnings_rag.pipeline
"""

load_dotenv(ROOT / ".env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

LLM_MODEL = "qwen/qwen3.8-27b"   # any Groq model ID works here
N_CANDIDATES = 30       # yet to configure
TOP_K = 3               # per sub-query; yet to configure
MAX_HISTORY = 5         
MIN_RERANK_SCORE = 0.1  # yet to configure

# Qwen is a thinking model; "hidden" drops the reasoning so content is just the answer
# (important for rewrite, whose output is used directly as the search query).
llm = ChatGroq(model=LLM_MODEL, reasoning_format="hidden", cache=InMemoryCache(), api_key=GROQ_API_KEY)


class State(MessagesState):
    filters: dict              # fixed filters passed to ask()
    queries: list[dict]        # [{"search_query", "filters"}]: rewrite's filters + fixed filters, one per entity
    is_comparison: bool
    missing: list[str]         # requested periods with no transcript, e.g. "tcs Q1 FY2025"
    candidates: list[list[dict]]   # vector hits per query (aligned with queries)
    chunks: list[dict]


# ---------------------------------------------------------------- nodes
def rewrite_prompt():
    return prompts.query_rewrite_json_prompt_gen(COMPANIES, PERIODS, date.today().isoformat())


def rewrite(state: State):
    question = state["messages"][-1].content
    response = llm.invoke([SystemMessage(rewrite_prompt()), *state["messages"][-(MAX_HISTORY + 1):]])
    queries, is_comparison = parse_rewrite(response.content, question)
    queries, missing = plan_queries(queries, state["filters"])  # fixed filters win
    return {"queries": queries, "is_comparison": is_comparison, "missing": missing}


def retrieval(state: State):
    return {"candidates": [
        drop_intro_and_questioners(vector_search_relaxed(q["search_query"], N_CANDIDATES, **q["filters"]))
        for q in state["queries"]
    ]}


def reranker_chunks(state: State):
    hits = rerank_per_query(state["queries"], state["candidates"], TOP_K, MIN_RERANK_SCORE)
    return {"chunks": attach_questions(hits)}

def format_speaker(speaker):
    """[{"V Srikanth": "CFO"}] -> 'V Srikanth (CFO)'"""
    return ", ".join(f"{name} ({position})" for person in speaker for name, position in person.items()) or "-"

def format_chunk(n, c):
    speaker = format_speaker(c["speaker"])
    topic = c.get("topic") or "-"
    header = f"[{n}] {c['company']} | FY{c['financial_year']} | Q{c['quarter']} | {c['section']} | {topic} | {speaker} | p{c['page_number']}"
    # Q&A answers are preceded by the question (and any clarifications) they reply to, as a transcript
    lines = [f"{format_speaker(q['speaker'])}: {q['text'].strip()}" for q in c.get("question_chunks", [])]
    lines.append(f"{speaker}: {c['text'].strip()}" if lines else c["text"].strip())
    return header + "\n" + "\n".join(lines)

def generate(state: State):
    # Chunks are added only to this call's last message, not saved in the history,
    # so memory holds just the questions and answers.
    *history, question = state["messages"]
    chunks = "\n\n".join(format_chunk(n, c) for n, c in enumerate(state["chunks"], 1)) or "(none retrieved)"
    user_msg = f"<excerpts>\n{chunks}\n</excerpts>\n\nQuestion: {question.content}"
    queries = state.get("queries") or []
    if len(queries) > 1:
        asked = "; ".join(q["search_query"] for q in queries)
        user_msg += (f"\n\n(This question covers several parts: {asked}. Answer each one"
                     f"{' and then compare them' if state.get('is_comparison') else ''}; "
                     "say which parts the excerpts don't cover.)")
    found = sorted({c["company"] for c in state["chunks"]})
    if len(found) == 1 and not any(q["filters"].get("company") for q in queries):
        user_msg += (f"\n\n(The user did not name a company. Every available company was searched and only "
                     f"{found[0]}'s transcript matched. Open with one sentence like: \"You didn't name a company, "
                     f"so I searched all of them; only {found[0]}'s transcript discusses this.\")")
    if state.get("missing"):
        user_msg += (f"\n\n(No transcript is available for: {', '.join(state['missing'])}. Say so for those parts. "
                     f"Available transcripts: {'; '.join(f'{c}: ' + ', '.join(p) for c, p in PERIODS.items())}.)")

    response = llm.invoke([SystemMessage(prompts.EARNINGS_PROMPT), *history[-MAX_HISTORY:], HumanMessage(user_msg)])
    return {"messages": [response]}


# ---------------------------------------------------------------- graph
builder = StateGraph(State)
builder.add_node("rewrite", rewrite)
builder.add_node("retrieval", retrieval)
builder.add_node("reranker", reranker_chunks)
builder.add_node("generate", generate)

builder.add_edge(START, "rewrite")
builder.add_edge("rewrite", "retrieval")
builder.add_edge("retrieval", "reranker")
builder.add_edge("reranker", "generate")
builder.add_edge("generate", END)

graph = builder.compile(checkpointer=InMemorySaver())  # memory is kept per thread_id


def ask(question, thread_id="default", **filters):
    """filters: fixed chunk_tag filters (company, financial_year, quarter, section, speaker, topic, ...), all optional."""
    result = graph.invoke(
        {"messages": [HumanMessage(question)], "filters": filters},
        {"configurable": {"thread_id": thread_id}},
    )
    return result["messages"][-1].content


if __name__ == "__main__":
    # Fixed filters apply to every sub-query and override the rewriter, so e.g. {"company": "hdfc"}
    # turns "HDFC vs TCS" into two HDFC searches. Keep empty to let the question pick companies/periods.
    filters = {}
    thread_id = str(uuid.uuid4())
    print("Ask about the earnings calls. 'new' starts a fresh conversation, 'exit' quits.\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question.lower() == "new":
            thread_id = str(uuid.uuid4())
            print("-- new conversation --\n")
            continue
        result = graph.invoke(
            {"messages": [HumanMessage(question)], "filters": filters},
            {"configurable": {"thread_id": thread_id}},
        )
        # show how the question was split and what each sub-query retrieved
        if result.get("missing"):
            print(f"  no transcript for: {', '.join(result['missing'])}")
        for q, hits in zip(result["queries"], result["candidates"]):
            print(f"  query: {q['search_query']}  {q['filters']}  ({len(hits)} candidates)")
        for n, c in enumerate(result["chunks"], 1):
            print(f"  [{n}] {c['company']} FY{c['financial_year']} Q{c['quarter']} {c['section']} "
                  f"p{c['page_number']} rerank {c['rerank_score']:.3f}")
        print(f"\nAssistant: {result['messages'][-1].content}\n")