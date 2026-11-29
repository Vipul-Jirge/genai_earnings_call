import os
import uuid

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
    attach_questions,
    drop_intro_and_questioners,
    parse_rewrite,
    reranker,
    vector_search,
)

"""
RAG over earnings-call embeddings with LangGraph.

Every question:   rewrite -> retrieval -> reranker -> generate   (with conversation memory)
rewrite turns the question into a standalone search query + chunk_tag filters (JSON).
retrieval drops intro and questioner chunks; reranker attaches the question asked before each Q&A answer.

    pip install -r requirements.txt
    # GROQ_API_KEY and VOYAGE_API_KEY in .env
    python -m earnings_rag.pipeline
"""

load_dotenv(ROOT / ".env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

LLM_MODEL = "qwen/qwen3.8-27b"   # any Groq model ID works here
N_CANDIDATES = 30       # yet to configure
TOP_K = 3               # yet to configure
MAX_HISTORY = 5         
MIN_RERANK_SCORE = 0.1  # yet to configure

# Qwen is a thinking model; "hidden" drops the reasoning so content is just the answer
# (important for rewrite, whose output is used directly as the search query).
llm = ChatGroq(model=LLM_MODEL, reasoning_format="hidden", cache=InMemoryCache(), api_key=GROQ_API_KEY)


class State(MessagesState):
    search_query: str
    filters: dict          # fixed filters passed to ask()
    search_filters: dict   # filters used for this question: rewrite's filters + fixed filters
    chunks: list[dict]


# ---------------------------------------------------------------- nodes
def rewrite(state: State):
    question = state["messages"][-1].content
    system_prompt = prompts.query_rewrite_json_prompt_gen(COMPANIES)
    response = llm.invoke([SystemMessage(system_prompt), *state["messages"][-(MAX_HISTORY + 1):]])
    search_query, filters = parse_rewrite(response.content, question)
    return {"search_query": search_query, "search_filters": {**filters, **state["filters"]}}  # fixed filters win


def retrieval(state: State):
    hits = vector_search(state["search_query"], N_CANDIDATES, **state["search_filters"])
    return {"chunks": drop_intro_and_questioners(hits)}


def reranker_chunks(state: State):
    hits = reranker(state["search_query"], state["chunks"], TOP_K)
    return {"chunks": attach_questions([h for h in hits if h["rerank_score"] >= MIN_RERANK_SCORE])}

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
    filters = {"company": "hdfc"}     # edit or empty this to search everything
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
        print(f"\nAssistant: {ask(question, thread_id, **filters)}\n")