import json
import os
import re
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running as a plain script


import numpy as np
import voyageai
from dotenv import load_dotenv

from earnings_rag.paths import EMBEDDINGS_DIR as STORE_DIR
from earnings_rag.paths import MANIFEST, ROOT

load_dotenv(ROOT / ".env")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")

vo = voyageai.Client(api_key=VOYAGE_API_KEY)

MODEL = "voyage-context-4"
RERANK_MODEL = "rerank-3"
manifest = json.loads(MANIFEST.read_text())
COMPANIES = sorted({m["company"] for m in manifest["files"].values()})
# {company: ["Q3 FY2026", "Q4 FY2025", ...]} latest first; lets the rewriter resolve "latest quarter" etc.
PERIODS = {
    company: [f"Q{q} FY{fy}" for fy, q in sorted(
        {(m["financial_year"], m["quarter"]) for m in manifest["files"].values() if m["company"] == company},
        reverse=True)]
    for company in COMPANIES
}


def select_files(company=None, financial_year=None, quarter=None, section=None):
    """Pick files from the manifest alone; nothing is loaded here."""
    return [
        rel for rel, m in manifest["files"].items()
        if (company is None or m["company"] == company)
        and (financial_year is None or m["financial_year"] == financial_year)
        and (quarter is None or m["quarter"] == quarter)
        and (section is None or section in m["sections"])
    ]


def row_mask(z, section=None, date=None, page=None, speaker=None, topic=None, chunk_no=None):
    """True for the chunks of a loaded file that match every given chunk-level filter."""
    mask = np.ones(len(z["section"]), dtype=bool)
    if section:
        mask &= z["section"] == section
    if date:
        mask &= z["date"] == date
    if page:
        mask &= z["page_number"] == page
    if chunk_no:
        mask &= z["chunk_no"] == chunk_no
    if speaker:   # matches name or position, e.g. "CFO" in '[{"V Srikanth": "CFO"}]'
        mask &= np.char.find(np.char.lower(z["speaker"]), speaker.lower()) >= 0
    if topic:
        mask &= np.char.find(np.char.lower(z["topic"]), topic.lower()) >= 0
    return mask


def vector_search(query, n_candidates=50, section=None, vector_thr = 0.17, **filters):
    """
    Stage 1: returns up to n_candidates hits (with text + metadata), best first.
    filters: company, financial_year, quarter (file level), date, page, speaker, topic, chunk_no (chunk level).
    """
    file_filters = {key: filters.pop(key) for key in ("company", "financial_year", "quarter") if key in filters}
    files = select_files(section=section, **file_filters)
    if not files:
        return []

    q = np.array(vo.contextualized_embed(
        inputs=[[query]],
        model=MODEL,
        input_type="query",
        output_dimension=1024,   # must match the stored vectors
    ).results[0].embeddings[0], dtype=np.float32)

    # Score file by file, keep each file's top n as (score, file, row)
    candidates = []
    for rel in files:
        with np.load(STORE_DIR / rel) as z:          # npz reads only the keys you access
            scores = z["embeddings"] @ q             # unit vectors: dot == cosine
            scores[~row_mask(z, section=section, **filters)] = -np.inf
        for i in np.argsort(-scores)[:n_candidates]:
            if np.isfinite(scores[i]):
                candidates.append((float(scores[i]), rel, int(i)))
        del scores

    # Global top n, then read text/metadata only for those rows
    hits = []
    for score, rel, i in sorted(candidates, reverse=True)[:n_candidates]:
        with np.load(STORE_DIR / rel) as z:
            hit = {key: z[key][i].item() for key in z.files if key != "embeddings"}
        hit["speaker"] = json.loads(hit["speaker"])
        if score > vector_thr:
            hits.append({"vector_score": score, "file": rel, **hit})
    return hits



RELAXABLE_FILTERS = ("topic", "speaker")   # soft filters the rewriter may guess wrong, dropped in this order


def vector_search_relaxed(query, n_candidates=50, **filters):
    """
    vector_search, but if nothing matches, drop the soft chunk-level filters one at a time and retry,
    so a wrong guess like topic="margins" doesn't leave a query (e.g. one side of a comparison) empty.
    """
    hits = vector_search(query, n_candidates, **filters)
    for key in RELAXABLE_FILTERS:
        if hits:
            break
        if filters.pop(key, None) is not None:
            hits = vector_search(query, n_candidates, **filters)
    return hits


def reranker(query, hits, k=5):
    if not hits:
        return []

    reranking = vo.rerank(
        query=query,
        documents=[h["text"] for h in hits],
        model=RERANK_MODEL,
        top_k=k,
    )
    return [
        {**hits[r.index], "rerank_score": r.relevance_score}
        for r in reranking.results
    ]

def search(query, k=5, n_candidates=20, section=None, **filters):
    return reranker(query,
                    vector_search(query, n_candidates, section, **filters),
                    k)


# ---------------------------------------------------------------- query rewrite & conversational helpers

FILTER_KEYS = ("company", "financial_year", "quarter", "date", "page", "speaker", "section", "topic", "chunk_no")
INT_FILTERS = ("financial_year", "quarter", "page", "chunk_no")
MAX_QUERIES = 6   # cap on sub-queries per question (each costs an embedding + a rerank call)


def clean_filters(raw):
    """Drop empty / unknown filters and coerce values to the types stored in the embeddings."""
    filters = {key: value for key, value in raw.items()
               if key in FILTER_KEYS and value not in (None, "", "intro")}   # intro is never searched

    # stored as integers, so "2026" / "FY26" / "Q2" must become 2026 / 2026 / 2 to match
    for key in INT_FILTERS:
        if key in filters:
            digits = re.sub(r'\D', '', str(filters[key]))
            if digits:
                filters[key] = int(digits)
            else:
                filters.pop(key)   # not a number, so it can't match anything
    if filters.get("financial_year", 2000) < 100:
        filters["financial_year"] += 2000   # 26 -> 2026
    for key in ("company", "date", "speaker", "section", "topic"):
        if key in filters:
            filters[key] = str(filters[key]).strip()
    if "company" in filters:
        filters["company"] = filters["company"].lower()
    return filters


def parse_rewrite(response_text, question):
    """
    Parses the JSON returned for prompts.query_rewrite_json_prompt_gen.
    Returns (queries, is_comparison) where queries = [{"search_query": str, "filters": dict}, ...].
    Falls back to one query of the raw question with no filters if the JSON is invalid.
    """
    fallback = [{"search_query": question, "filters": {}}]
    text = response_text.strip()
    try:
        parsed = json.loads(text[text.find("{"):text.rfind("}") + 1])
    except json.JSONDecodeError:
        return fallback, False
    if not isinstance(parsed, dict):
        return fallback, False

    items = parsed.get("queries") if "queries" in parsed else [parsed]   # also accept a single bare query
    is_comparison = bool(parsed.get("is_comparison"))

    queries, seen = [], set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        search_query = str(item.get("search_query") or question)
        raw = {key: item.get(key) for key in FILTER_KEYS}
        # A list in a filter ("quarter": [1, 2]) means several values: split into one query per value.
        list_keys = [key for key, value in raw.items() if isinstance(value, list) and value]
        for combo in product(*(raw[key] for key in list_keys)):
            filters = clean_filters({**raw, **dict(zip(list_keys, combo))})
            key = (search_query, tuple(sorted(filters.items())))
            if key not in seen:
                seen.add(key)
                queries.append({"search_query": search_query, "filters": filters})
    return (queries or fallback), is_comparison


def with_fixed_filters(queries, fixed):
    """Apply fixed filters (they win over the rewriter's) to every query, dropping duplicates this creates."""
    out, seen = [], set()
    for q in queries:
        filters = {**q["filters"], **fixed}
        key = (q["search_query"], tuple(sorted(filters.items())))
        if key not in seen:
            seen.add(key)
            out.append({"search_query": q["search_query"], "filters": filters})
    return out


FILE_FILTERS = ("company", "financial_year", "quarter", "section")


def has_transcript(filters):
    """True if at least one transcript file matches the query's file-level filters."""
    return bool(select_files(**{key: filters[key] for key in FILE_FILTERS if key in filters}))


def describe_period(filters):
    """{"company": "tcs", "financial_year": 2025, "quarter": 1} -> 'tcs Q1 FY2025'"""
    parts = [filters.get("company"),
             f"Q{filters['quarter']}" if "quarter" in filters else None,
             f"FY{filters['financial_year']}" if "financial_year" in filters else None]
    return " ".join(p for p in parts if p) or "any transcript"


def plan_queries(queries, fixed=None, max_queries=MAX_QUERIES):
    """
    Applies fixed filters, then drops queries whose company / year / quarter has no transcript
    (they would select no files and only use up the query cap), then caps the count.
    Returns (queries to search, descriptions of the periods with no transcript).
    """
    queries = with_fixed_filters(queries, fixed or {})
    available = [q for q in queries if has_transcript(q["filters"])]
    missing = list(dict.fromkeys(describe_period(q["filters"]) for q in queries if not has_transcript(q["filters"])))
    return available[:max_queries], missing


def rerank_per_query(queries, candidates, k, min_score=0.0):
    """
    Reranks each query's candidates against its own search_query and keeps its top k,
    so every company / period asked about gets its own slots. Merged in query order, deduplicated.
    """
    chunks, seen = [], set()
    for q, hits in zip(queries, candidates):
        for hit in reranker(q["search_query"], hits, k):
            key = (hit["file"], hit["chunk_no"])
            if hit["rerank_score"] >= min_score and key not in seen:
                seen.add(key)
                chunks.append(hit)
    return chunks

def is_questioner(speaker):
    """speaker: [{name: position}]"""
    return any(position == "questioner" for person in speaker for position in person.values())

def drop_intro_and_questioners(hits):
    """Intro is always excluded; Q&A chunks spoken by a questioner are discarded before reranking."""
    return [h for h in hits
            if h["section"] != "intro" and not (h["section"] == "qa" and is_questioner(h["speaker"]))]

def question_chunks(hit):
    """Q&A chunks above a management answer, up to and including the questioner's chunk."""
    with np.load(STORE_DIR / hit["file"]) as z:
        sections, speakers, texts = z["section"], z["speaker"], z["text"]
        row = int(np.where(z["chunk_no"] == hit["chunk_no"])[0][0])

    above = []
    for j in range(row - 1, -1, -1):
        if sections[j] != "qa":
            break
        speaker = json.loads(speakers[j])
        above.insert(0, {"speaker": speaker, "text": str(texts[j])})
        if is_questioner(speaker):
            break
    return above

def attach_questions(hits):
    """Prep chunks stay as they are; Q&A management answers get the question asked before them."""
    return [{**hit, "question_chunks": question_chunks(hit) if hit["section"] == "qa" else []} for hit in hits]


if __name__ == "__main__":
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_groq import ChatGroq

    from earnings_rag.llm import prompts

    from datetime import date

    question = "Compare what the CFOs of HDFC and TCS said about margins in Q3 FY26"

    # rewrite the question into search queries + chunk_tag filters (same LLM setup as pipeline.rewrite)
    llm = ChatGroq(model="qwen/qwen3.8-27b", reasoning_format="hidden", api_key=os.getenv("GROQ_API_KEY"))
    system_prompt = prompts.query_rewrite_json_prompt_gen(COMPANIES, PERIODS, date.today().isoformat())
    response = llm.invoke([SystemMessage(system_prompt), HumanMessage(question)])
    queries, is_comparison = parse_rewrite(response.content, question)
    queries, missing = plan_queries(queries)
    print('rewritten: ', queries, 'comparison:', is_comparison, 'no transcript:', missing)

    candidates = [drop_intro_and_questioners(vector_search_relaxed(q["search_query"], 30, **q["filters"])) for q in queries]
    hits = attach_questions(rerank_per_query(queries, candidates, k=3))

    for idx, hit in enumerate(hits):
        print(f'\nChunk {idx+1}')
        print(f"rerank {hit['rerank_score']:.3f} (vec {hit['vector_score']:.3f})  {hit['company']}  "
              f"FY{hit['financial_year']} Q{hit['quarter']}  p{hit['page_number']}  "
              f"{hit['section']}  {hit['speaker']}  {hit['topic']}")
        for q_chunk in hit["question_chunks"]:
            print(f"  ^ {q_chunk['speaker']}: {q_chunk['text']}")
        print(f"  > {hit['text']}")
