import json
import os
import re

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

def parse_rewrite(response_text, question):
    """
    Parses the JSON returned for prompts.query_rewrite_json_prompt_gen.
    Returns (search_query, filters); falls back to (question, {}) if the JSON is invalid.
    """
    try:
        rewritten = json.loads(response_text.strip().removeprefix('```json').removesuffix('```'))
    except json.JSONDecodeError:
        return question, {}

    query = rewritten.pop("search_query", None) or question
    filters = {key: value for key, value in rewritten.items() if value not in (None, "", "intro")}  # intro is never searched

    # stored as integers, so "2026" / "FY26" / "Q2" must become 2026 / 2026 / 2 to match
    for key in ("financial_year", "quarter", "page", "chunk_no"):
        if key in filters:
            digits = re.sub(r'\D', '', str(filters[key]))
            if digits:
                filters[key] = int(digits)
            else:
                filters.pop(key)   # not a number, so it can't match anything
    if filters.get("financial_year", 2000) < 100:
        filters["financial_year"] += 2000   # 26 -> 2026
    return query, filters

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

    question = "What did the CFO of HDFC say about the festival spend in second quarter '26?"

    # rewrite the question into a search query + chunk_tag filters (same LLM setup as pipeline.rewrite)
    llm = ChatGroq(model="qwen/qwen3.8-27b", reasoning_format="hidden", api_key=os.getenv("GROQ_API_KEY"))
    response = llm.invoke([SystemMessage(prompts.query_rewrite_json_prompt_gen(COMPANIES)), HumanMessage(question)])
    query, filters = parse_rewrite(response.content, question)
    print('rewritten: ', query, filters)

    hits = drop_intro_and_questioners(vector_search(query, 30, **filters))
    hits = attach_questions(reranker(query, hits, k=5))

    for idx, hit in enumerate(hits):
        print(f'\nChunk {idx+1}')
        print(f"rerank {hit['rerank_score']:.3f} (vec {hit['vector_score']:.3f})  "
              f"FY{hit['financial_year']} Q{hit['quarter']}  p{hit['page_number']}  "
              f"{hit['section']}  {hit['speaker']}  {hit['topic']}")
        for q_chunk in hit["question_chunks"]:
            print(f"  ^ {q_chunk['speaker']}: {q_chunk['text']}")
        print(f"  > {hit['text']}")