import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # allow running as a plain script


import numpy as np
import voyageai
from dotenv import load_dotenv

from earnings_rag.paths import CHUNKS_DIR as INPUT_DIR
from earnings_rag.paths import EMBEDDINGS_DIR as STORE_DIR
from earnings_rag.paths import MANIFEST, ROOT, period_stem

load_dotenv(ROOT / ".env")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")

vo = voyageai.Client(api_key=VOYAGE_API_KEY,
                     max_retries=3)

MODEL = "voyage-context-4"
PREP_MAX_TOKENS = 600
PREP_OVERLAP_TOKENS = 100

def split_by_tokens(text, max_tokens=PREP_MAX_TOKENS, overlap=PREP_OVERLAP_TOKENS):
    """ Different split function because we're splitting only prep and not Q&A, but entire context needs to go at once.
    Splits text into windows of max_tokens tokens, each overlapping the previous one by overlap tokens."""
    offsets = vo.tokenize([text], model=MODEL)[0].offsets  # (start_char, end_char) of each token
    if len(offsets) <= max_tokens:
        return [text]

    windows = []
    for start in range(0, len(offsets) - overlap, max_tokens - overlap):
        end = min(start + max_tokens, len(offsets))
        windows.append(text[offsets[start][0]:offsets[end - 1][1]])
    return windows

manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"files": {}}

for src in sorted(INPUT_DIR.glob("*/*.json")):
    chunks = json.loads(src.read_text(encoding="utf-8"))
    # prep chunks are split into overlapping token windows; each window keeps its parent chunk's tags
    chunks = [
        {**c, "text": window}
        for c in chunks
        for window in (split_by_tokens(c["text"]) if c["chunk_tag"]["section"] == "prep" else [c["text"]])
    ]
    tags = [c["chunk_tag"] for c in chunks]

    rel = f"{src.parent.name}/{period_stem(tags[0]['financial_year'], tags[0]['quarter'])}.npz"
    out = STORE_DIR / rel
    if out.exists() and rel in manifest["files"]:
        print(f"skip  {src} (already embedded)")
        continue

    texts = [c["text"] for c in chunks]
    result = vo.contextualized_embed(
        inputs=[texts],
        model=MODEL,
        input_type="document",
        output_dimension=1024,
        enable_auto_chunking=False,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        embeddings=np.array(result.results[0].embeddings, dtype=np.float32),
        text=np.array(texts),
        company=np.array([t["company"] for t in tags]),
        financial_year=np.array([t["financial_year"] for t in tags]),
        quarter=np.array([t["quarter"] for t in tags]),
        date=np.array([t["date"] for t in tags]),
        page_number=np.array([c["page_number"] for c in chunks]),
        section=np.array([t["section"] for t in tags]),
        speaker=np.array([json.dumps(t["speaker"]) for t in tags]),
        topic=np.array([t["topic"] or "" for t in tags]),
        chunk_no=np.array([t["chunk_no"] for t in tags]),
    )

    manifest["files"][rel] = {
        "source": src.relative_to(ROOT).as_posix(),
        "company": tags[0]["company"],
        "financial_year": tags[0]["financial_year"],
        "quarter": tags[0]["quarter"],
        "n_chunks": len(texts),
        "sections": sorted({t["section"] for t in tags}),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"saved {out} ({len(texts)} chunks, {result.total_tokens} tokens)")