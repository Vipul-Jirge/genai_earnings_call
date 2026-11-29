"""Writes one compact .txt per call into eval/corpus/ for writing eval queries.
Ids look like hdfc_FY26_Q1_003; eval/queries/*.json reference these ids, so keep the format."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from earnings_rag.paths import CHUNKS_DIR as INPUT_DIR  # noqa: E402
from earnings_rag.paths import ROOT  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "corpus"


def to_compact(chunks):
    t = chunks[0]["chunk_tag"]
    prefix = f'{t["company"]}_FY{str(t["financial_year"])[-2:]}_Q{t["quarter"]}'
    lines = []
    for c in chunks:
        tag = c["chunk_tag"]
        spk = "; ".join(f"{n} ({r})" for d in tag["speaker"] or [] for n, r in d.items())
        cid = f'{prefix}_{tag["chunk_no"]:03d}'
        text = " ".join(c["text"].split())  # collapse newlines so each chunk stays on one line
        lines.append(f'[{cid}] p{tag["page"]} | {tag["section"]} | {spk or "-"} | {text}')
    header = f'company={t["company"]} FY={t["financial_year"]} Q={t["quarter"]} call_date={t["date"]} id_prefix={prefix}'
    return prefix, f"<document {header}>\n" + "\n".join(lines) + "\n</document>\n"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for src in sorted(INPUT_DIR.glob("*/*.json")):
        with open(src, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        if not chunks:
            print(f"skip (empty): {src}")
            continue
        prefix, doc = to_compact(chunks)
        out = OUTPUT_DIR / f"{prefix}.txt"
        out.write_text(doc, encoding="utf-8")
        print(f"{src.relative_to(ROOT)} -> {out.relative_to(ROOT)} ({len(chunks)} chunks)")


if __name__ == "__main__":
    main()
