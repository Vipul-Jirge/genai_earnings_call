"""Project paths, resolved from this file so scripts work from any launch directory."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

RAW_DIR = DATA_DIR / "01_raw"                # {company}/fy26_q1.pdf
PARSED_DIR = DATA_DIR / "02_parsed"          # {company}/fy26_q1.json
CHUNKS_DIR = DATA_DIR / "03_chunks"          # {company}/fy26_q1.json
EMBEDDINGS_DIR = DATA_DIR / "04_embeddings"  # {company}/fy26_q1.npz
MANIFEST = EMBEDDINGS_DIR / "manifest.json"

CHUNKS_V1_EXPERIMENTAL_DIR = DATA_DIR / "03_chunks_v1_experimental"


def period_stem(financial_year: int, quarter: int) -> str:
    """(2026, 1) -> 'fy26_q1'"""
    return f"fy{financial_year % 100:02d}_q{quarter}"


def parse_period(file_name: str) -> tuple[int, int]:
    """'fy26_q1.json' -> (2026, 1)"""
    match = re.fullmatch(r"fy(\d{2})_q([1-4])", Path(file_name).stem)
    if not match:
        raise ValueError(f"expected a name like fy26_q1.<ext>, got {file_name!r}")
    return 2000 + int(match.group(1)), int(match.group(2))
