import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("KRB_DATA", ROOT / "data"))  # override for sandbox runs
RAW = DATA / "raw"
PDF_DIR = DATA / "pdf"
MANUAL_DIR = DATA / "manual"
PAGES_DIR = DATA / "pages"  # rendered page images
PARSED_DIR = DATA / "parsed"  # per-page text from each parser
INDEX_DIR = DATA / "index"  # embeddings / sparse indexes
RESULTS = Path(os.environ.get("KRB_RESULTS", ROOT / "results"))
