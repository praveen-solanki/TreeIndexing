
from pathlib import Path

DOCUMENT_NAME         = "TroubleShooting Manual_IndraDrive upto MPx08 [Ed 08]"
REMOVED_TOC_PAGE_NUMS = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]

# DOCUMENT_NAME         = "General Specification of Transformers"
# REMOVED_TOC_PAGE_NUMS = [4, 5, 6]

MAX_HEADING_LEVEL     = None   # None = auto-derive from GLM data (recommended)

# ══════════════════════════════════════════════════════════════════════════════
# PATHS  (derived — do not edit)
# ══════════════════════════════════════════════════════════════════════════════
 
REPO_ROOT   = Path(__file__).parent.resolve()
WORKSPACE   = REPO_ROOT.parent
_doc_suffix = DOCUMENT_NAME.replace(" ", "_")
 
GLM_JSON_DIR = WORKSPACE / DOCUMENT_NAME / "json"
GLM_MD_DIR   = WORKSPACE / DOCUMENT_NAME / "markdown"
 
GT_JSON_DIR  = WORKSPACE / f"Json_files_GT_{_doc_suffix}"
GT_MD_DIR    = WORKSPACE / f"Md_files_GT_{_doc_suffix}"
GT_IMAGE_DIR = WORKSPACE / f"Images_GT_{_doc_suffix}"
 
GT_TOC_PAGE_JSONS = [GT_JSON_DIR  / f"page_{n:04d}.json" for n in REMOVED_TOC_PAGE_NUMS]
GT_TOC_PAGE_MDS   = [GT_MD_DIR    / f"page_{n:04d}.md"   for n in REMOVED_TOC_PAGE_NUMS]
GT_TOC_PAGE_IMGS  = [GT_IMAGE_DIR / f"page_{n:04d}.png"  for n in REMOVED_TOC_PAGE_NUMS]
 
GT_TOC_PAGE_JSON  = GT_TOC_PAGE_JSONS[0]
GT_TOC_PAGE_MD    = GT_TOC_PAGE_MDS[0]
GT_TOC_PAGE_IMG   = GT_TOC_PAGE_IMGS[0]
 
RESULTS_DIR        = REPO_ROOT / "results"
GENERATED_TOC_JSON = RESULTS_DIR / "generated_toc.json"
GENERATED_TOC_TXT  = RESULTS_DIR / "generated_toc.txt"
GROUND_TRUTH_TOC   = RESULTS_DIR / "ground_truth_toc.json"
METRICS_JSON       = RESULTS_DIR / "metrics.json"
 
# ══════════════════════════════════════════════════════════════════════════════
# OLLAMA / NVIDIA PROXY
# ══════════════════════════════════════════════════════════════════════════════
 
OLLAMA_HOST  = "http://localhost:11435"
OLLAMA_MODEL = "meta/llama-3.3-70b-instruct"   # change to your model if different
API_KEY = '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'
 
# Set to False for structured JSON tasks (TOC parsing, summaries).
# True causes NVIDIA thinking models to return content=None, breaking .strip().
ENABLE_THINKING = True
 
# ══════════════════════════════════════════════════════════════════════════════
# PARALLEL SUMMARY SETTINGS  (build_toc_tree.py)
# ══════════════════════════════════════════════════════════════════════════════
 
# Number of parallel threads hitting the NVIDIA API simultaneously.
# 8 was fine for local Ollama. For a hosted API, 16-20 is safe before
# you risk hitting rate limits (429s). Beyond 20 is risky.
SUMMARY_WORKERS      = 64
 
# Seconds before a single LLM summary call is abandoned and falls back to "".
# 60s is too generous for a hosted API — fail fast and free the worker slot.
SUMMARY_TIMEOUT_SECS = 30
 
# ══════════════════════════════════════════════════════════════════════════════
# LLM CALL PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
 
# --- TOC parsing (extract_gt_toc.py) ---
# Deterministic JSON extraction — temperature must stay 0.
PARSE_MAX_TOKENS  = 4096
PARSE_TEMPERATURE = 0.0
 
# --- Node summaries (build_toc_tree.py) ---
# 200 was too tight for dense technical content; 350 gives breathing room.
SUMMARY_MAX_TOKENS  = 512
SUMMARY_TEMPERATURE = 0.2
 
# --- Document description (build_toc_tree.py) ---
DOC_DESC_MAX_TOKENS  = 512
DOC_DESC_TEMPERATURE = 0.2
 
# How many pages to sample for the document-level description.
# For this doc the first ~24 pages are TOC — skip them, land in real content.
DOC_DESC_SAMPLE_PAGES = 10   # number of pages to read
DOC_DESC_SKIP_PAGES   = 0 #len(REMOVED_TOC_PAGE_NUMS)  # auto-skips the TOC pages
 
# ══════════════════════════════════════════════════════════════════════════════
# PROMPTS
# ══════════════════════════════════════════════════════════════════════════════
 
# --- TOC parsing prompt ---
PARSE_SYSTEM_PROMPT = """\
You are a precise document parser. Extract every entry from the Table of Contents text provided.
 
Rules:
1. Each entry must have:
   - "title" : exact section title including its number (e.g. "6.1 Configuration in Modules")
   - "page"  : the page number shown in the TOC (integer)
2. Do NOT include a "level" field — it will be computed automatically.
3. Ignore decorative elements: dots/dashes used as leaders, page headers/footers, separators.
4. If a line has no page number, skip it.
5. Process ALL pages — the separator "--- (next TOC page) ---" just means the TOC continues.
6. Copy section numbers EXACTLY as they appear on the page.
   Do NOT renumber, reorder, or invent section numbers.
   If the TOC shows "8.3.4 Class: Foo", output "8.3.4 Class: Foo", not "8.4 Class: Foo".
7. Output ONLY valid JSON — no explanation, no markdown fences, no preamble.
 
Output format:
[
  {"title": "1 Introduction",          "page": 5},
  {"title": "1.1 Scope",               "page": 5},
  {"title": "2 Overview",              "page": 7},
  {"title": "2.1.1 Component Details", "page": 8}
]"""
 
# --- Node summary prompt ---
SUMMARY_SYSTEM_PROMPT = (
    "You are a precise technical document analyst. "
    "Write a single concise paragraph (2-3 sentences max) summarising "
    "what the given document section covers. "
    "Be factual; do not speculate beyond the text provided. "
    "If the provided text ends with '…[truncated]', you are seeing a partial "
    "section — summarise only what is provided, do not speculate about what may follow."
)
 
# --- Document description prompt ---
DOC_DESC_SYSTEM_PROMPT = (
    "You are a technical document analyst. "
    "Write a single paragraph (3-5 sentences) describing the overall document: "
    "its purpose, audience, and main topics covered."
)
 