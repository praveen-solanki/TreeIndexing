


"""
glm_adapter.py
--------------
Reads per-page GLM OCR JSON files and exposes:
  - Heading items with page numbers and heading levels
  - Full page-text map for LLM summarisation

Page numbers come from filenames (page_0001.json → 1) so gaps preserve
correct document page numbering.

Heading level inference (priority):
  1. Count dots in section number  (1 → L1, 1.1 → L2, 5.1.1 → L3)
  2. Count '#' chars in content prefix
  3. None → filtered out (unnumbered, cover titles, etc.)

Noise filtering (document-agnostic):
  - Requirement/specification IDs: [SWS_X_123], [RS_X], [ECUC_...] etc.
    Detected by generic pattern: starts with [ followed by WORD_CHARS and ]
  - Unnumbered headings before first numbered section (Disclaimer, covers)
  - Headings deeper than max_level (if specified)
"""

from __future__ import annotations

import json
import re
from pathlib import Path


# ── heading level helpers ──────────────────────────────────────────────────────

def parse_heading_level_from_hash(content: str) -> int:
    m = re.match(r'^(#{1,6})\s', content)
    return len(m.group(1)) if m else 0


def parse_heading_level_from_number(title: str) -> int | None:
    """
    Infer level from section numbering. Returns None if no number found.

    Handles:
        "1 Introduction"              → 1
        "1.1 Purpose"                 → 2
        "5.1.1 Synchronous Mode"      → 3
        "A Appendix"                  → 1  (single letter appendix)
        "A.1 Sub-appendix"            → 2
        "AUTOSAR"                     → None
    """
    # Numeric: 1 / 1.1 / 1.1.1
    m = re.match(r'^(\d+(?:\.\d+)*)\s', title.strip())
    if m:
        return m.group(1).count('.') + 1

    # Appendix letter: A / B.1 / C.2.3
    m = re.match(r'^([A-Z](?:\.\d+)*)\s', title.strip())
    if m:
        return m.group(1).count('.') + 1

    return None


def get_heading_level(content: str) -> int | None:
    """
    Return heading level from section numbering ONLY.
    Returns None for anything without a recognisable section number
    (cover titles, unnumbered headings, etc.) — caller decides what to do.
    """
    clean = re.sub(r'^#{1,6}\s+', '', content).strip()
    return parse_heading_level_from_number(clean)


def clean_heading_text(content: str) -> str:
    return re.sub(r'^#{1,6}\s+', '', content).strip()


def is_heading_item(item: dict) -> bool:
    return item.get("native_label") in {
        "paragraph_title",
        "section_title",
        "title",
    }


# Maps GLM native_label → heading level when no section number is present.
# Used as a fallback when skip_unnumbered=False so that nesting is preserved
# instead of collapsing everything to level 1.
_NATIVE_LABEL_LEVEL: dict[str, int] = {
    "title"           : 1,   # document/chapter title → top level
    "section_title"   : 2,   # named section → second level
    "paragraph_title" : 3,   # named paragraph → third level
}


# ── generic noise filters ──────────────────────────────────────────────────────

# Matches requirement/specification IDs used in standards documents:
#   [SWS_RDS_10476]   [RS_Main_00123]   [ECUC_Cfg_001]   [BSW_00345]
#   [SWS_CORE_13003]  [ISO_26262_001]
# Rule: starts with '[', contains at least one '_', ends with ']'
# This is document-agnostic — works for any standards body naming convention.
_SPEC_ID_RE = re.compile(r'^\[[A-Z][A-Z0-9]*(?:_[A-Z0-9][A-Za-z0-9]*)+\]')

# Also filter inline references like "Note to [SWS_RDS_10568]:"
_NOTE_REF_RE = re.compile(r'^Note\s+to\s+\[')

# Filter figure/table captions that GLM sometimes labels as headings
_CAPTION_RE = re.compile(r'^(?:Figure|Table|Listing|Example)\s+\d')


def is_body_noise(title: str) -> bool:
    """
    Generic filter for content that looks like a heading to GLM
    but is NOT a TOC-level structural entry.

    Covers — without being document-specific:
      - Specification/requirement IDs:  [SWS_X_123], [RS_X_456]
      - Note references:                Note to [SWS_...]
      - Figure/table captions:          Figure 3.1, Table 5-2
    """
    return bool(
        _SPEC_ID_RE.match(title)
        or _NOTE_REF_RE.match(title)
        or _CAPTION_RE.match(title)
    )


# ── page-number from filename ──────────────────────────────────────────────────

def page_num_from_filename(filename: str) -> int | None:
    stem = Path(filename).stem
    m = re.search(r'(\d+)$', stem)
    return int(m.group(1)) if m else None


# ── loading ────────────────────────────────────────────────────────────────────

def load_glm_pages(glm_json_dir: str | Path) -> list[dict]:
    """
    Load all per-page GLM JSON files. Page numbers come from filenames.

    Returns list sorted by page_num:
        { "page_num": int, "filename": str, "elements": list[dict] }
    """
    directory = Path(glm_json_dir)
    if not directory.exists():
        raise FileNotFoundError(f"GLM JSON directory not found: {glm_json_dir}")

    json_files = sorted(directory.glob("*.json"))
    if not json_files:
        raise ValueError(f"No .json files found in: {glm_json_dir}")

    pages = []
    for fpath in json_files:
        page_num = page_num_from_filename(fpath.name)
        if page_num is None:
            page_num = len(pages) + 1

        with open(fpath, encoding="utf-8") as f:
            raw = json.load(f)

        if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], list):
            elements = raw[0]
        elif isinstance(raw, list):
            elements = raw
        else:
            elements = [raw]

        pages.append({
            "page_num": page_num,
            "filename": fpath.name,
            "elements": elements,
        })

    pages.sort(key=lambda p: p["page_num"])
    return pages


# ── heading extraction ─────────────────────────────────────────────────────────

def extract_headings_with_pages(
    pages          : list[dict],
    skip_unnumbered: bool = True,
    max_level      : int | None = None,
) -> list[dict]:
    """
    Walk all pages and collect structural heading items.

    Parameters
    ----------
    pages           : loaded GLM pages
    skip_unnumbered : if True (default), drop headings with no recognisable
                      section number (e.g. cover titles, unnumbered preambles).
                      If False, assign level via native_label hierarchy
                      (title→1, section_title→2, paragraph_title→3) so that
                      nesting is preserved rather than collapsed to level 1.
    max_level       : if set, ignore headings deeper than this level.
                      Must be derived from the GLM output itself using
                      get_max_heading_level_from_pages(), never from GT data.

    Returns list of:
        { "title": str, "level": int, "page_num": int }
    """
    headings = []
    for page in pages:
        for item in page["elements"]:
            if not item or not isinstance(item, dict):
                continue
            raw_content = item.get("content")
            if raw_content is None:
                continue
            content = str(raw_content).strip()
            if not content:
                continue

            if not is_heading_item(item):
                continue

            level = get_heading_level(content)

            if level is None:
                if skip_unnumbered:
                    continue
                else:
                    # Use native_label hierarchy to preserve nesting depth
                    # instead of blindly collapsing everything to level 1.
                    level = _NATIVE_LABEL_LEVEL.get(
                        item.get("native_label", ""), 1
                    )

            title = clean_heading_text(content)

            # Generic noise filter — document-agnostic
            if is_body_noise(title):
                continue

            # Depth cap — must be derived from GLM output, never from GT
            if max_level is not None and level > max_level:
                continue

            if title:
                headings.append({
                    "title"   : title,
                    "level"   : level,
                    "page_num": page["page_num"],
                })

    return headings


def get_max_heading_level_from_pages(
    pages          : list[dict],
    skip_unnumbered: bool = True,
) -> int | None:
    """
    Scan GLM pages and return the deepest heading level actually present
    in the document content (NOT from GT).

    This is the correct way to cap heading depth — derived entirely from
    the GLM OCR output so GT is never consulted during generation.

    Returns None if no numbered headings are found at all.

    Examples:
        Document has 1 / 1.1 / 1.1.1 entries → returns 3
        Document has only 1 / 2 / 3 entries   → returns 1
        No headings found                      → returns None
    """
    max_level: int | None = None

    for page in pages:
        for item in page["elements"]:
            if not item or not isinstance(item, dict):
                continue
            raw_content = item.get("content")
            if raw_content is None:
                continue
            content = str(raw_content).strip()
            if not content:
                continue

            if not is_heading_item(item):
                continue

            level = get_heading_level(content)
            if level is None:
                if skip_unnumbered:
                    continue
                else:
                    level = _NATIVE_LABEL_LEVEL.get(
                        item.get("native_label", ""), 1
                    )

            title = clean_heading_text(content)
            if is_body_noise(title):
                continue

            if max_level is None or level > max_level:
                max_level = level

    return max_level


# ── page text map ──────────────────────────────────────────────────────────────

def build_page_text_map(pages: list[dict]) -> dict[int, str]:
    result: dict[int, str] = {}
    for page in pages:
        texts = [
            str(item.get("content", "")).strip()
            for item in page["elements"]
            if item and isinstance(item, dict) and item.get("content")
        ]
        result[page["page_num"]] = "\n".join(texts)
    return result


def get_section_text(
    page_text_map: dict[int, str],
    start_page   : int,
    end_page     : int,
    max_chars    : int = 12_000,
) -> str:
    parts = [
        page_text_map[p]
        for p in range(start_page, end_page + 1)
        if p in page_text_map
    ]
    full = "\n\n".join(parts)
    return full[:max_chars] + "\n…[truncated]" if len(full) > max_chars else full