
"""
extract_gt_toc.py
-----------------
Reads the original TOC page(s) from Json_files_GT_<doc>/ and uses an LLM
(via Ollama) to parse them into a structured ground-truth TOC JSON.

Supports single-page and multi-page TOCs — all GT pages are concatenated
before being sent to the LLM.

Usage
-----
  python extract_gt_toc.py
  python extract_gt_toc.py --use-md
  python extract_gt_toc.py --no-llm
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import urllib.request
from pathlib import Path
from project_paths import PARSE_SYSTEM_PROMPT, PARSE_MAX_TOKENS, PARSE_TEMPERATURE, ENABLE_THINKING
from dotenv import load_dotenv
load_dotenv()

log = logging.getLogger(__name__)


# ── level from section number ──────────────────────────────────────────────────

def level_from_title(title: str) -> int:
    m = re.match(r'^(\d+(?:\.\d+)*)\s', title.strip())
    if m:
        return m.group(1).count('.') + 1
    return 1


# ── raw-text extraction ────────────────────────────────────────────────────────

def extract_text_from_glm_json(json_path: Path) -> str:
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        elements = raw[0]
    elif isinstance(raw, list):
        elements = raw
    else:
        elements = [raw]

    lines = []
    for item in elements:
        if not item or not isinstance(item, dict):
            continue
        content = item.get("content")
        if content:
            lines.append(str(content).strip())

    return "\n".join(lines)


def read_md_file(md_path: Path) -> str:
    with open(md_path, encoding="utf-8") as f:
        return f.read()


def extract_text_from_gt_pages(
    json_paths: list[Path],
    md_paths  : list[Path],
    use_md    : bool = False,
) -> str:
    """
    Concatenate text from all GT TOC pages.
    Handles single-page and multi-page TOCs identically.
    """
    parts   = []
    sources = md_paths if use_md else json_paths
    reader  = read_md_file if use_md else extract_text_from_glm_json

    for path in sources:
        if not path.exists():
            log.warning(f"GT file not found, skipping: {path}")
            continue
        text = reader(path)
        if text.strip():
            parts.append(text)
            log.info(f"  Loaded GT page: {path.name}  ({len(text)} chars)")

    if not parts:
        log.error("No GT content found. Check GT directory paths in project_paths.py")
        sys.exit(1)

    return "\n\n--- (next TOC page) ---\n\n".join(parts)



def _coerce_entry_level(e: dict) -> None:
    """
    Ensure e['level'] is always a valid int ≥ 1.

    Handles every case that can come back from the LLM:
      - key missing entirely
      - "level": null  (JSON null → Python None)
      - "level": "2"   (string instead of int)
      - "level": 0     (zero / negative)
      - Any other non-int value

    Level is inferred from the section number in the title as a fallback:
      "1 Introduction"       → 1
      "1.1 Scope"            → 2
      "5.1.1 Details"        → 3
      "A Appendix"           → 1   (single appendix letter)
      "B.1 Sub-appendix"     → 2   (appendix with dot-number)
      "B.1.1 Sub-sub"        → 3
      Anything else          → 1
    """
    raw = e.get("level")

    # Fast path: already a valid int ≥ 1
    if isinstance(raw, int) and raw >= 1:
        return

    # Try to cast string integers ("2" → 2)
    if isinstance(raw, str):
        try:
            coerced = int(raw)
            if coerced >= 1:
                e["level"] = coerced
                return
        except ValueError:
            pass

    # Derive from section number in title
    title = str(e.get("title", "")).strip()

    # Numeric:  1 / 1.1 / 5.1.1
    m = re.match(r'^(\d+(?:\.\d+)*)\s', title)
    if m:
        e["level"] = m.group(1).count('.') + 1
        return

    # Appendix letter:  A / B.1 / C.2.3
    m = re.match(r'^([A-Z](?:\.\d+)*)\s', title)
    if m:
        e["level"] = m.group(1).count('.') + 1
        return

    # Final fallback
    e["level"] = 1


# ── regex fallback ─────────────────────────────────────────────────────────────

def parse_toc_heuristic(raw_text: str) -> list[dict]:
    entries = []
    pattern = re.compile(
        r'^(\s*)'
        r'([\d\.]+\s+[A-Za-z].+?)'
        r'(?:[\s\.·\-]{2,}|\s{2,})'
        r'(\d+)\s*$',
        re.MULTILINE
    )
    for m in pattern.finditer(raw_text):
        title = m.group(2).strip()
        page  = int(m.group(3))
        level = level_from_title(title)
        entries.append({"title": title, "page": page, "level": level})
    return entries


# ── flat list → nested PageIndex tree ─────────────────────────────────────────

def flat_to_pageindex_tree(entries: list[dict]) -> list[dict]:
    if not entries:
        return []

    nodes_flat = []
    for i, e in enumerate(entries):
        end_page = e["page"]
        for j in range(i + 1, len(entries)):
            if entries[j]["level"] <= e["level"]:
                end_page = entries[j]["page"] - 1
                break
            else:
                end_page = entries[j]["page"]
        end_page = max(end_page, e["page"])

        nodes_flat.append({
            "title"      : e["title"],
            "start_index": e["page"],
            "end_index"  : end_page,
            "level"      : e["level"],
            "nodes"      : [],
        })

    root  : list[dict] = []
    stack : list[tuple[int, list]] = []

    for node in nodes_flat:
        level = node.pop("level")
        while stack and stack[-1][0] >= level:
            stack.pop()
        if not stack:
            root.append(node)
        else:
            stack[-1][1].append(node)
        stack.append((level, node["nodes"]))

    return root


# ── main builder ───────────────────────────────────────────────────────────────

def parse_toc_with_llm(raw_text: str, llm_client, model: str) -> list[dict]:
    """
    Send the raw TOC text to the LLM and get back a list of parsed entries.
    Returns list of { title, page, level }.
    Falls back to heuristic parser if LLM returns empty or invalid JSON.
    """
    log.info("Sending TOC text to LLM for parsing …")

    response = llm_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": PARSE_SYSTEM_PROMPT},
            {"role": "user",   "content": f"TOC page text:\n\n{raw_text}"},
        ],
        max_tokens=PARSE_MAX_TOKENS,
        temperature=PARSE_TEMPERATURE,
    )

    content = response.choices[0].message.content.strip()

    # Strip markdown code fences if present
    content = re.sub(r'^```[a-z]*\n?', '', content)
    content = re.sub(r'\n?```$', '', content)
    content = content.strip()

    if not content:
        log.warning("LLM returned empty response — falling back to heuristic.")
        return parse_toc_heuristic(raw_text)

    # Extract JSON array even if LLM added a prose preamble
    match = re.search(r'\[', content)
    if match:
        content = content[match.start():]
        bracket_end = content.rfind(']')
        if bracket_end != -1:
            content = content[:bracket_end + 1]

    try:
        entries = json.loads(content)
    except json.JSONDecodeError as e:
        log.warning(f"LLM returned invalid JSON: {e}\nFalling back to heuristic.")
        return parse_toc_heuristic(raw_text)

    # Coerce every entry to have a valid int level ≥ 1
    for e in entries:
        _coerce_entry_level(e)

    # Filter out entries where the LLM returned null/missing page numbers
    before = len(entries)
    entries = [e for e in entries if isinstance(e.get("page"), int)]
    dropped = before - len(entries)
    if dropped:
        log.warning(f"Dropped {dropped} entries with null/missing page numbers.")

    if not entries:
        log.warning("All LLM entries had null pages — falling back to heuristic.")
        return parse_toc_heuristic(raw_text)

    return entries


def build_ground_truth_toc(
    gt_page_json_paths: list[Path],
    output_path       : str | Path,
    gt_page_md_paths  : list[Path] | None = None,
    use_md            : bool = False,
    llm_client                            = None,
    model             : str = "llama3",
) -> dict:
    """
    Parse GT TOC page(s) and write the structured ground-truth TOC JSON.

    Parameters
    ----------
    gt_page_json_paths : list of Paths to Json_files_GT_<doc>/page_000N.json
    output_path        : where to write the result
    gt_page_md_paths   : list of Paths to Md_files_GT_<doc>/page_000N.md
    use_md             : if True, read from md files instead of json
    llm_client         : Ollama client (if None, heuristic regex is used)
    model              : model name
    """
    output_path      = Path(output_path)
    gt_page_md_paths = gt_page_md_paths or []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_pages = len(gt_page_json_paths)
    log.info(f"GT TOC spans {n_pages} page(s): "
             f"{[p.name for p in gt_page_json_paths]}")

    # 1. Concatenate text from all GT TOC pages
    raw_text = extract_text_from_gt_pages(
        json_paths = gt_page_json_paths,
        md_paths   = gt_page_md_paths,
        use_md     = use_md,
    )

    # 2. Parse entries
    if llm_client:
        entries = parse_toc_with_llm(raw_text, llm_client, model)
        log.info(f"LLM parsed {len(entries)} TOC entries")
    else:
        log.warning("No LLM client — using heuristic regex parser")
        entries = parse_toc_heuristic(raw_text)
        log.info(f"Heuristic parsed {len(entries)} TOC entries")

    if not entries:
        log.error("No TOC entries found. Check the GT page content.")
        sys.exit(1)

    # 3. Print for visual verification
    print(f"\nParsed {len(entries)} GT TOC entries from {n_pages} page(s):")
    print(f"  {'L':<3} {'Page':>5}  Title")
    print(f"  {'─'*3} {'─'*5}  {'─'*50}")
    for e in entries:
        lvl    = e.get("level") or 1
        page   = e.get("page") or 0      # safety net only; nulls filtered upstream
        indent = "  " * (lvl - 1)
        print(f"  L{lvl:<2} {page:>5}  {indent}{e['title']}")

    # 4. Convert to nested PageIndex tree
    tree   = flat_to_pageindex_tree(entries)
    result = {
        "_note"       : f"Ground-truth TOC parsed from {[p.name for p in gt_page_json_paths]}",
        "source_pages": [str(p) for p in gt_page_json_paths],
        "nodes"       : tree,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    log.info(f"GT TOC written → {output_path}")
    return result
# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    from project_paths import (
        GT_TOC_PAGE_JSONS, GT_TOC_PAGE_MDS,
        GROUND_TRUTH_TOC, OLLAMA_HOST, OLLAMA_MODEL,
        REMOVED_TOC_PAGE_NUMS, PARSE_SYSTEM_PROMPT, PARSE_MAX_TOKENS, PARSE_TEMPERATURE,
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Parse GT TOC page(s) into a structured ground-truth TOC."
    )
    parser.add_argument("--use-md",  action="store_true",
                        help="Parse from .md files instead of .json")
    parser.add_argument("--no-llm",  action="store_true",
                        help="Use regex heuristic (no Ollama needed)")
    parser.add_argument("--model",   default=OLLAMA_MODEL)
    parser.add_argument("--output",  default=str(GROUND_TRUTH_TOC))
    args = parser.parse_args()

    log.info(f"GT TOC pages: {REMOVED_TOC_PAGE_NUMS}  "
             f"({len(REMOVED_TOC_PAGE_NUMS)} page(s))")

    llm_client = None
    if not args.no_llm:
        try:
            from openai import OpenAI
            urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=3)
            llm_client = OpenAI(base_url=f"{OLLAMA_HOST}/v1", api_key="ollama")
            log.info(f"Ollama ready at {OLLAMA_HOST}  model: {args.model}")
        except Exception as e:
            log.warning(f"Ollama not reachable ({e}); falling back to heuristic.")

    build_ground_truth_toc(
        gt_page_json_paths = GT_TOC_PAGE_JSONS,
        output_path        = args.output,
        gt_page_md_paths   = GT_TOC_PAGE_MDS,
        use_md             = args.use_md,
        llm_client         = llm_client,
        model              = args.model,
    )


if __name__ == "__main__":
    main()