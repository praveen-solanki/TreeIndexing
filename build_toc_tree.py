
"""
build_toc_tree.py
-----------------
Converts the flat heading list into a nested PageIndex-compatible JSON tree,
then optionally fills LLM summaries via Ollama / NVIDIA proxy.

All tunable constants (workers, timeouts, prompts, token limits) live in
project_paths.py — edit them there, not here.

LLM summaries are generated in parallel using as_completed() so each worker
slot is freed the moment any call finishes, not in submission order.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeoutError
from pathlib import Path

from glm_adapter import (
    build_page_text_map,
    extract_headings_with_pages,
    get_max_heading_level_from_pages,
    get_section_text,
    load_glm_pages,
)
from project_paths import (
    SUMMARY_WORKERS,
    SUMMARY_TIMEOUT_SECS,
    SUMMARY_MAX_TOKENS,
    SUMMARY_TEMPERATURE,
    SUMMARY_SYSTEM_PROMPT,
    DOC_DESC_MAX_TOKENS,
    DOC_DESC_TEMPERATURE,
    DOC_DESC_SYSTEM_PROMPT,
    DOC_DESC_SAMPLE_PAGES,
    DOC_DESC_SKIP_PAGES,
)

log = logging.getLogger(__name__)


# ── page-range assignment ──────────────────────────────────────────────────────

def assign_page_ranges(
    headings     : list[dict],
    all_pages    : list[dict],
    missing_pages: list[int] | None = None,
) -> list[dict]:
    if not headings:
        return headings

    present_max = max(p["page_num"] for p in all_pages)
    absent_max  = max(missing_pages, default=0) if missing_pages else 0
    max_page    = max(present_max, absent_max)

    for i, h in enumerate(headings):
        h["start_index"] = h["page_num"]
        if i + 1 < len(headings):
            h["end_index"] = headings[i + 1]["page_num"] - 1
        else:
            h["end_index"] = max_page
        h["end_index"] = max(h["end_index"], h["start_index"])

    return headings


# ── tree builder ───────────────────────────────────────────────────────────────

def build_tree(headings: list[dict]) -> list[dict]:
    root   : list[dict] = []
    counter              = [0]
    stack  : list[tuple[int, list]] = []

    def make_node(h: dict) -> dict:
        counter[0] += 1
        return {
            "title"      : h["title"],
            "node_id"    : f"{counter[0]:04d}",
            "start_index": h["start_index"],
            "end_index"  : h["end_index"],
            "summary"    : "",
            "nodes"      : [],
        }

    for h in headings:
        node = make_node(h)
        while stack and stack[-1][0] >= h["level"]:
            stack.pop()
        if not stack:
            root.append(node)
        else:
            stack[-1][1].append(node)
        stack.append((h["level"], node["nodes"]))

    return root


# ── LLM summarisation ──────────────────────────────────────────────────────────

def summarize_node(
    node         : dict,
    page_text_map: dict[int, str],
    llm_client,
    model        : str,
) -> str:
    """
    Call the LLM to summarise a single node.
    Returns the summary string, or empty string on any failure.
    Safe to call from a thread-pool worker.
    """
    section_text = get_section_text(
        page_text_map, node["start_index"], node["end_index"]
    )
    if not section_text.strip():
        return "(no text content found for this section)"

    user_msg = (
        f'Section title: "{node["title"]}"\n'
        f"Pages {node['start_index']}–{node['end_index']}:\n\n"
        f"{section_text}"
    )
    try:
        resp = llm_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=SUMMARY_MAX_TOKENS,
            temperature=SUMMARY_TEMPERATURE,
        )
        raw = resp.choices[0].message.content
        if raw is None:
            log.warning(f"LLM returned None content for '{node['title']}' — empty summary.")
            return ""
        return raw.strip()
    except Exception as e:
        log.warning(f"LLM summary failed for '{node['title']}': {e}")
        return ""


def _collect_all_nodes(nodes: list[dict]) -> list[dict]:
    """Flatten a nested node tree into a single list (breadth-first)."""
    result = []
    queue  = list(nodes)
    while queue:
        node = queue.pop(0)
        result.append(node)
        queue.extend(node.get("nodes", []))
    return result


def fill_summaries_parallel(
    nodes        : list[dict],
    page_text_map: dict[int, str],
    llm_client,
    model        : str,
    workers      : int = SUMMARY_WORKERS,
    timeout_secs : int = SUMMARY_TIMEOUT_SECS,
) -> None:
    """
    Fill 'summary' field for every node in the tree using a thread pool.

    - All nodes (across all depth levels) are submitted simultaneously.
    - Up to `workers` LLM calls run in parallel.
    - Iterates with as_completed() — each worker slot is freed the moment
      any call finishes, not blocked waiting on slow submission-order futures.
    - Each individual call is capped at `timeout_secs` seconds.
    - On timeout OR any exception the node falls back to empty string "".
    - Generation always continues — one bad node never blocks the rest.
    """
    all_nodes = _collect_all_nodes(nodes)
    total     = len(all_nodes)
    log.info(f"  Summarising {total} nodes  "
             f"({workers} workers, {timeout_secs}s timeout each)")

    def _worker(node: dict) -> tuple[dict, str]:
        return node, summarize_node(node, page_text_map, llm_client, model)

    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(_worker, node): node for node in all_nodes}

        # as_completed() yields each future the moment it finishes —
        # a slow node doesn't block progress on the rest.
        for future in as_completed(future_map):
            node = future_map[future]
            try:
                _, summary = future.result(timeout=timeout_secs)
                node["summary"] = summary
            except FutureTimeoutError:
                log.warning(
                    f"  [TIMEOUT] Summary timed out after {timeout_secs}s "
                    f"for '{node['title']}' — falling back to empty."
                )
                node["summary"] = ""
            except Exception as e:
                log.warning(
                    f"  [ERROR] Summary failed for '{node['title']}': {e} "
                    f"— falling back to empty."
                )
                node["summary"] = ""
            finally:
                completed += 1
                if completed % 10 == 0 or completed == total:
                    log.info(f"  Progress: {completed}/{total} nodes summarised")


# ── document description ───────────────────────────────────────────────────────

def generate_doc_description(
    tree         : list[dict],
    page_text_map: dict[int, str],
    llm_client,
    model        : str,
) -> str:
    """
    Generate a top-level document description by sampling real content pages.

    DOC_DESC_SKIP_PAGES (from project_paths) skips the leading TOC pages so
    the sample lands in actual document content, not the table of contents.
    DOC_DESC_SAMPLE_PAGES controls how many pages are read after the skip.
    """
    all_pages = sorted(page_text_map.keys())
    # Skip early pages (TOC) and take the next DOC_DESC_SAMPLE_PAGES pages
    # content_pages = [p for p in all_pages if p > DOC_DESC_SKIP_PAGES]
    available     = all_pages[:DOC_DESC_SAMPLE_PAGES]

    if not available:
        log.warning("No content pages found after skip — using first available pages.")
        available = all_pages[:DOC_DESC_SAMPLE_PAGES]

    sample_text = get_section_text(
        page_text_map, available[0], available[-1], max_chars=6000
    )

    toc_lines: list[str] = []
    def collect(nodes, prefix=""):
        for n in nodes:
            toc_lines.append(f"{prefix}{n['title']}")
            collect(n["nodes"], prefix + "  ")
    collect(tree)

    user_msg = (
        f"Table of contents:\n{chr(10).join(toc_lines[:40])}\n\n"
        f"Sample document content (pages {available[0]}–{available[-1]}):\n{sample_text}"
    )
    try:
        resp = llm_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": DOC_DESC_SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=DOC_DESC_MAX_TOKENS,
            temperature=DOC_DESC_TEMPERATURE,
        )
        raw = resp.choices[0].message.content
        if raw is None:
            log.warning("Doc description returned None content — returning empty.")
            return ""
        return raw.strip()
    except Exception as e:
        log.warning(f"Doc description failed: {e}")
        return ""


# ── tabular TXT output ─────────────────────────────────────────────────────────

def _flatten_for_txt(nodes: list[dict], depth: int = 0) -> list[tuple[int, int, int, str]]:
    """
    Recursively collect (level, start_index, depth, title) tuples for TXT output.
    """
    rows = []
    for node in nodes:
        rows.append((depth + 1, node["start_index"], depth, node["title"]))
        if node.get("nodes"):
            rows.extend(_flatten_for_txt(node["nodes"], depth + 1))
    return rows


def save_toc_as_txt(toc: dict, output_path: str | Path) -> None:
    """
    Save the generated TOC in tabular format:

        Generated TOC — 123 entries:
          L    Page  Title
          ─── ─────  ──────────────────────────────────────────────────────
          L1       5  1 Introduction
          L2       5    1.1 Purpose of the Document
          ...
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows  = _flatten_for_txt(toc.get("nodes", []))
    total = len(rows)

    lines = [
        f"Generated TOC — {total} entries:",
        f"  {'L':<3} {'Page':>5}  Title",
        f"  {'─'*3} {'─'*5}  {'─'*60}",
    ]

    for level, page, depth, title in rows:
        indent = "  " * depth
        lines.append(f"  L{level:<2} {page:>5}  {indent}{title}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    log.info(f"Generated TOC (TXT) → {output_path}  ({total} entries)")


# ── main entry point ───────────────────────────────────────────────────────────

def build_full_toc(
    glm_json_dir        : str,
    add_summaries       : bool = True,
    add_doc_description : bool = True,
    llm_client                 = None,
    model               : str  = "llama3",
    missing_pages       : list[int] | None = None,
    max_heading_level   : int | None = None,
) -> dict:
    """
    Full pipeline: GLM JSON directory → PageIndex TOC dict.

    Parameters
    ----------
    glm_json_dir        : path to directory of per-page GLM JSON files
    add_summaries       : call LLM for per-node summaries (parallelised)
    add_doc_description : call LLM for top-level document description
    llm_client          : Ollama / proxy client instance
    model               : model name
    missing_pages       : list of page numbers absent from GLM dir
    max_heading_level   : cap heading depth. Pass None to auto-derive from GLM.
                          NEVER pass a value sourced from GT/ground-truth.
    """
    missing_pages = missing_pages or []

    log.info(f"Loading GLM pages from: {glm_json_dir}")
    pages = load_glm_pages(glm_json_dir)
    log.info(f"  Loaded {len(pages)} page files  "
             f"(page nums: {[p['page_num'] for p in pages]})")

    if missing_pages:
        log.info(f"  Note: page(s) {missing_pages} intentionally absent "
                 f"(removed TOC page{'s' if len(missing_pages) > 1 else ''})")

    # Derive max heading level from GLM data — NEVER from GT
    if max_heading_level is None:
        max_heading_level = get_max_heading_level_from_pages(pages)
        if max_heading_level is not None:
            log.info(f"  Max heading level: {max_heading_level}  "
                     f"(auto-derived from GLM content — no GT used)")
        else:
            log.info("  Max heading level: unlimited  (no numbered headings found)")
    else:
        log.info(f"  Max heading level: {max_heading_level}  (caller-supplied)")

    headings = extract_headings_with_pages(pages, max_level=max_heading_level)
    log.info(f"  Found {len(headings)} headings")

    if not headings:
        log.warning(
            "No headings found! Verify GLM files use "
            "native_label='paragraph_title' and content starts with ## / ###"
        )

    headings = assign_page_ranges(headings, pages, missing_pages)
    tree     = build_tree(headings)
    log.info(f"  Built tree: {len(tree)} top-level nodes")

    page_text_map = build_page_text_map(pages)

    doc_description = ""
    if add_doc_description and llm_client:
        log.info("Generating document description …")
        doc_description = generate_doc_description(
            tree, page_text_map, llm_client, model
        )

    if add_summaries and llm_client:
        log.info(f"Generating node summaries in parallel "
                 f"({SUMMARY_WORKERS} workers, {SUMMARY_TIMEOUT_SECS}s timeout) …")
        fill_summaries_parallel(
            tree, page_text_map, llm_client, model,
            workers=SUMMARY_WORKERS, timeout_secs=SUMMARY_TIMEOUT_SECS,
        )
    elif add_summaries and not llm_client:
        log.warning("Summaries requested but no LLM client — skipping.")

    return {
        "doc_description": doc_description,
        "total_pages"    : max(p["page_num"] for p in pages) if pages else 0,
        "missing_pages"  : missing_pages,
        "nodes"          : tree,
    }