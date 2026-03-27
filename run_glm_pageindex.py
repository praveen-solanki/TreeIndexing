

"""
run_glm_pageindex.py
--------------------
Main pipeline entry point.

Stages
------
  1. --extract-gt   Parse GT TOC page(s) → results/ground_truth_toc.json
  2. --generate     GLM JSONs → results/generated_toc.json + results/generated_toc.txt
  3. --evaluate     Compare generated vs GT, print + save metrics

Quick commands
--------------
  python run_glm_pageindex.py --generate --no-summaries --no-doc-description --print-tree
  python run_glm_pageindex.py --all --no-summaries
  python run_glm_pageindex.py --all
  python run_glm_pageindex.py --evaluate
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from project_paths import (
    GLM_JSON_DIR,
    GT_TOC_PAGE_JSONS,
    GT_TOC_PAGE_MDS,
    GENERATED_TOC_JSON,
    GENERATED_TOC_TXT,
    GROUND_TRUTH_TOC,
    METRICS_JSON,
    REMOVED_TOC_PAGE_NUMS,
    RESULTS_DIR,
    OLLAMA_HOST,
    OLLAMA_MODEL,
)


# ── logging ────────────────────────────────────────────────────────────────────

def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )


# ── Ollama LLM client ──────────────────────────────────────────────────────────

def get_llm_client(model: str):
    """Return an OpenAI-SDK client pointed at the local Ollama server."""
    try:
        from openai import OpenAI
    except ImportError:
        logging.error("openai package missing. Run: pip install -r requirements.txt")
        sys.exit(1)

    effective_model = model if model != "gpt-4o-2024-11-20" else OLLAMA_MODEL

    try:
        urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=3)
    except Exception:
        logging.error(
            f"\nCannot reach Ollama at {OLLAMA_HOST}\n"
            "Check that the container is running:\n"
            "  docker ps | grep ollama\n"
            f"  curl {OLLAMA_HOST}/api/tags\n"
        )
        sys.exit(1)

    client = OpenAI(base_url=f"{OLLAMA_HOST}/v1", api_key="ollama")
    client._ollama_model = effective_model
    logging.info(f"Ollama ready  →  {OLLAMA_HOST}  model: {effective_model}")
    return client


# ── tree printer ───────────────────────────────────────────────────────────────

def print_tree(nodes: list, depth: int = 0) -> None:
    for n in nodes:
        pad = "  " * depth
        print(f"  {pad}[{n['node_id']}]  {n['title']}  "
              f"(p{n['start_index']}–{n['end_index']})")
        if n.get("nodes"):
            print_tree(n["nodes"], depth + 1)


# ── stage 1 ────────────────────────────────────────────────────────────────────

def run_extract_gt(args, llm_client) -> None:
    from extract_gt_toc import build_ground_truth_toc
    log = logging.getLogger("extract_gt")

    log.info("═" * 55)
    log.info("Stage 1 — Extracting GT TOC")
    log.info("═" * 55)
    log.info(f"  TOC pages   : {REMOVED_TOC_PAGE_NUMS}  "
             f"({len(REMOVED_TOC_PAGE_NUMS)} page(s))")
    log.info(f"  Source JSON : {[p.name for p in GT_TOC_PAGE_JSONS]}")
    log.info(f"  Output      : {GROUND_TRUTH_TOC}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    effective_model = getattr(llm_client, "_ollama_model", OLLAMA_MODEL) if llm_client else OLLAMA_MODEL

    build_ground_truth_toc(
        gt_page_json_paths = GT_TOC_PAGE_JSONS,
        output_path        = GROUND_TRUTH_TOC,
        gt_page_md_paths   = GT_TOC_PAGE_MDS,
        use_md             = args.use_md_for_gt,
        llm_client         = llm_client,
        model              = effective_model,
    )


# ── stage 2 ────────────────────────────────────────────────────────────────────

def run_generate(args, llm_client) -> None:
    from build_toc_tree import build_full_toc, save_toc_as_txt
    log = logging.getLogger("generate")

    log.info("═" * 55)
    log.info("Stage 2 — Generating TOC from GLM output")
    log.info("═" * 55)
    log.info(f"  GLM dir       : {GLM_JSON_DIR}")
    log.info(f"  Missing pages : {REMOVED_TOC_PAGE_NUMS}  "
             f"({len(REMOVED_TOC_PAGE_NUMS)} removed TOC page(s))")
    log.info(f"  Summaries     : {'yes' if not args.no_summaries else 'no'}")
    log.info(f"  Doc desc      : {'yes' if not args.no_doc_description else 'no'}")
    log.info(f"  Output JSON   : {GENERATED_TOC_JSON}")
    log.info(f"  Output TXT    : {GENERATED_TOC_TXT}")

    if not GLM_JSON_DIR.exists():
        log.error(f"GLM directory not found: {GLM_JSON_DIR}")
        log.error("Ensure the document folder exists one level above this repo.")
        sys.exit(1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    add_summaries   = not args.no_summaries
    add_doc_desc    = not args.no_doc_description
    client          = llm_client if (add_summaries or add_doc_desc) else None
    effective_model = getattr(client, "_ollama_model", OLLAMA_MODEL) if client else OLLAMA_MODEL

    toc = build_full_toc(
        glm_json_dir        = str(GLM_JSON_DIR),
        add_summaries       = add_summaries,
        add_doc_description = add_doc_desc,
        llm_client          = client,
        model               = effective_model,
        missing_pages       = REMOVED_TOC_PAGE_NUMS,
        max_heading_level   = None,   # always auto-derived from GLM — never GT
    )

    # Save JSON output
    with open(GENERATED_TOC_JSON, "w", encoding="utf-8") as f:
        json.dump(toc, f, indent=2, ensure_ascii=False)
    log.info(f"Generated TOC (JSON) → {GENERATED_TOC_JSON}")

    # Save tabular TXT output alongside the JSON
    save_toc_as_txt(toc, GENERATED_TOC_TXT)

    if args.print_tree:
        print("\n  Generated TOC tree:")
        print_tree(toc["nodes"])


# ── stage 3 ────────────────────────────────────────────────────────────────────

def run_evaluate(args) -> None:
    from eval_toc import evaluate
    log = logging.getLogger("evaluate")

    log.info("═" * 55)
    log.info("Stage 3 — Evaluation")
    log.info("═" * 55)
    log.info(f"  Generated : {GENERATED_TOC_JSON}")
    log.info(f"  GT        : {GROUND_TRUTH_TOC}")

    for p, label in [(GENERATED_TOC_JSON, "generated TOC"), (GROUND_TRUTH_TOC, "GT TOC")]:
        if not p.exists():
            log.error(f"File not found ({label}): {p}")
            log.error("Run the earlier stages first.")
            sys.exit(1)

    metrics = evaluate(
        generated_path = GENERATED_TOC_JSON,
        gt_path        = GROUND_TRUTH_TOC,
        threshold      = args.threshold,
        verbose        = True,
    )

    with open(METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"Metrics → {METRICS_JSON}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="GLM-PageIndex TOC generator & evaluator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_glm_pageindex.py --generate --no-summaries --no-doc-description --print-tree
  python run_glm_pageindex.py --all --no-summaries
  python run_glm_pageindex.py --all
  python run_glm_pageindex.py --evaluate
        """
    )
    p.add_argument("--all",                action="store_true", help="Run all three stages")
    p.add_argument("--extract-gt",         action="store_true", help="Stage 1: parse GT TOC page(s)")
    p.add_argument("--generate",           action="store_true", help="Stage 2: generate TOC from GLM")
    p.add_argument("--evaluate",           action="store_true", help="Stage 3: evaluate vs GT")

    p.add_argument("--model",              default=OLLAMA_MODEL)
    p.add_argument("--no-summaries",       action="store_true")
    p.add_argument("--no-doc-description", action="store_true")
    p.add_argument("--use-md-for-gt",      action="store_true",
                   help="Use .md files (Md_files_GT) instead of .json for GT parsing")

    p.add_argument("--threshold",  type=float, default=0.75)
    p.add_argument("--print-tree", action="store_true")
    p.add_argument("--verbose",    action="store_true")

    return p.parse_args()


def main():
    args = parse_args()
    setup_logging(args.verbose)
    log = logging.getLogger("main")

    run_gt   = args.all or args.extract_gt
    run_gen  = args.all or args.generate
    run_eval = args.all or args.evaluate

    if not any([run_gt, run_gen, run_eval]):
        log.error("Nothing to do. Pass one of: --all  --extract-gt  --generate  --evaluate")
        sys.exit(1)

    need_llm   = run_gt or (run_gen and not (args.no_summaries and args.no_doc_description))
    llm_client = get_llm_client(args.model) if need_llm else None

    if run_gt:
        run_extract_gt(args, llm_client)

    if run_gen:
        run_generate(args, llm_client)

    if run_eval:
        run_evaluate(args)

    log.info("All done.")


if __name__ == "__main__":
    main()