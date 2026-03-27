"""
eval_toc.py
-----------
Evaluates a generated PageIndex TOC against the ground-truth TOC.

Usage
-----
  python eval_toc.py --generated results/generated_toc.json --gt results/ground_truth_toc.json
"""

from __future__ import annotations

import argparse
import json
from difflib import SequenceMatcher
from pathlib import Path


def title_sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def flatten_tree(nodes: list[dict], depth: int = 0) -> list[dict]:
    result = []
    for node in nodes:
        result.append({
            "title"   : node.get("title", ""),
            "page_num": node.get("start_index", node.get("page", node.get("page_num", 0))),
            "depth"   : depth,
            "node_id" : node.get("node_id", ""),
        })
        children = node.get("nodes", node.get("sub_nodes", []))
        if children:
            result.extend(flatten_tree(children, depth + 1))
    return result


def load_toc_flat(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        return flatten_tree(raw.get("nodes", []))

    if isinstance(raw, list) and raw:
        first = raw[0]
        if "start_index" in first or "nodes" in first:
            return flatten_tree(raw)
        flat = []
        for i, item in enumerate(raw):
            flat.append({
                "title"   : item.get("title", item.get("name", "")),
                "page_num": item.get("page", item.get("page_num", item.get("start_index", 0))),
                "depth"   : item.get("level", 1) - 1,
                "node_id" : str(i),
            })
        return flat

    return []


def match_entries(
    gt_flat  : list[dict],
    gen_flat : list[dict],
    threshold: float = 0.75,
) -> tuple[list[dict], list[dict], list[dict]]:
    available = list(range(len(gen_flat)))
    matched, missed = [], []

    for gt in gt_flat:
        best_sim, best_idx = 0.0, -1
        for idx in available:
            s = title_sim(gt["title"], gen_flat[idx]["title"])
            if s > best_sim:
                best_sim, best_idx = s, idx

        if best_sim >= threshold and best_idx >= 0:
            gen = gen_flat[best_idx]
            matched.append({
                "gt"         : gt,
                "gen"        : gen,
                "similarity" : best_sim,
                "page_offset": abs(gt["page_num"] - gen["page_num"]),
            })
            available.remove(best_idx)
        else:
            missed.append(gt)

    hallucinated = [gen_flat[i] for i in available]
    return matched, missed, hallucinated


def evaluate(
    generated_path: str | Path,
    gt_path       : str | Path,
    threshold     : float = 0.75,
    verbose       : bool  = True,
) -> dict:
    gen_flat = load_toc_flat(generated_path)
    gt_flat  = load_toc_flat(gt_path)

    matched, missed, hallucinated = match_entries(gt_flat, gen_flat, threshold)

    n_gt    = len(gt_flat)
    n_gen   = len(gen_flat)
    n_match = len(matched)

    precision = n_match / n_gen if n_gen else 0.0
    recall    = n_match / n_gt  if n_gt  else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    offsets      = [p["page_offset"] for p in matched]
    avg_pg       = sum(offsets) / len(offsets) if offsets else 0.0
    exact_pg     = sum(1 for o in offsets if o == 0) / n_match if n_match else 0.0
    struct_match = (
        sum(1 for p in matched if p["gt"]["depth"] == p["gen"]["depth"]) / n_match
        if n_match else 0.0
    )
    halluc_rate  = len(hallucinated) / n_gen if n_gen else 0.0

    metrics = {
        "gt_entries"        : n_gt,
        "gen_entries"       : n_gen,
        "matched"           : n_match,
        "missed"            : len(missed),
        "hallucinated"      : len(hallucinated),
        "precision"         : round(precision,    4),
        "recall"            : round(recall,       4),
        "f1"                : round(f1,            4),
        "avg_page_offset"   : round(avg_pg,        2),
        "exact_page_match"  : round(exact_pg,      4),
        "structure_match"   : round(struct_match,  4),
        "hallucination_rate": round(halluc_rate,   4),
        "coverage"          : round(recall,        4),
    }

    if verbose:
        _print_report(metrics, matched, missed, hallucinated, threshold)

    return metrics
    
def get_max_depth(toc_path: str | Path) -> int | None:
    """
    Read a PageIndex TOC JSON and return the maximum nesting depth found.

    Used by run_glm_pageindex to automatically cap the generated TOC
    at the same depth as the GT — without any manual configuration.

    Returns None if the file doesn't exist yet (GT not yet generated).

    Examples:
        GT has entries up to "2.1.18 ..."  (level 3) → returns 3
        GT has entries up to "7.1"         (level 2) → returns 2
        GT has only top-level "1", "2" ... (level 1) → returns 1
    """
    path = Path(toc_path)
    if not path.exists():
        return None

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    nodes = raw.get("nodes", []) if isinstance(raw, dict) else raw

    def _max_depth(node_list: list, current: int) -> int:
        if not node_list:
            return current
        depths = [current]
        for node in node_list:
            children = node.get("nodes", node.get("sub_nodes", []))
            if children:
                depths.append(_max_depth(children, current + 1))
        return max(depths)

    if not nodes:
        return None

    return _max_depth(nodes, 1)


def _print_report(metrics, matched, missed, hallucinated, threshold):
    sep = "─" * 68
    print(f"\n{sep}")
    print("  GLM-PageIndex  ·  TOC Evaluation Report")
    print(sep)
    print(f"  GT entries            : {metrics['gt_entries']}")
    print(f"  Generated entries     : {metrics['gen_entries']}")
    print(f"  Matched (sim≥{threshold:.0%})   : {metrics['matched']}")
    print(f"  Missed                : {metrics['missed']}")
    print(f"  Hallucinated          : {metrics['hallucinated']}")
    print(sep)
    print(f"  Precision             : {metrics['precision']:.2%}")
    print(f"  Recall                : {metrics['recall']:.2%}")
    print(f"  F1                    : {metrics['f1']:.2%}")
    print(sep)
    print(f"  Avg page offset       : {metrics['avg_page_offset']:.1f} pages")
    print(f"  Exact page matches    : {metrics['exact_page_match']:.2%}")
    print(f"  Structure match       : {metrics['structure_match']:.2%}")
    print(f"  Hallucination rate    : {metrics['hallucination_rate']:.2%}")
    print(sep)

    if matched:
        print("\n  MATCHED")
        print(f"  {'Generated':<42} {'GT':<42} {'Sim':>5}  {'PgΔ':>4}")
        print(f"  {'─'*42} {'─'*42} {'─'*5}  {'─'*4}")
        for p in matched:
            print(f"  {p['gen']['title'][:40]:<42} "
                  f"{p['gt']['title'][:40]:<42} "
                  f"{p['similarity']:>5.2f}  {p['page_offset']:>4}")

    if missed:
        print(f"\n  MISSED ({len(missed)})")
        for item in missed:
            print(f"    [p{item['page_num']:>3}]  {item['title']}")

    if hallucinated:
        print(f"\n  HALLUCINATED ({len(hallucinated)})")
        for item in hallucinated:
            print(f"    [p{item['page_num']:>3}]  {item['title']}")

    print(sep + "\n")


def main():
    from project_paths import GENERATED_TOC_JSON, GROUND_TRUTH_TOC, METRICS_JSON

    parser = argparse.ArgumentParser()
    parser.add_argument("--generated",  default=str(GENERATED_TOC_JSON))
    parser.add_argument("--gt",         default=str(GROUND_TRUTH_TOC))
    parser.add_argument("--threshold",  type=float, default=0.75)
    parser.add_argument("--save",       default=str(METRICS_JSON))
    args = parser.parse_args()

    metrics = evaluate(args.generated, args.gt, args.threshold, verbose=True)

    with open(args.save, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved → {args.save}")


if __name__ == "__main__":
    main()