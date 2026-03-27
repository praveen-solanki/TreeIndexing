# GLM-PageIndex · TOC Generator & Evaluator

Generates a hierarchical Table-of-Contents tree from GLM OCR output
and evaluates it against the original (ground-truth) TOC page.

---

## Exact directory layout required

```
[workspace root]/                              ← your top-level folder
│
├── glm_pageindex/                             ← THIS REPO  (place it here)
│   ├── run_glm_pageindex.py                   ← main script
│   ├── extract_gt_toc.py
│   ├── build_toc_tree.py
│   ├── glm_adapter.py
│   ├── eval_toc.py
│   ├── project_paths.py
│   ├── requirements.txt
│   ├── .env.example
│   └── results/                              ← auto-created; outputs go here
│
├── Images_GT/
│   └── page_0004.png                         ← GT: image of removed TOC page
│
├── Json_files_GT/
│   └── page_0004.json                        ← GT: GLM JSON of removed TOC page
│
├── Md_files_GT/
│   └── page_0004.md                          ← GT: markdown of removed TOC page
│
├── PageIndex/                                ← original PageIndex repo (untouched)
│
├── Specification of Raw Data Stream/         ← other document (not used here)
│
└── Utilization of Crypto Services/
    ├── json/                                 ← GLM JSON per page  (INPUT)
    │   ├── page_0001.json
    │   ├── page_0002.json
    │   ├── page_0003.json
    │   │   (page_0004.json MISSING — it was the TOC, moved to GT)
    │   ├── page_0005.json
    │   └── … page_0014.json
    ├── markdown/
    └── Utilization of Crypto Services.pdf
```

**Important:** `glm_pageindex/` must be placed directly inside the workspace root
(alongside `Images_GT/`, `Json_files_GT/`, etc.) so that the relative paths in
`project_paths.py` resolve correctly.

---

## Setup (one time)

```bash
cd glm_pageindex

pip install -r requirements.txt

cp .env.example .env
# open .env → set:  CHATGPT_API_KEY=sk-...
```

---

## Running

### Recommended: full pipeline in one command

```bash
python run_glm_pageindex.py --all
```

This runs all three stages in sequence:
1. Parses `Json_files_GT/page_0004.json` → `results/ground_truth_toc.json`
2. Reads `Utilization of Crypto Services/json/` → `results/generated_toc.json`
3. Evaluates and prints metrics → `results/metrics.json`

---

### Stage by stage

#### Stage 1 — Build the ground-truth TOC

```bash
python run_glm_pageindex.py --extract-gt
```

Sends the OCR text of `page_0004.json` to the LLM, which extracts all TOC
entries (title, page number, nesting level) and writes:

```
results/ground_truth_toc.json
```

If GLM's markdown output is cleaner than the JSON text, add `--use-md-for-gt`:
```bash
python run_glm_pageindex.py --extract-gt --use-md-for-gt
```

To test without spending API tokens (regex fallback):
```bash
python run_glm_pageindex.py --extract-gt --no-llm   # won't work via run_glm_pageindex directly
python extract_gt_toc.py --no-llm                   # use directly
```

---

#### Stage 2 — Generate TOC from GLM output

**No LLM / free / fast — use this first to verify structure:**
```bash
python run_glm_pageindex.py --generate --no-summaries --no-doc-description --print-tree
```

This reads all 13 GLM JSON files, finds every heading (`native_label: paragraph_title`),
assigns page ranges, and writes the tree to `results/generated_toc.json`.
`--print-tree` shows the tree in the terminal immediately.

**Full run with LLM summaries:**
```bash
python run_glm_pageindex.py --generate
```

---

#### Stage 3 — Evaluate

```bash
python run_glm_pageindex.py --evaluate
```

Or run the evaluator directly with custom paths:
```bash
python eval_toc.py \
    --generated results/generated_toc.json \
    --gt        results/ground_truth_toc.json \
    --threshold 0.75 \
    --save      results/metrics.json
```

---

## All flags

| Flag | Default | Description |
|------|---------|-------------|
| `--all` | — | Run all three stages |
| `--extract-gt` | — | Stage 1: parse GT TOC page |
| `--generate` | — | Stage 2: generate TOC from GLM |
| `--evaluate` | — | Stage 3: evaluate vs GT |
| `--model` | `gpt-4o-2024-11-20` | OpenAI model |
| `--no-summaries` | off | Skip per-node LLM summaries |
| `--no-doc-description` | off | Skip document description |
| `--use-md-for-gt` | off | Parse GT from .md instead of .json |
| `--threshold` | `0.75` | Fuzzy title-match threshold for eval |
| `--print-tree` | off | Print generated tree to terminal |
| `--verbose` | off | Debug logging |

---

## Outputs

All outputs go to `glm_pageindex/results/`:

| File | Description |
|------|-------------|
| `ground_truth_toc.json` | Structured GT TOC parsed from `page_0004.json` |
| `generated_toc.json` | Generated TOC from GLM pages in PageIndex format |
| `metrics.json` | Evaluation metrics (F1, page offset, structure match, etc.) |

### generated_toc.json structure

```json
{
  "doc_description": "This document specifies ...",
  "total_pages": 14,
  "missing_pages": [4],
  "nodes": [
    {
      "title": "1 Introduction",
      "node_id": "0001",
      "start_index": 5,
      "end_index": 6,
      "summary": "Introduces the Crypto Stack ...",
      "nodes": [
        {
          "title": "1.1 Scope",
          "node_id": "0002",
          "start_index": 5,
          "end_index": 5,
          "summary": "...",
          "nodes": []
        }
      ]
    }
  ]
}
```

### metrics.json

```json
{
  "gt_entries":         18,
  "gen_entries":        17,
  "matched":            16,
  "precision":          0.941,
  "recall":             0.889,
  "f1":                 0.914,
  "avg_page_offset":    0.2,
  "exact_page_match":   0.875,
  "structure_match":    0.812,
  "hallucination_rate": 0.059
}
```

---

## How page numbering works

Page numbers in the generated TOC come directly from the **filename** of each
GLM JSON file (`page_0001.json` → page 1, `page_0014.json` → page 14).

Because `page_0004.json` is missing (it was the TOC page, moved to GT), the
gap is handled automatically: page 4 simply doesn't appear in the generated
content, but pages 5–14 keep their correct document page numbers.

This means the generated TOC's `start_index` values will match the page numbers
shown in the GT TOC directly — no offset arithmetic needed.

---

## Troubleshooting

**"GLM directory not found"**
→ Make sure `glm_pageindex/` is placed inside the workspace root (next to
  `Utilization of Crypto Services/`), not inside it.

**"No headings found"**
→ Check that GLM JSON files contain items with `native_label: "paragraph_title"`.
→ Check that heading `content` starts with `##`, `###`, etc.
→ Run with `--verbose` for page-by-page debug output.

**GT parse has wrong entries**
→ Try `--use-md-for-gt` (the markdown file may have cleaner TOC text).
→ Inspect `results/ground_truth_toc.json` and edit manually if needed.

**Low F1 score**
→ Lower `--threshold` to `0.6` to allow fuzzier title matching.
→ Check "MISSED" section — are those headings present in the GLM JSON files?
