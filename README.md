# MathCogBench

A benchmark dataset of junior-high-school math problems annotated with knowledge-graph reasoning subgraphs, together with the evaluation scripts for four tasks.

## Layout

```
dataset/           2,015 problem files (*.json), one problem per file
KG/P2-MA.json      817 relation records -> 815 edges (39 nodes)
KG/knowledges.json knowledge-point code table (494 entries, 39 for P2-MA)

Knowledge_Tagging.py            Task 1: three-level knowledge annotation
Problem_Solving.py              Task 2: solution generation
Problem_Solving_Evaluation.py   Task 2: solution evaluation
Error_Detection_Generate.py     Task 3: student error-sample generation
Error_Detection.py              Task 3: error localization and attribution
Question_Generation.py          Task 4: question generation from annotations
Question_Generation_Evaluation.py  Task 4: generated-question evaluation
```

## Dataset (`dataset/*.json`)

```json
{
  "id": "32-hex-char id",
  "question": "problem statement (LaTeX in $$...$$, options as A./B./C./D. lines)",
  "annotation": [
    {
      "subgraph": [
        {
          "source_id": "P2-MAK010201",
          "source": "一元一次方程",
          "relation": "自相关",
          "target": "一元一次方程",
          "target_id": "P2-MAK010201",
          "indicator": "掌握解一元一次方程的步骤，会利用等式的性质解一元一次方程",
          "directed": true,
          "edge_id": 133
        }
      ],
      "reasoning_steps": ["one step per edge in subgraph"],
      "result": "final answer and supplementary explanation"
    }
  ]
}
```

- 2,015 problems, each with exactly one annotation.
- `subgraph` uses 1-4 edges (1: 363, 2: 883, 3: 539, 4: 230); `reasoning_steps` has the same length.
- 4,666 edge instances in total, covering 454 of the 815 KG edges and all 39 knowledge points.

## Knowledge Graph (`KG/`)

- Nodes: 39 junior-high math knowledge points with 12-char codes `P2-MAK` + 6 digits (domain / topic / index), e.g. `P2-MAK010101` = 有理数.
- Records in `KG/P2-MA.json`: `{"head": [name, code], "relation": [type, indicator_text], "tail": [name, code], "indicator": "A1-1"}`.
- 10 relation types: 自相关 (640, self-loop), 应用实践 (75), 推理论证 (21), 建模构建 (19, undirected), 整体与部分 (16), 比较对比 (15, undirected), 扩展延伸 (10), 转化迁移 (8), 实例化 (6), 等价表述 (5).
- `edge_id` (0-814) is not stored in `P2-MA.json`; it is derived in record order by deduplicating on `(head_code, tail_code, relation, indicator_text.strip())`, with endpoints sorted ascending for undirected types (`比较对比`, `建模构建`). 817 records collapse to 815 edges (`edge_id` 135 and 734 each merge two records).
- Every `edge_id` in `dataset/` refers to the corresponding edge in the KG.

## Tasks and scripts

All scripts share the same conventions:

- Scripts live in the repository root and read `dataset/` (and `KG/` where needed) by default; results are written next to the scripts (`results/` for evaluation outputs).
- Every script runs from the command line; run with `--help` for the full option list and `--dry-run` to inspect prompts / statistics without API calls.
- Model calls go through an OpenAI-compatible interface. The model name, base URL and API key are placeholders (`TBD`) at the top of each script and can also be supplied on the command line.
- Long runs are resumable: completed items are detected from the output file and skipped on rerun; failures are written to a separate `*.errors.jsonl` file.
- Thinking mode is declared explicitly and disabled by default (`--thinking` enables it).

### Task 1 — Knowledge Tagging

**`Knowledge_Tagging.py`** — three-stage structured annotation of a question, one model call per stage with no shared context:

1. Select the relevant knowledge-point nodes from all 39 nodes.
2. Select cognitive relations (triples) whose endpoints are both in the selected node set.
3. Select the learning performance indicators (`edge_id`) attached to the selected relations.

- A stage with a single candidate is auto-selected without calling the model.
- Repeated invalid selections fall back to a deterministic random pick (marked in the output).
- Results record each stage's selection, latency and token usage; a triple index (`triple_index.json`) is exported alongside the results.
- Typical use: `python Knowledge_Tagging.py --dry-run` to check retrieval and prompts, then `python Knowledge_Tagging.py --workers 8` for a full run.

### Task 2 — Problem_Solving

**`Problem_Solving.py`** — given a question, produce a full solution as plain text in one call.

- Two hint settings: `none` (question only) and `given` (question plus the annotated knowledge subgraph; leaks information and is for comparison only).
- Output includes the generated solution and the reference text (annotation `reasoning_steps` + `result`).

**`Problem_Solving_Evaluation.py`** — evaluate generated solutions.

- Automatic metrics: ROUGE-1/2/L and BLEU-4 against the reference text.
- LLM judge subtasks: correctness pass/fail, cognitive-structure score (0/1/2), and pairwise comparison between the original reference and the generated solution (A/B position randomized).
- Empty or too-short outputs stay in the denominator and are scored as failures.
- Outputs per-item results, a summary JSON and an errors file under `results/`.

Typical flow: `python Problem_Solving.py --workers 8` then `python Problem_Solving_Evaluation.py`.

### Task 3 — Error Detection

**`Error_Detection_Generate.py`** — build student error samples for the detection task.

- Enumerates `(question, edge, error type)` combinations, where the error type is one of recall failure, conceptual gap, procedural error, transfer deficit.
- Applies conservative rule filtering and class balancing (equal counts per type, every edge covered).
- Two-stage generation: design the concrete error at the given step (teacher view), then write the student self-report (student view), with quality checks and evidence alignment.
- Outputs `student.jsonl` (with a `plan.jsonl` enumeration audit file; failures in `student.errors.jsonl`).

**`Error_Detection.py`** — diagnose student samples.

- Stage 1 locates the earliest erroneous relation; stage 2 classifies its error type (chained on stage 1's selection).
- Outputs per-sample records and prints localization accuracy, type accuracy, conditional accuracy, per-type breakdown and a confusion matrix.

Typical flow: `python Error_Detection_Generate.py --dry-run`, then generate samples, then `python Error_Detection.py`.

### Task 4 — Question Generation

**`Question_Generation.py`** — reverse task: given an annotation, generate a new question stem in one call.

- Three information scopes: `nodes` (knowledge points only), `relations` (knowledge points + relations), `subgraph` (full subgraph with indicators).
- Output is a plain-text stem with dataset-style `$$...$$` LaTeX; the original question and annotation summary are stored alongside for comparison.

**`Question_Generation_Evaluation.py`** — evaluate generated questions.

- Automatic metrics: ROUGE-1/2/L and BLEU-4 against the original question.
- LLM judge subtasks: quality review (pass/fail) and pairwise comparison between the original and generated question (A/B position randomized).
- Outputs per-item results, a summary JSON and an errors file under `results/`.

Typical flow: `python Question_Generation.py --scope subgraph --workers 8` then `python Question_Generation_Evaluation.py`.
