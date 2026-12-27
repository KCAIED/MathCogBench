#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Problem_Solving_Evaluation.py — Solution-text quality evaluation (automatic metrics + LLM descriptive metrics).

Task overview
-------------
`Problem_Solving.py` produces a "solution text for one question". This script scores those texts.
The inputs are one or more generation result files
(`results_hint-<none|given>_<model>_thinking-<on|off>.jsonl`), each record containing `id`,
`question` (problem statement), `output` (generated solution) and `reference.text` (the original
annotation: reasoning_steps merged with result).

Filename conventions
--------------------
The generation side encodes both "hint setting" and "thinking mode" in the filename
(isomorphic to question-generation result names `question_<scope>_<model>_thinking-<on|off>.jsonl`):

    results_hint-none_<model>_thinking-off.jsonl     # question only, thinking off (official setting)
    results_hint-given_<model>_thinking-off.jsonl    # with knowledge-subgraph hint (information leak)

This script parses both fields from the filename by regex and can filter with `--hint`.
Evaluation outputs keep the input filename (so hint remains in the output name):
    <input_filename>.eval.<judge_tag>.jsonl

Two metric groups
-----------------
1. Automatic metrics (compare with reference, no API call):
   reference = original annotation text, candidate = generated text.
   After jieba tokenization, compute ROUGE-1 / ROUGE-2 / ROUGE-L P/R/F and BLEU-4 (smoothing method4),
   matching `evaluation.ipynb` in the project, plus output lengths and length ratio.
   Note: this measures **text similarity**, not quality. The more a model writes like the original
   annotation, the higher the score; "similar" does not mean "good". Quality is judged by the LLM
   evaluation below.

2. Descriptive metrics (LLM calls; three independent subtasks, one call each per question):

   (1) Correctness review (`correctness`): input "question + generated text";
       judge whether the solution passes on correctness and completeness, output pass ∈ {0,1} + brief reason.
       Question asked: can this solution serve as a correct demonstration?

   (2) Cognitive-structure score (`structure`): input "original cognitive relations (knowledge subgraph)
       + question + generated text"; score 0/1/2 based on cognitive structure, completeness of problem-solving
       stages, logical coherence, and step clarity, with a brief reason.
       Question asked: how well does this solution "explain the problem along the correct cognitive path"?

   (3) Pairwise comparison (`preference`): input "original cognitive relations + question + two solution texts";
       choose one using the criteria from (2), output winner with a brief reason.
       Question asked: for the same question, which is more suitable as a demonstration -- the original
       annotation draft or the generated draft?

   Position randomization and mapping for subtask (3): every call randomly decides which of
   "original draft / generated draft" is placed at A, preventing the judge from detecting a fixed side.
   Results include:
       presentation   who is at A this time (original_first / generated_first)
       raw_winner     raw judge choice (A / B)
       winner         restored code: 0 = original better, 1 = generated better
       winner_label   original / generated, explicit meaning
   Downstream can read `winner` directly without looking up presentation order; use `order_draw` to recompute.

Input and output
----------------
Input: `--files` selects one or more generation result files (relative paths and current directory accepted).
      By default scans the current directory for `results_hint-<none|given>_<model>_thinking-<on|off>.jsonl`
      generation results; `--hint none|given` filters one hint setting, `--hint any` (default) does not filter.
      Files not matching this naming (e.g. old `results_<model>_thinking-off.jsonl` without hint, or
      `results_error_*.jsonl` diagnostic outputs) are not auto-included; pass them explicitly with `--files`.
      The knowledge subgraph is not in generation results; the script looks up
      `dataset/<id>.json` `annotation[0].subgraph` by `id`, and also falls back to dataset when reference
      text is missing (reasoning_steps + result merged).

Degenerate outputs (important)
------------------------------
Records whose output is empty or shorter than `MIN_OUTPUT_CHARS` (20 chars, same as generator parser)
**are not removed from the denominator**; they are marked `degenerate=true` and filled by failure rules:
(1) pass=0, (2) score=0, (3) winner=0 (original better), without calling any judge.
This keeps every model evaluated on the same question set (fixed denominator); otherwise models with
more degenerate outputs would have smaller denominators and seemingly better scores.
Degenerate records carry `degenerate` and per-subtask `source: "rule"` in per-item results;
the summary records `n_degenerate` and `degenerate.ids` so they can be filtered or reported separately.

Output: everything goes to `results/`:
      <input_filename>.eval.<judge_tag>.jsonl          per-question results (one question per line)
      <input_filename>.eval.<judge_tag>.summary.json    summary metrics
      <input_filename>.eval.<judge_tag>.errors.jsonl    failure records
      With `--metrics-only`, writes `<input_filename>.metrics.jsonl` without any model call.

Core fields per question record:
      id / question / generated / reference_text / n_edges / n_steps /
      metrics / correctness / structure / preference / judge / meta

Usage
-----
    python Problem_Solving_Evaluation.py --dry-run --files results_hint-none_<model>_thinking-off.jsonl --limit 2
    python Problem_Solving_Evaluation.py --files results_hint-none_<model>_thinking-off.jsonl --limit 3
    python Problem_Solving_Evaluation.py --files a.jsonl b.jsonl --workers 4
    python Problem_Solving_Evaluation.py --files a.jsonl --metrics-only             # ROUGE/BLEU only
    python Problem_Solving_Evaluation.py --files a.jsonl --tasks pass structure      # run only some subtasks
    python Problem_Solving_Evaluation.py --files a.jsonl --sample 50 --model <model_name>
    python Problem_Solving_Evaluation.py --hint none                                # evaluate only hint=none results
    python Problem_Solving_Evaluation.py --hint given                               # evaluate only hint=given results
    python Problem_Solving_Evaluation.py                                            # evaluate all matching results in current directory
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import statistics
import sys
import threading
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jieba
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_community.chat_models import ChatOpenAI
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_chinese import Rouge

# Suppress the deprecation warning from langchain_community ChatOpenAI, which pollutes CLI output
warnings.filterwarnings("ignore", message=".*ChatOpenAI.*", category=DeprecationWarning)
# jieba prints "Building prefix dict..." to stderr on first use; it only affects display, so silence it
jieba.setLogLevel(logging.WARNING)

# Windows console defaults to GBK and may garble Chinese; switch to UTF-8 if possible (failure is harmless)
try:  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

TASK_DIR = Path(__file__).resolve().parent               # Current directory (scripts, dataset/, KG/ are siblings)
ROOT = TASK_DIR                                           # Project root
DEFAULT_DATASET_DIR = ROOT / "dataset"                   # Question bank (for knowledge subgraph and reference text)
DEFAULT_RESULTS_DIR = TASK_DIR / "results"               # Evaluation outputs go here

# Model-call configuration (TO BE FILLED)
DEFAULT_MODEL = "TBD (model name)"
DEFAULT_BASE_URL = "TBD (base URL)"
DEFAULT_API_KEY = "TBD (API Key)"


# Prompt version: written into summary files to distinguish batches after prompt changes
PROMPT_VERSION = "solution-eval-v1.0"

# The generator (SolutionTextParser) treats outputs below 20 characters as invalid; the evaluator uses the same threshold.
# Outputs shorter than this are **not removed from the denominator**; they count as failures (see apply_degenerate):
# removing them would give models with degenerate outputs different denominators and erase their failures.
MIN_OUTPUT_CHARS = 20

# Mapping between the three subtask identifiers (used by CLI --tasks) and output field names
TASK_TO_FIELD = {"pass": "correctness", "structure": "structure", "compare": "preference"}
ALL_TASKS = ("pass", "structure", "compare")

# Generation result filename convention: results_hint-<none|given>_<model>_thinking-<on|off>.jsonl
# Same naming as question-generation results: prefix, hint setting, model, thinking mode.
HINT_OPTIONS = ("none", "given")
RESULT_NAME_RE = re.compile(
    r"^results_hint-(?P<hint>none|given)_(?P<model>.+)_thinking-(?P<thinking>on|off)\.jsonl$"
)

# Search scope for auto-discovering generation results: current directory + one level of subdirectories.
# Subdirectories hold alternative hint settings for the same models (e.g. given/ and none/);
# evaluation outputs, dataset, KG, SFT data and cache directories are excluded.
SEARCH_SKIP_DIRS = {"results", "dataset", "KG", "SFT", "__pycache__", ".ipynb_checkpoints"}

# BLEU smoothing function; ROUGE is instantiated on demand in compute_metrics to avoid shared state across threads
_SMOOTHER = SmoothingFunction().method4

# Order randomizer for the pairwise task: SystemRandom uses OS entropy, is thread-safe, and independent of --seed.
# Each call is independently random, so the judge cannot infer which side is the original from question index or file.
_ORDER_RNG = random.SystemRandom()

# Stop the whole batch after this many consecutive questions fail because "thinking consumed the output budget":
# this is a judge configuration issue (thinking not really disabled / --max-tokens too small); retrying only wastes money.
BUDGET_FAIL_LIMIT = 3


# ---------------------------------------------------------------------------
# Prompts
#
# The three subtasks are independent: system prompts define role and judging discipline;
# human prompts supply materials and criteria.
# Shared principles:
#   - judge only mathematics and explanation itself, not length or formatting;
#   - do not reveal the source of either text (avoid "human draft wins by default");
#   - reason limited to 60 characters, citing only decisive evidence without restating materials.
# Braces in JSON examples must be written as {{ }}; otherwise ChatPromptTemplate treats them as variables.
# ---------------------------------------------------------------------------

PASS_SYSTEM_TEMPLATE = """\
你是一位初中数学专家教师，负责审核一份解题过程文本。
你的判断只依据数学本身：答案是否正确、推理是否成立、过程是否完整。
不要因为篇幅长短、语言风格、排版形式、所用语言而否定一份正确的解答，也不要因为表达流畅就放过错误。
"""

PASS_HUMAN_TEMPLATE = """\
【评审标准】
1. 答案正确：最终结论与题目要求一致；答案本不唯一时，给出其中一个并说明"答案不唯一"即可。
2. 推理成立：每一步都有依据，无计算错误、无逻辑跳跃，未编造条件、数据或定理。
3. 过程完整：覆盖解题必需的关键环节（建模/列式/求解/检验），足以支撑最终结论。
4. 范围合规：只用初中课内知识，没有超纲到初中生无法理解的内容。

【判定要求】
- 四条同时满足 → pass = 1。
- 出现任一致命问题（答案错误、关键推理不成立、过程无法支撑结论、明显超纲）→ pass = 0。
- 允许不完美：表述略啰嗦、有少量冗余、缺少华丽的检验，这些都不构成不通过。
- 答案错误但过程思路正确，仍判 pass = 0（结论错了不能当示范）。
- reason 用一两句话点出决定性依据，不超过 60 字，不要复述题目，不要分条罗列。

只输出一个 JSON 对象，不要输出任何解释文字，不要使用 Markdown 代码块。格式为：
{{"pass": 1, "reason": "……"}}

【习题】
{question}

【待评审的解题过程】
{solution}
"""

STRUCTURE_SYSTEM_TEMPLATE = """\
你是一位初中数学专家教师，熟悉"知识图谱驱动的解题认知标注"：
每道题的认知路径由若干条关系组成，每条关系是「前继知识点 —关系类型→ 后继知识点」，
并附一条学习表现指标；一次认知推进对应解题过程中的一个推理环节。
你的任务是按这份标准路径，评判一份解题过程文本的认知结构与讲题质量。
"""

STRUCTURE_HUMAN_TEMPLATE = """\
【评分维度】
1. 认知结构：是否调用并推进了标准路径中的知识点，推进顺序大体一致；
   是否引入了与本题无关的知识点（冗余）。
2. 阶段完整：是否体现"理解题意 → 拟定方法 → 执行运算 → 回顾检验"的完整链条，
   而不是一上来就抛算式、或给出答案就结束。
3. 逻辑连贯：相邻环节之间衔接清楚，没有跳步、没有无依据的结论。
4. 步骤清晰：每一步交代了依据与中间结果，学生能跟得上。

【评分标准（0/1/2）】
- 2 分：四个维度都达标。知识点推进与标准路径一致（允许适度合并或拆分，
  但关键环节不缺），解题阶段完整，连贯清晰，可作示范。
- 1 分：方向正确、基本可读，但有一处明显不足，例如：漏掉关键环节、有跳步、
  缺少检验或反思、引入少量无关内容、某一步依据不足。
- 0 分：认知结构明显不符（关键知识点没用上、路径走偏）、过程无法支撑结论，
  或读不懂/内容截断/文本为空/无法作为解题示范。

说明：
- 评的是"过程质量"，不是答案对错本身；但答案错误通常也说明过程存在问题，难以拿到 2 分。
- 标准路径是参考答案，不是唯一写法；允许换一种等价的正确推进方式，只要关键知识点与推进关系对得上。
- reason 用一两句话点出决定性依据，不超过 60 字，不要复述材料，不要分条罗列。

只输出一个 JSON 对象，不要输出任何解释文字，不要使用 Markdown 代码块。格式为：
{{"score": 2, "reason": "……"}}

【习题】
{question}

【这道题的标准认知路径（共 {n_edges} 步，已按解题发生的先后顺序排列）】
{edge_lines}

【待评审的解题过程】
{solution}
"""

COMPARE_SYSTEM_TEMPLATE = """\
你是一位初中数学专家教师，需要比较两份针对同一道题的解题过程文本（文本A、文本B）。
两份文本来源不同，但不作说明；请不要猜测来源，也不要假设某一侧更权威，
只按文本本身的数学正确性与讲解质量判断。
"""

COMPARE_HUMAN_TEMPLATE = """\
【比较标准】（与单份评分一致）
1. 认知结构：知识点推进是否贴合标准路径，有无关键环节缺失或无关内容；
2. 阶段完整：是否体现"理解题意 → 拟定方法 → 执行运算 → 回顾检验"的完整链条；
3. 逻辑连贯：相邻环节衔接是否清楚，有无跳步或无依据的结论；
4. 步骤清晰：每步是否交代依据与中间结果，学生能否跟得上；
5. 表述准确：有无计算错误、事实性错误、含糊其辞或自相矛盾。

【要求】
- 必须选出一份，不允许平局。若确实难分高下，选更准确、更能支撑结论的那一份。
- 不要因为某份更长、更详细就选它；冗余和堆砌不算优点。
- reason 用一两句话点出决定性的差异，不超过 60 字，不要复述材料。

只输出一个 JSON 对象，不要输出任何解释文字，不要使用 Markdown 代码块。格式为：
{{"winner": "A", "reason": "……"}}

【习题】
{question}

【这道题的标准认知路径（共 {n_edges} 步，已按解题发生的先后顺序排列）】
{edge_lines}

【文本A】
{text_a}

【文本B】
{text_b}
"""


# ---------------------------------------------------------------------------
# Judge output parsing
# ---------------------------------------------------------------------------

def iter_json_objects(text: str) -> list[str]:
    """Scan all top-level balanced {...} fragments in text, skipping braces inside strings.

    Question text and solutions often contain LaTeX (`\\frac{1}{2}`); trying candidates one by one
    is safer than "first { to last }".
    """
    spans: list[str] = []
    depth = 0
    start: int | None = None
    in_str = False
    escaped = False
    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    spans.append(text[start : i + 1])
    return spans


def load_json_object(text: str) -> dict:
    """Extract the first parsable JSON object from the model reply; raise ValueError on failure.

    Besides Chinese quotes, also fixes trailing commas such as `{"a": 1,}` -- a common handwritten JSON flaw.
    """
    for span in iter_json_objects(text):
        candidates = (
            span,
            span.replace("“", '"').replace("”", '"'),
            re.sub(r",\s*([}\]])", r"\1", span.replace("“", '"').replace("”", '"')),
        )
        for candidate in candidates:
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError(f"No parsable JSON object in reply: {text[:120]!r}")


class JudgeParser(BaseOutputParser[dict]):
    """Parse judge replies into normalized structures and normalize values by subtask.

    task="pass"      : requires pass ∈ {0,1} (accepts true/false, "通过"/"不通过")
    task="structure" : requires score ∈ {0,1,2} (accepts 2, "2分", 2.0, "两分")
    task="compare"   : requires winner ∈ {"A","B"} (accepts "a", "文本A", etc.)
    All three tasks allow missing reason (filled with empty string, not treated as failure).

    task is declared as a pydantic field rather than a plain class attribute: BaseOutputParser
    inherits from BaseModel, dynamic assignment on instances is rejected, and declaring it as a
    field allows passing it at construction time.
    """

    task: str = "pass"

    # ---- Value normalization ----

    def _normalize_pass(self, value: Any, text: str) -> int:
        """Normalize various spellings to 0/1. Prefer field value; fall back to raw keywords if ambiguous.

        Order matters: exact match first, then inclusion, and **check negation before inclusion**.
        Otherwise "不通过" would be misread as 1 because it contains "通过".
        """
        if isinstance(value, bool):
            return 1 if value else 0
        s = str(value).strip().lower()
        if s in ("1", "1.0", "true", "yes", "通过", "合格", "是"):
            return 1
        if s in ("0", "0.0", "false", "no", "不通过", "不合格", "否"):
            return 0
        if any(w in s for w in ("不通过", "不合格", "false", "no", "否")):
            return 0
        if any(w in s for w in ("通过", "合格", "true", "yes", "是", "1")):
            return 1
        # Field value inconclusive: fall back to searching the raw text for decision words (negatives checked first)
        body = text[:400]
        if "不通过" in body or "不合格" in body:
            return 0
        if "通过" in body or "合格" in body:
            return 1
        raise ValueError(f"Unable to determine pass value: {value!r}")

    @staticmethod
    def _normalize_score(value: Any) -> int:
        """Normalize 0/1/2 spellings to integers; raise out-of-range errors instead of silently clamping.

        Accepts: "2", "2分", "2/2", 2.0, True (=1), "两分".
        Out-of-range values (e.g. 3, "满分") are treated as the judge not following the scale, triggering retry.
        """
        if isinstance(value, bool):
            return int(value)
        cn = {"零": 0, "一": 1, "两": 2, "二": 2}
        s = str(value).strip().lower()
        # Take the first number (including decimals), e.g. "2分", "评分：1", "2/2"
        m = re.search(r"\d+(?:\.\d+)?", s)
        if m:
            num = float(m.group())
            score = int(round(num))
        else:
            score = next((v for k, v in cn.items() if k in s), -1)
        if score not in (0, 1, 2):
            raise ValueError(f"score out of 0/1/2 range: {value!r}")
        return score

    @staticmethod
    def _normalize_winner(value: Any) -> str:
        """Normalize various spellings to "A"/"B"."""
        s = str(value).strip().upper()
        if s.startswith("A") or "文本A" in s or "文本 A" in s:
            return "A"
        if s.startswith("B") or "文本B" in s or "文本 B" in s:
            return "B"
        raise ValueError(f"Unable to determine winner value: {value!r}")

    # ---- Public interface ----

    def parse(self, text: str) -> dict:  # type: ignore[override]
        obj = load_json_object(text)
        reason = str(obj.get("reason") or obj.get("理由") or "").strip()

        if self.task == "pass":
            raw = next(
                (obj[k] for k in ("pass", "verdict", "result", "是否通过", "通过") if k in obj),
                None,
            )
            if raw is None:
                raise ValueError(f"Missing pass field: {obj}")
            return {"pass": self._normalize_pass(raw, text), "reason": reason}

        if self.task == "structure":
            raw = next(
                (obj[k] for k in ("score", "评分", "得分", "结构分") if k in obj),
                None,
            )
            if raw is None:
                raise ValueError(f"Missing score field: {obj}")
            return {"score": self._normalize_score(raw), "reason": reason}

        raw = next(
            (obj[k] for k in ("winner", "choice", "better", "选择", "更优") if k in obj),
            None,
        )
        if raw is None:
            raise ValueError(f"Missing winner field: {obj}")
        return {"winner": self._normalize_winner(raw), "reason": reason}


# ---------------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------------

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def merge_reference(annotation: dict) -> str:
    """Merge the original annotation into one reference text: reasoning_steps line by line + result.

    Same convention as build_reference() in Problem_Solving.py, so automatic metrics compare and humans read the same text.
    """
    steps = [str(s).strip() for s in (annotation.get("reasoning_steps") or []) if str(s).strip()]
    result = str(annotation.get("result") or "").strip()
    return "\n".join(steps + ([result] if result else [])).strip()


def load_dataset_index(dataset_dir: Path) -> dict[str, dict]:
    """Load question bank as {question_id: {question, edges, reference_text}} to fill knowledge subgraph and reference text.

    Generation results contain only reference.text and n_edges, not the subgraph itself, while
    subtasks (2)(3) need "cognitive relations", so lookup dataset/ by id here.
    """
    index: dict[str, dict] = {}
    for path in sorted(dataset_dir.glob("*.json")):
        try:
            doc = load_json(path)
        except (json.JSONDecodeError, OSError):
            continue
        qid = doc.get("id") or path.stem
        annotation = (doc.get("annotation") or [{}])[0]
        index[qid] = {
            "question": str(doc.get("question") or "").strip(),
            "edges": annotation.get("subgraph") or [],
            "reference_text": merge_reference(annotation),
            "n_steps": len(annotation.get("reasoning_steps") or []),
        }
    return index


def resolve_input(raw: str) -> Path:
    """Resolve a filename from CLI to a real path: supports relative CWD and current-directory forms."""
    for c in (Path(raw), TASK_DIR / raw, ROOT / raw):
        if c.is_file():
            return c.resolve()
    raise SystemExit(f"[error] Input file not found: {raw}")


def parse_result_name(name: str) -> dict | None:
    """Parse hint setting + model + thinking mode from a generation result filename; return None if non-conforming.

    Convention: results_hint-<none|given>_<model>_thinking-<on|off>.jsonl
    Evaluation outputs (`....eval.<judge>...jsonl`) and old names are rejected:
    a `_thinking-` inside the model segment means this is an evaluation product, not a generation result.
    """
    if ".eval." in name or ".metrics." in name:
        return None
    m = RESULT_NAME_RE.match(name)
    if not m or "_thinking-" in m.group("model"):
        return None
    return m.groupdict()


def check_name_consistency(info: dict, items: list[dict]) -> list[str]:
    """Check whether filename hint/thinking matches record fields; return a list of problems.

    The generator fixes hint and thinking across one file; any mismatch means the file was
    hand-assembled or the name does not match the content -- either invalidates per-setting comparison.
    """
    hints = {str(it["meta"].get("hint")) for it in items if it["meta"].get("hint") is not None}
    thinks = {bool(it["meta"].get("thinking")) for it in items
              if it["meta"].get("thinking") is not None}
    problems: list[str] = []
    if hints and hints != {info["hint"]}:
        problems.append(f"record hint={sorted(hints)}, filename says hint-{info['hint']}")
    want_thinking = info["thinking"] == "on"
    if thinks and thinks != {want_thinking}:
        problems.append(f"record thinking={sorted(thinks)}, filename says thinking-{info['thinking']}")
    return problems


def candidate_dirs() -> list[Path]:
    """Directories auto-discovered: current directory + one level of subdirectories (skipping results/dataset/KG/SFT/cache)."""
    dirs = [TASK_DIR]
    dirs += [p for p in sorted(TASK_DIR.iterdir())
             if p.is_dir() and p.name not in SEARCH_SKIP_DIRS and not p.name.startswith(".")]
    return dirs


def collect_files(args: argparse.Namespace) -> list[Path]:
    """Return input file list: --files first (space- or comma-separated), otherwise auto-discover by naming convention.

    Auto-discovery accepts only `results_hint-<none|given>_<model>_thinking-<on|off>.jsonl`:
      - old files without hint and `results_error_*.jsonl` (error-diagnosis outputs) are not
        included; pass them explicitly with `--files` when needed;
      - `--hint none|given` filters one hint setting (`any` = no filter);
      - scan root then one level of subdirectories; keep the first file per (hint, model, thinking)
        (root takes priority), avoiding duplicate evaluation of mirror directories like `none/`.
    If explicit `--files` conflicts with `--hint`, raise an error to prevent leaking given batches
    from being mixed into none conclusions.
    """
    if args.files:
        raws = [x.strip() for item in args.files for x in str(item).split(",") if x.strip()]
        if not raws:
            raise SystemExit("[error] --files is empty")
        paths = [resolve_input(x) for x in raws]
        for p in paths:
            info = parse_result_name(p.name)
            if info is None:
                print(f"[warn] {p.name}: filename lacks hint-<none|given>; cannot verify hint setting",
                      file=sys.stderr, flush=True)
                continue
            if args.hint != "any" and info["hint"] != args.hint:
                raise SystemExit(
                    f"[error] {p.name} has hint-{info['hint']}, "
                    f"which conflicts with --hint {args.hint}"
                )
        return paths

    found: list[Path] = []
    seen: dict[tuple[str, str, str], Path] = {}
    for d in candidate_dirs():
        for p in sorted(d.glob("results_*.jsonl")):
            info = parse_result_name(p.name)
            if info is None:
                continue
            if args.hint != "any" and info["hint"] != args.hint:
                continue
            key = (info["hint"], info["model"], info["thinking"])
            if key in seen:
                print(f"[info] Skipping duplicate setting {p.relative_to(TASK_DIR)}"
                      f" (same setting already at {seen[key].relative_to(TASK_DIR)})",
                      file=sys.stderr, flush=True)
                continue
            seen[key] = p
            found.append(p.resolve())
    if not found:
        scope = "" if args.hint == "any" else f" (--hint {args.hint})"
        raise SystemExit(
            f"[error] No generation results matching the naming convention found in current directory{scope}: "
            "expected results_hint-<none|given>_<model>_thinking-<on|off>.jsonl, "
            "or specify explicitly with --files"
        )
    return found


def load_items(path: Path, dataset_index: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """Load one generation result file and organize evaluation items.

    Returns (items, skipped):
        items   each contains id / question / generated / reference_text / edges / meta
        skipped records with missing fields or abnormal status (accounted for, not silently dropped)

    Fallbacks:
        - missing `reference.text` (e.g. generated with --no-reference) -> fall back to dataset;
        - missing knowledge subgraph -> take from dataset; if neither is available skip the question (subtasks (2)(3) cannot be judged);
        - **empty or too-short output is not a "missing field"**: keep the record and mark `degenerate=True`;
          evaluate_item fills failure values directly without calling the judge (see apply_degenerate).
    """
    items: list[dict] = []
    skipped: list[dict] = []

    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skipped.append({"line": lineno, "reason": "invalid JSON"})
                continue

            if rec.get("status") not in (None, "ok"):
                skipped.append({"id": rec.get("id"), "reason": f"status={rec.get('status')}"})
                continue

            qid = rec.get("id")
            question = str(rec.get("question") or "").strip()
            generated = str(rec.get("output") or "").strip()
            ref_block = rec.get("reference") or {}
            reference_text = str(ref_block.get("text") or "").strip()

            fallback = dataset_index.get(qid) if qid else None
            edges = (fallback or {}).get("edges") or []
            if not reference_text and fallback:
                reference_text = fallback["reference_text"]
            if not question and fallback:
                question = fallback["question"]

            # Only fields without which the question cannot be located count as missing; empty output is an evaluable failure state
            missing = [name for name, value in
                       (("id", qid), ("question", question)) if not value]
            if missing:
                skipped.append({"id": qid, "line": lineno, "reason": f"missing fields {missing}"})
                continue
            if not reference_text:
                skipped.append({"id": qid, "line": lineno, "reason": "missing reference text"})
                continue
            if not edges:
                skipped.append({"id": qid, "line": lineno, "reason": "missing cognitive relations (subgraph)"})
                continue

            items.append(
                {
                    "id": qid,
                    "question": question,
                    "generated": generated,
                    "reference_text": reference_text,
                    "edges": edges,
                    "degenerate": len(generated) < MIN_OUTPUT_CHARS,
                    "meta": {
                        "generator_model": rec.get("model"),
                        "hint": rec.get("hint"),
                        "thinking": rec.get("thinking"),
                        "temperature": rec.get("temperature"),
                        "n_steps": ref_block.get("n_steps") or (fallback or {}).get("n_steps"),
                        "n_edges": ref_block.get("n_edges") or len(edges),
                    },
                }
            )
    return items, skipped


# ---------------------------------------------------------------------------
# Automatic metrics (same setup as evaluation.ipynb)
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Normalize text before computing metrics.

    - Collapse all whitespace (questions and solutions often contain newlines and full-width spaces);
    - Remove `$` delimiters: `$$x$$` and `$x$` differ only in typesetting and should not affect similarity.
    Formula commands themselves (\\frac, \\neq, etc.) are kept because they carry mathematical meaning.
    """
    t = str(text or "").replace("\u3000", " ")
    t = t.replace("$", "")
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def compute_metrics(reference: str, candidate: str) -> dict:
    """Compute ROUGE-1/2/L and BLEU-4 (jieba tokenization, same as evaluation.ipynb).

    reference = original annotation text, candidate = generated solution text.
    If either side is empty or tokenizes to nothing, return zeros to avoid division-by-zero in rouge_chinese / nltk.
    """
    ref_clean = normalize_text(reference)
    gen_clean = normalize_text(candidate)
    ref_tokens = jieba.lcut(ref_clean)
    gen_tokens = jieba.lcut(gen_clean)

    zero = {"precision": 0.0, "recall": 0.0, "fmeasure": 0.0}
    metrics: dict[str, Any] = {
        "rouge1": dict(zero),
        "rouge2": dict(zero),
        "rougeL": dict(zero),
        "bleu": 0.0,
    }
    if ref_tokens and gen_tokens:
        scores = Rouge().get_scores(" ".join(gen_tokens), " ".join(ref_tokens))[0]
        for key, out in (("rouge-1", "rouge1"), ("rouge-2", "rouge2"), ("rouge-l", "rougeL")):
            block = scores.get(key) or {}
            metrics[out] = {
                "precision": round(float(block.get("p", 0.0)), 6),
                "recall": round(float(block.get("r", 0.0)), 6),
                "fmeasure": round(float(block.get("f", 0.0)), 6),
            }
        metrics["bleu"] = round(
            float(
                sentence_bleu(
                    [ref_tokens],
                    gen_tokens,
                    smoothing_function=_SMOOTHER,
                    weights=(0.25, 0.25, 0.25, 0.25),
                )
            ),
            6,
        )

    metrics.update(
        {
            "len_reference": len(ref_clean),
            "len_generated": len(gen_clean),
            "len_ratio": round(len(gen_clean) / len(ref_clean), 4) if ref_clean else None,
        }
    )
    return metrics


# ---------------------------------------------------------------------------
# LLM evaluation
# ---------------------------------------------------------------------------

def format_edge_lines(edges: list[dict]) -> str:
    """Render cognitive relations as 'step i | head —relation→ tail | indicator', consistent with other scripts."""
    lines: list[str] = []
    for i, edge in enumerate(edges, 1):
        relation = str(edge.get("relation") or "").strip()
        arrow = f"—{relation}→" if edge.get("directed", True) else f"—{relation}（无向）—"
        source = str(edge.get("source") or "").strip()
        target = str(edge.get("target") or "").strip()
        indicator = " ".join(str(edge.get("indicator") or "").split())
        lines.append(f"第{i}步 | {source} {arrow} {target} | {indicator}")
    return "\n".join(lines)


def build_prompt(task: str) -> ChatPromptTemplate:
    """Select prompt templates by subtask; the three templates are independent and share no context."""
    templates = {
        "pass": (PASS_SYSTEM_TEMPLATE, PASS_HUMAN_TEMPLATE),
        "structure": (STRUCTURE_SYSTEM_TEMPLATE, STRUCTURE_HUMAN_TEMPLATE),
        "compare": (COMPARE_SYSTEM_TEMPLATE, COMPARE_HUMAN_TEMPLATE),
    }
    if task not in templates:
        raise ValueError(f"Unknown subtask: {task}")
    system, human = templates[task]
    return ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(system),
            HumanMessagePromptTemplate.from_template(human),
        ]
    )


class JudgeBudgetError(RuntimeError):
    """The judge spent its entire output budget on thinking and returned empty content.

    Typical case: the judge is a reasoning model with thinking not really disabled;
    --max-tokens caps "thinking + content", so thinking consumes the budget, finish_reason=length,
    content=''. Retrying with the same parameters gives identical results and only costs more,
    so raise directly for the caller to break the batch.
    """


def reply_diagnostics(response: Any) -> dict:
    """Extract metadata useful for diagnosing "empty content" from a reply (token usage and finish reason)."""
    meta = getattr(response, "response_metadata", None) or {}
    usage = meta.get("token_usage") or getattr(response, "usage_metadata", None) or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "finish_reason": meta.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
        "reasoning_tokens": details.get("reasoning_tokens"),
    }


def is_budget_exhausted(diag: dict) -> bool:
    """Determine whether empty content is caused by thinking consuming the output budget (retry is pointless)."""
    if diag.get("finish_reason") == "length":
        return True
    reasoning = diag.get("reasoning_tokens") or 0
    completion = diag.get("completion_tokens") or 0
    return bool(reasoning and completion and reasoning >= completion)


def resolve_thinking_style(model: str, base_url: str, style: str = "auto") -> str:
    """Decide which parameter expresses "thinking on/off".

    Compatible APIs use different parameter names; a wrong name causes no error, only silent ignoring:

    - thinking_type: `{"thinking": {"type": "enabled|disabled"}}`, passed in extra_body;
    - enable_thinking: `{"enable_thinking": true|false}`.

    style="auto" defaults to enable_thinking; if the provider uses thinking.type, pass
    --thinking-style thinking_type explicitly.
    """
    if style != "auto":
        return style
    return "enable_thinking"


def thinking_extra_body(args: argparse.Namespace) -> dict:
    """Build extra_body for the resolved style; send only parameters recognized by that style to avoid rejection."""
    style = resolve_thinking_style(
        args.model, args.base_url, getattr(args, "thinking_style", "auto")
    )
    if style == "thinking_type":
        return {"thinking": {"type": "enabled" if args.thinking else "disabled"}}
    return {"enable_thinking": bool(args.thinking)}


def make_llm(args: argparse.Namespace) -> ChatOpenAI:
    """Judge model client: thinking switch declared explicitly according to provider convention (see resolve_thinking_style)."""
    return ChatOpenAI(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        max_retries=0,              # Retries are controlled by this script to record every failure reason
        model_kwargs={"extra_body": thinking_extra_body(args)},
    )


def preflight(args: argparse.Namespace) -> None:
    """Verify the judge model is available before batch runs and really returns content.

    Sends "please reply ok only". Auth/model-name errors exit immediately;
    empty content caused by "thinking consumes max_tokens" also exits immediately -- such config
    would waste thinking tokens on every question; other exceptions (network jitter, etc.) only warn.
    """
    probe = ChatOpenAI(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        temperature=0,
        max_tokens=16,
        timeout=min(args.timeout, 60),
        max_retries=0,
        model_kwargs={"extra_body": thinking_extra_body(args)},
    )
    try:
        reply = probe.invoke("请只回复 ok")
        raw = reply.content if isinstance(reply.content, str) else str(reply.content)
        if not raw.strip():
            diag = reply_diagnostics(reply)
            if is_budget_exhausted(diag):
                style = resolve_thinking_style(
                    args.model, args.base_url, getattr(args, "thinking_style", "auto")
                )
                raise SystemExit(
                    "[error] Judge returned empty content: output budget exhausted by thinking"
                    f" (finish_reason={diag['finish_reason']}, "
                    f"completion_tokens={diag['completion_tokens']}, "
                    f"reasoning_tokens={diag['reasoning_tokens']}; "
                    f"current thinking-style={style}).\n"
                    "Options: 1) verify --no-thinking and --thinking-style match the provider convention "
                    "(use thinking_type for thinking.type); 2) increase --max-tokens; "
                    "3) use a non-reasoning judge (--model TBD); 4) --metrics-only (0 API cost)."
                )
            print(f"[warn] Judge preflight returned empty content ({diag}); possibly transient; continuing.",
                  file=sys.stderr, flush=True)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        text = str(exc)
        lowered = text.lower()
        fatal = any(
            key in lowered
            for key in ("401", "403", "404", "invalid api key", "unauthorized",
                        "model not found", "does not exist")
        )
        if fatal:
            raise SystemExit(
                f"[error] Judge model preflight failed: {text[:200]}\n"
                "Check that --model / --base-url / --api-key are correct."
            )
        print(f"[warn] Judge model preflight error ({type(exc).__name__}): {text[:160]}; continuing.",
              file=sys.stderr, flush=True)


def extract_usage(response: Any) -> dict:
    """Token usage extraction compatible across versions."""
    usage = getattr(response, "usage_metadata", None) or {}
    if not usage:
        usage = (getattr(response, "response_metadata", None) or {}).get("token_usage", {}) or {}
    return {
        "prompt_tokens": usage.get("input_tokens", usage.get("prompt_tokens")),
        "completion_tokens": usage.get("output_tokens", usage.get("completion_tokens")),
        "total_tokens": usage.get("total_tokens"),
    }


def call_judge(
    llm: ChatOpenAI,
    prompt: ChatPromptTemplate,
    inputs: dict[str, Any],
    parser: JudgeParser,
    retries: int,
) -> tuple[dict, list[str]]:
    """Call the judge once and parse; retry on failure.

    Returns (parsed result, descriptions of each failure). Raises RuntimeError after retries are
    exhausted for upper layers to write to the errors file; partial results never enter main results.
    """
    messages = prompt.format_messages(**inputs)
    errors: list[str] = []
    for attempt in range(1, retries + 2):
        started = time.time()
        try:
            response = llm.invoke(messages)
            latency = time.time() - started
            raw = response.content if isinstance(response.content, str) else str(response.content)
            if not raw.strip():
                diag = reply_diagnostics(response)
                if is_budget_exhausted(diag):
                    raise JudgeBudgetError(
                        "Reply is empty and the output budget is exhausted"
                        f" (finish_reason={diag['finish_reason']}, "
                        f"completion_tokens={diag['completion_tokens']}, "
                        f"reasoning_tokens={diag['reasoning_tokens']}); "
                        "the judge is still in thinking mode: verify --no-thinking and --thinking-style match the provider convention"
                    )
                raise ValueError(f"Empty reply ({diag})")
            parsed = parser.parse(raw)
            parsed.update(
                {
                    "attempts": attempt,
                    "latency_s": round(latency, 3),
                    "usage": extract_usage(response),
                    "raw": raw,
                }
            )
            return parsed, errors
        except JudgeBudgetError:
            raise
        except Exception as exc:  # Retry both on parse failures and on call exceptions
            errors.append(f"attempt{attempt}: {type(exc).__name__}: {exc}")
    raise RuntimeError("; ".join(errors))


def decide_presentation(qid: str, seed: int, mode: str = "random") -> tuple[str, float]:
    """Decide A/B order for the pairwise task; return (presentation, drawn random value).

    - mode="random" (default): independent random each call. Order varies across questions, rounds
      and files, preventing a discoverable "question ID or call order <-> presentation position" pattern.
    - mode="deterministic": fixed by (seed, question ID), for byte-reproducible control experiments.

    The draw is stored in results (`order_draw`) so the order can be recomputed later.
    Retries reuse the same draw: retries of one question should not switch positions, which would obscure error attribution.
    """
    if mode == "deterministic":
        draw = random.Random(f"{seed}:{qid}").random()
    else:
        draw = _ORDER_RNG.random()
    return ("generated_first" if draw < 0.5 else "original_first"), draw


def map_winner(choice: str, presentation: str) -> tuple[int, str]:
    """Map the judge's A/B choice back to convention codes; return (winner, winner_label).

    Convention: winner = 0 means **original** better, = 1 means **generated** better;
    winner_label uses "original"/"generated" explicitly so downstream does not need to look up presentation order.

    Method: first determine where the original was placed, then compare with the judge's choice:
        original_first (original at A) -> A gives 0, B gives 1
        generated_first (original at B) -> A gives 1, B gives 0
    """
    if choice not in ("A", "B"):
        raise ValueError(f"Unknown choice: {choice!r}")
    original_pos = "A" if presentation == "original_first" else "B"
    winner = 0 if choice == original_pos else 1
    return winner, ("original" if winner == 0 else "generated")


def apply_degenerate(record: dict, args: argparse.Namespace, n_chars: int) -> dict:
    """Empty/very short output: fill required subtasks with failure values without calling the judge.

    Why not "skip": evaluation must use the same question set as denominator. Removing degenerate
    outputs would shrink the denominator for models with more failures and make their scores look
    better, distorting cross-model comparison. So keep the record and score its actual performance
    (no solution process):
        (1) correctness pass = 0   -- cannot serve as a demonstration
        (2) cognitive structure score = 0 -- structure not judgeable, give lowest grade
        (3) pairwise winner = 0    -- original better (generated side empty)
    Automatic metrics (ROUGE/BLEU) are computed as usual; empty text naturally gives 0 and len_ratio = 0.
    """
    record["degenerate"] = True
    if args.metrics_only:
        return record

    reason = (
        f"Model output is empty or shorter than {MIN_OUTPUT_CHARS} chars (actual {n_chars} chars); "
        "no solution process to evaluate, scored with worst-case values."
    )
    enabled = set(args.tasks)
    if "pass" in enabled:
        record["correctness"] = {
            "pass": 0, "reason": reason, "attempts": 0, "latency_s": 0.0,
            "usage": {}, "raw": "", "errors": [], "source": "rule",
        }
    if "structure" in enabled:
        record["structure"] = {
            "score": 0, "reason": reason, "attempts": 0, "latency_s": 0.0,
            "usage": {}, "raw": "", "errors": [], "source": "rule",
        }
    if "compare" in enabled:
        record["preference"] = {
            "winner": 0, "winner_label": "original", "raw_winner": None,
            "presentation": "none", "original_position": None,
            "order_mode": args.order, "order_draw": None,
            "reason": "Generated text is empty and cannot be compared with the reference; reference judged better.",
            "attempts": 0, "latency_s": 0.0, "usage": {}, "raw": "",
            "errors": [], "source": "rule",
        }
    return record


def evaluate_item(
    item: dict,
    llm: ChatOpenAI,
    prompts: dict[str, ChatPromptTemplate],
    parsers: dict[str, JudgeParser],
    args: argparse.Namespace,
) -> dict:
    """Evaluate one question: compute automatic metrics first (no API), then run required judge subtasks."""
    edge_lines = format_edge_lines(item["edges"])
    n_edges = len(item["edges"])
    metrics = compute_metrics(item["reference_text"], item["generated"])

    record: dict[str, Any] = {
        "id": item["id"],
        "status": "ok",
        "file": args._current_file,           # Injected by caller so it can be aggregated in multiple places
        "question": item["question"],
        "generated": item["generated"],
        "reference_text": item["reference_text"],
        "n_edges": n_edges,
        "n_steps": item["meta"].get("n_steps"),
        "metrics": metrics,
        "correctness": None,
        "structure": None,
        "preference": None,
        "meta": item["meta"],
        "judge": {
            "model": args.model,
            "temperature": args.temperature,
            "thinking": bool(args.thinking),
            "prompt_version": PROMPT_VERSION,
        },
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }

    if args.metrics_only:
        return record

        # Empty/very short output: fill failure values directly without calling the judge (question stays in denominator)
    if item.get("degenerate"):
        return apply_degenerate(record, args, len(item["generated"]))

    enabled = set(args.tasks)

    # ---- (1) Correctness review: question + generated text ----
    if "pass" in enabled:
        correctness, errors = call_judge(
            llm,
            prompts["pass"],
            {"question": item["question"], "solution": item["generated"]},
            parsers["pass"],
            args.retries,
        )
        correctness["errors"] = errors
        record["correctness"] = correctness

    # ---- (2) Cognitive-structure score: cognitive relations + question + generated text ----
    if "structure" in enabled:
        structure, errors = call_judge(
            llm,
            prompts["structure"],
            {"question": item["question"], "n_edges": n_edges,
             "edge_lines": edge_lines, "solution": item["generated"]},
            parsers["structure"],
            args.retries,
        )
        structure["errors"] = errors
        record["structure"] = structure

    # ---- (3) Pairwise comparison: cognitive relations + question + two texts; random A/B position each call ----
    if "compare" in enabled:
        presentation, draw = decide_presentation(item["id"], args.seed, args.order)
        if presentation == "original_first":
            text_a, text_b = item["reference_text"], item["generated"]
        else:
            text_a, text_b = item["generated"], item["reference_text"]

        preference, errors = call_judge(
            llm,
            prompts["compare"],
            {"question": item["question"], "n_edges": n_edges, "edge_lines": edge_lines,
             "text_a": text_a, "text_b": text_b},
            parsers["compare"],
            args.retries,
        )
        choice = preference.pop("winner")
        winner, winner_label = map_winner(choice, presentation)
        preference.update(
            {
                "winner": winner,              # 0 = original better, 1 = generated better
                "winner_label": winner_label,  # original / generated, for human reading and downstream checks
                "raw_winner": choice,          # Raw judge choice A/B
                "presentation": presentation,  # Who was placed at A this time
                "original_position": "A" if presentation == "original_first" else "B",
                "order_mode": args.order,
                "order_draw": round(draw, 6),
                "errors": errors,
            }
        )
        record["preference"] = preference

    return record


# ---------------------------------------------------------------------------
# Output and summary
# ---------------------------------------------------------------------------

class JsonlWriter:
    """Thread-safe JSONL append writer: flushes line by line so interruption loses no completed work."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self.lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()


def _record_is_complete(rec: dict, fields: list[str]) -> bool:
    """Whether this record already contains every subtask result needed this run (for resume)."""
    return all(rec.get(f) for f in fields)


def existing_ids(path: Path, judge_tag_value: str, fields: list[str]) -> set[str]:
    """IDs of completed records (status=ok and all required subtask fields present), for incremental reruns."""
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") != "ok":
                continue
            if rec.get("judge", {}).get("tag", judge_tag_value) != judge_tag_value:
                continue
            if not _record_is_complete(rec, fields):
                continue
            if rec.get("id"):
                done.add(rec["id"])
    return done


def safe_name(text: str) -> str:
    """Model name -> safe filename fragment."""
    return re.sub(r"[^0-9A-Za-z._-]+", "-", text).strip("-") or "model"


def judge_tag(args: argparse.Namespace) -> str:
    """Judge tag: "metrics" when computing metrics only; otherwise includes model and thinking mode."""
    if args.metrics_only:
        return "metrics"
    tag = f"{safe_name(args.model)}_thinking-{'on' if args.thinking else 'off'}"
    # When running only a subset of subtasks, include subtask names in the filename to avoid mixing with full-task results
    if set(args.tasks) != set(ALL_TASKS):
        tag += "_" + "-".join(sorted(args.tasks))
    return tag


def output_paths(input_path: Path, tag: str, results_dir: Path) -> tuple[Path, Path, Path]:
    """Three output paths for one input file: (per-item results, summary, error records)."""
    base = f"{input_path.stem}.metrics" if tag == "metrics" else f"{input_path.stem}.eval.{tag}"
    return (
        results_dir / f"{base}.jsonl",
        results_dir / f"{base}.summary.json",
        results_dir / f"{base}.errors.jsonl",
    )


def mean_of(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 6) if values else None


def summarize(records: list[dict], skipped: list[dict], input_path: Path,
              args: argparse.Namespace) -> dict:
    """Aggregate metrics for one file.

    - Automatic metrics averaged (R1/R2/RL use F1, plus BLEU and length ratio);
    - Subtask (1) reports pass rate, (2) reports mean score and 0/1/2 distribution, (3) reports "generated better rate";
    - Also reports a small table stratified by reference step count (n_steps) to see performance on different complexity.
    """
    r1 = [r["metrics"]["rouge1"]["fmeasure"] for r in records]
    r2 = [r["metrics"]["rouge2"]["fmeasure"] for r in records]
    rl = [r["metrics"]["rougeL"]["fmeasure"] for r in records]
    bleu = [r["metrics"]["bleu"] for r in records]
    ratios = [r["metrics"]["len_ratio"] for r in records
              if r["metrics"]["len_ratio"] is not None]

    passes = [r["correctness"]["pass"] for r in records if r.get("correctness")]
    scores = [r["structure"]["score"] for r in records if r.get("structure")]
    wins = [r["preference"]["winner"] for r in records if r.get("preference")]
    degenerate_ids = [r["id"] for r in records if r.get("degenerate")]

    # Stratify by reference step count (original annotations have 1~4 steps; more steps usually mean a more complex process)
    by_steps: dict[str, dict] = {}
    for r in records:
        key = str(r.get("n_steps") or 0)
        bucket = by_steps.setdefault(key, {"n": 0, "_rl": [], "_pass": [], "_score": [], "_win": []})
        bucket["n"] += 1
        bucket["_rl"].append(r["metrics"]["rougeL"]["fmeasure"])
        if r.get("correctness"):
            bucket["_pass"].append(r["correctness"]["pass"])
        if r.get("structure"):
            bucket["_score"].append(r["structure"]["score"])
        if r.get("preference"):
            bucket["_win"].append(r["preference"]["winner"])
    for bucket in by_steps.values():
        bucket["rougeL_f"] = mean_of(bucket.pop("_rl"))
        bucket["pass_rate"] = mean_of([float(x) for x in bucket.pop("_pass")])
        bucket["mean_score"] = mean_of([float(x) for x in bucket.pop("_score")])
        bucket["generated_better_rate"] = mean_of([float(x) for x in bucket.pop("_win")])

    return {
        "file": str(input_path),
        "n_items": len(records),
        "n_skipped": len(skipped),
        "n_degenerate": len(degenerate_ids),
        "degenerate": {
            "n": len(degenerate_ids),
            "ids": degenerate_ids,
            "note": "Empty/too-short output; no judge called; counted in denominator as pass=0, score=0, reference better",
        },
        "tasks": list(args.tasks) if not args.metrics_only else ["metrics"],
        "metrics": {
            "rouge1_f": mean_of(r1),
            "rouge2_f": mean_of(r2),
            "rougeL_f": mean_of(rl),
            "bleu": mean_of(bleu),
            "len_ratio": mean_of(ratios),
        },
        "correctness": {
            "n": len(passes),
            "pass_rate": mean_of([float(x) for x in passes]),
        },
        "structure": {
            "n": len(scores),
            "mean_score": mean_of([float(x) for x in scores]),
            "dist": {str(k): sum(1 for x in scores if x == k) for k in (0, 1, 2)},
        },
        "preference": {
            "n": len(wins),
            "generated_better_rate": mean_of([float(x) for x in wins]),
        },
        "by_n_steps": dict(sorted(by_steps.items(), key=lambda kv: int(kv[0]))),
        "judge": {
            "model": args.model,
            "temperature": args.temperature,
            "thinking": bool(args.thinking),
            "prompt_version": PROMPT_VERSION,
        },
        "skipped": skipped[:20],
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }


def write_summary(path: Path, summary: dict) -> None:
    """Atomically write summary JSON (write temp file then replace), preventing half-written files on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def read_ok_records(path: Path, tag: str) -> list[dict]:
    """Read back successful records already on disk (for summary and reuse on repeated runs)."""
    records: list[dict] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") != "ok":
                continue
            if rec.get("judge", {}).get("tag", tag) != tag:
                continue
            records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Solution-text quality evaluation (ROUGE/BLEU + three LLM subtasks)"
    )
    p.add_argument("--files", nargs="+", default=None,
                   help="Generation result files to evaluate (multiple or comma-separated); "
                        "default scans the current directory for matching "
                        "results_hint-<none|given>_<model>_thinking-<on|off>.jsonl")
    p.add_argument("--hint", choices=[*HINT_OPTIONS, "any"], default="any",
                   help="Evaluate only results with this hint setting: none / given / any (default any); "
                        "with --files it only validates and errors on conflict")
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR,
                   help="Question bank directory (to fill cognitive relations and reference text)")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                   help="Evaluation output directory (default: results/)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Judge model name (TBD)")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="API base URL (TBD)")
    p.add_argument("--api-key", default=DEFAULT_API_KEY, help="API key (TBD)")
    p.add_argument("--temperature", type=float, default=0.0, help="Judge sampling temperature (default 0)")
    p.add_argument("--max-tokens", type=int, default=512, help="Judge max output tokens per call (default 512)")
    p.add_argument("--timeout", type=int, default=120, help="Request timeout in seconds (default 120)")
    p.add_argument("--retries", type=int, default=2, help="Retries after a subtask parse/call failure")
    p.add_argument("--workers", type=int, default=2,
                   help="Number of questions evaluated in parallel (each thread handles one question; "
                        "subtasks run serially per question; total calls = questions x subtasks, independent of workers)")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable thinking mode for the judge (off by default)")
    p.add_argument("--thinking-style", choices=["auto", "thinking_type", "enable_thinking"],
                   default="auto",
                   help="Parameter style for thinking mode: auto=default enable_thinking; thinking_type sends "
                        "{'thinking':{'type':...}}; enable_thinking sends {'enable_thinking':...}")
    p.add_argument("--tasks", nargs="+", default=list(ALL_TASKS),
                   choices=list(ALL_TASKS),
                   help="Subtasks to run: pass=correctness 0/1; structure=cognitive structure 0/1/2; compare=pairwise preference")
    p.add_argument("--limit", type=int, default=0, help="Evaluate only the first N questions per file (0 = unlimited)")
    p.add_argument("--sample", type=int, default=0, help="Randomly sample N questions per file (takes priority over --limit)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random sampling seed (default 42); also used for A/B order with --order deterministic")
    p.add_argument("--order", choices=["random", "deterministic"], default="random",
                   help="A/B order for pairwise comparison: random=independent random per call (default); "
                        "deterministic=fixed by (seed, question ID) for byte-reproducible runs")
    p.add_argument("--metrics-only", action="store_true",
                   help="Compute automatic metrics only without calling any model (writes *.metrics.jsonl)")
    p.add_argument("--overwrite", action="store_true", help="Ignore completed records and rerun everything")
    p.add_argument("--dry-run", action="store_true", help="Only render prompts and statistics; no API calls")
    return p.parse_args(argv)


def select_items(items: list[dict], args: argparse.Namespace) -> list[dict]:
    """Truncate by --sample / --limit; sampling uses a fixed seed so repeated evaluations select the same questions."""
    if args.sample > 0:
        rng = random.Random(args.seed)
        picked = rng.sample(items, min(args.sample, len(items)))
        # Output in original file order for easy manual comparison
        order = {it["id"]: i for i, it in enumerate(items)}
        return sorted(picked, key=lambda it: order[it["id"]])
    if args.limit > 0:
        return items[: args.limit]
    return items


def run_dry(args: argparse.Namespace, files: list[Path]) -> int:
    """No API call: print record scale, metric examples, all three prompt examples, and estimated call count."""
    total_calls = 0
    for path in files:
        items, skipped = load_items(path, args._dataset_index)
        picked = select_items(items, args)
        n_degen = sum(1 for it in picked if it.get("degenerate"))
        info = parse_result_name(path.name)
        scope = f"hint-{info['hint']} / thinking-{info['thinking']}" if info else "name lacks setting"
        print(f"\n===== {path.name} =====  [{scope}]")
        if info:
            problems = check_name_consistency(info, items)
            if problems:
                print("[warn] Filename/record mismatch -> " + "; ".join(problems))
        print(f"Evaluable {len(items)}, skipped {len(skipped)}, selected {len(picked)}"
              f" (empty/too-short outputs: {n_degen}, counted as failures without judge calls)")
        if not picked:
            if skipped[:3]:
                print(f"Skipped examples: {skipped[:3]}")
            continue

        sample = picked[0]
        metrics = compute_metrics(sample["reference_text"], sample["generated"])
        print(f"Metric example ({sample['id']}): "
              f"R1-F={metrics['rouge1']['fmeasure']:.4f} "
              f"R2-F={metrics['rouge2']['fmeasure']:.4f} "
              f"RL-F={metrics['rougeL']['fmeasure']:.4f} "
              f"BLEU={metrics['bleu']:.4f} len_ratio={metrics['len_ratio']}")

        if args.metrics_only:
            print("(--metrics-only: no model calls, prompts not rendered)")
            continue

        edge_lines = format_edge_lines(sample["edges"])
        n_edges = len(sample["edges"])
        calls = 0
        for task in args.tasks:
            print(f"\n----- Sub-task {task} prompt"
                  f" (question {len(sample['question'])} chars, generated {len(sample['generated'])} chars, "
                  f"reference {len(sample['reference_text'])} chars) -----")
            if task == "pass":
                inputs = {"question": sample["question"], "solution": sample["generated"]}
            elif task == "structure":
                inputs = {"question": sample["question"], "n_edges": n_edges,
                          "edge_lines": edge_lines, "solution": sample["generated"]}
            else:
                presentation, draw = decide_presentation(sample["id"], args.seed, args.order)
                a, b = ((sample["reference_text"], sample["generated"])
                        if presentation == "original_first"
                        else (sample["generated"], sample["reference_text"]))
                print(f"  [order] {args.order} -> this run {presentation}, draw {draw:.4f}")
                inputs = {"question": sample["question"], "n_edges": n_edges,
                          "edge_lines": edge_lines, "text_a": a, "text_b": b}
            for msg in build_prompt(task).format_messages(**inputs):
                print(f"[{type(msg).__name__}] {msg.content}")
            calls += 1
        total_calls += calls * len(picked)
        print(f"\nEstimated calls: {len(picked)} questions x {calls} subtasks = {calls * len(picked)}")
    if not args.metrics_only:
        print(f"\nTotal calls across all files: {total_calls} (plus 1 preflight per round)")
    return 0


def evaluate_file(path: Path, args: argparse.Namespace,
                  llm: ChatOpenAI | None,
                  prompts: dict[str, ChatPromptTemplate],
                  parsers: dict[str, JudgeParser]) -> dict | None:
    """Evaluate one file: load records -> deduplicate -> concurrent scoring -> write -> return summary."""
    items, skipped = load_items(path, args._dataset_index)
    tag = judge_tag(args)
    fields = ["metrics"] if args.metrics_only else [TASK_TO_FIELD[t] for t in args.tasks]
    out_path, summary_path, errors_path = output_paths(path, tag, args.results_dir.resolve())

    # The filename is the only proof of which hint setting this batch belongs to; mismatches with record fields must be reported,
    # otherwise hint=given (which leaks information) could be mixed into none conclusions.
    info = parse_result_name(path.name)
    if info:
        problems = check_name_consistency(info, items)
        if problems:
            print(f"[warn] {path.name}: filename/record mismatch -> " + "; ".join(problems),
                  file=sys.stderr, flush=True)

    picked_all = select_items(items, args)
    done = set() if args.overwrite else existing_ids(out_path, tag, fields)
    picked = [it for it in picked_all if it["id"] not in done]

    print(f"\n===== {path.name} =====")
    print(f"[info] judge={tag}; evaluable {len(items)}"
          f" (empty/too-short outputs {sum(1 for it in items if it.get('degenerate'))} counted as failures, no judge calls); "
          f"skipped completed {len(picked_all) - len(picked)}; pending {len(picked)}")
    if skipped:
        print(f"[warn] Skipped {len(skipped)} abnormal records, examples: {skipped[:2]}")

    if not picked:
        # No pending items: build summary directly from existing results for repeat runs
        records = read_ok_records(out_path, tag)
        if records:
            summary = summarize(records, skipped, path, args)
            write_summary(summary_path, summary)
            return summary
        print("[info] No evaluable records.")
        return None

    writer = JsonlWriter(out_path)
    err_writer = JsonlWriter(errors_path)
        # With --overwrite clear the main result file first: otherwise reruns append duplicate rows and double-count in summaries
    if args.overwrite and out_path.exists():
        out_path.unlink()
    args._current_file = path.name
    ok = failed = 0
    budget_failures = 0
    aborted = False
    started_all = time.time()

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(evaluate_item, item, llm, prompts, parsers, args): item
            for item in picked
        }
        for i, future in enumerate(as_completed(futures), 1):
            item = futures[future]
            try:
                record = future.result()
            except JudgeBudgetError as exc:                 # Budget exhausted: do not retry, record failure directly
                record = {
                    "id": item["id"],
                    "status": "error",
                    "error_kind": "budget",
                    "file": path.name,
                    "errors": [f"{type(exc).__name__}: {exc}"],
                    "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                }
            except Exception as exc:            # Judge retries exhausted or thread exception
                record = {
                    "id": item["id"],
                    "status": "error",
                    "file": path.name,
                    "errors": [f"{type(exc).__name__}: {exc}"],
                    "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                }
            if record.get("status") == "ok":
                record.setdefault("judge", {})["tag"] = tag
                writer.write(record)
                ok += 1
            else:
                err_writer.write(record)
                failed += 1
                if record.get("error_kind") == "budget":
                    budget_failures += 1
                    # Many consecutive questions fail from the same config issue: stop the batch to avoid wasting the rest
                    if budget_failures >= BUDGET_FAIL_LIMIT:
                        print(f"[abort] {budget_failures} consecutive questions failed due to output budget exhaustion; "
                              "stopping remaining tasks for this file (completed part saved).", file=sys.stderr, flush=True)
                        for f in futures:
                            f.cancel()
                        aborted = True
                        break
            if i % 10 == 0 or i == len(picked):
                print(f"[progress] {i}/{len(picked)}  ok {ok} failed {failed}", flush=True)

    if aborted:
        not_started = sum(1 for f in futures if f.cancelled())
        print(f"[abort] Cancelled {not_started} unstarted questions; see {errors_path.name} for other failures",
              file=sys.stderr, flush=True)

    # Include records completed before this round in the summary, so partial runs still summarize everything so far
    all_records = read_ok_records(out_path, tag)
    summary = summarize(all_records, skipped, path, args)
    write_summary(summary_path, summary)

    elapsed = time.time() - started_all
    print(f"[done] succeeded {ok}, failed {failed}, elapsed {elapsed:.1f}s; "
          f"aggregated {len(all_records)} records")
    if failed:
        print(f"[done] Failure details: {errors_path}")
    return summary


def fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def fmt_num(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def print_report(summaries: list[dict]) -> None:
    """CLI summary table: one row per input file for comparing generation models horizontally."""
    if not summaries:
        return
    header = (
        f"{'File':<64}{'N':>6}{'R1-F':>8}{'R2-F':>8}{'RL-F':>8}"
        f"{'BLEU':>8}{'Pass':>8}{'Score':>7}{'GenWin':>9}"
    )
    print("\n" + "=" * (len(header) + 6))
    print(header)
    print("-" * (len(header) + 6))
    for s in summaries:
        name = Path(s["file"]).name
        if len(name) > 62:
            name = name[:32] + "…" + name[-28:]
        m, c, st, p = s["metrics"], s["correctness"], s["structure"], s["preference"]
        print(
            f"{name:<64}{s['n_items']:>6}{fmt_num(m['rouge1_f']):>8}{fmt_num(m['rouge2_f']):>8}"
            f"{fmt_num(m['rougeL_f']):>8}{fmt_num(m['bleu']):>8}"
            f"{fmt_pct(c['pass_rate']):>8}{fmt_num(st['mean_score'], 2):>7}"
            f"{fmt_pct(p['generated_better_rate']):>9}"
        )
    print("=" * (len(header) + 6))
    print("Note: R1/R2/RL use F1; Pass = rate of subtask (1) pass=1; "
          "Score = mean 0/1/2 of subtask (2); GenWin = rate subtask (3) prefers generated (otherwise original better).")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Deduplicate while preserving user-specified order, avoiding duplicate billing for --tasks pass pass
    args.tasks = list(dict.fromkeys(args.tasks))
    files = collect_files(args)
    args._dataset_index = load_dataset_index(args.dataset_dir.resolve())
    if not args._dataset_index:
        print(f"[warn] Question bank is empty or unreadable: {args.dataset_dir}", file=sys.stderr)

    if args.dry_run:
        return run_dry(args, files)

    llm: ChatOpenAI | None = None
    prompts: dict[str, ChatPromptTemplate] = {}
    parsers: dict[str, JudgeParser] = {}
    if not args.metrics_only:
        prompts = {t: build_prompt(t) for t in args.tasks}
        parsers = {t: JudgeParser(task=t) for t in args.tasks}
        preflight(args)
        llm = make_llm(args)

    results_dir = args.results_dir.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    hint_count: dict[str, int] = {}
    for p in files:
        key = (parse_result_name(p.name) or {}).get("hint", "unknown")
        hint_count[key] = hint_count.get(key, 0) + 1
    print(f"[info] Files to evaluate: {len(files)}; input hints={hint_count}; results dir={results_dir}")
    print(f"[info] judge={judge_tag(args)}; tasks={args.tasks}; "
          f"thinking={'on' if args.thinking else 'off'}")

    summaries: list[dict] = []
    for path in files:
        try:
            summary = evaluate_file(path, args, llm, prompts, parsers)
        except KeyboardInterrupt:
            raise
        except Exception:
            print(f"[error] Error while evaluating {path.name}:", file=sys.stderr)
            traceback.print_exc()
            continue
        if summary:
            summaries.append(summary)

    print_report(summaries)
    if summaries and all(s["n_items"] == 0 for s in summaries):
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[interrupt] Interrupted; completed results have been saved; rerun the same command to resume.")
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
