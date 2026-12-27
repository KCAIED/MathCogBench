#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Question_Generation_Evaluation.py — Question-generation quality evaluation (automatic metrics + LLM descriptive metrics).

Task overview
-------------
`Question_Generation.py` produces "a new question stem under the same cognitive path"; this script scores those stems.
Inputs are one or more generation result files (`question_<scope>_<model>_thinking-<on|off>.jsonl`),
each record containing `id`, `question` (new stem) and `source` (original stem + gold annotation subgraph).

Two metric groups
-----------------
1. Automatic metrics (compare with original question text, no API call):
   Original question is reference, generated question is candidate; after jieba tokenization compute
   ROUGE-1 / ROUGE-2 / ROUGE-L P/R/F and BLEU-4 (smoothing method4), matching `evaluation.ipynb`.
   Note: this is **text similarity**, not a quality score -- the more similar the generated question is to the original,
   the higher the score; actual question quality depends on the LLM evaluation below.

2. Descriptive metrics (LLM calls; two independent subtasks, one call each):
   (1) Quality review (`quality`): give only the cognitive annotation (relations + indicators), not the original stem;
       ask the judge whether the generated question is acceptable, output pass ∈ {0,1} and a reason <= 60 chars;
   (2) Pairwise comparison (`preference`): give "cognitive annotation + original question + generated question";
       ask the judge to choose one, output winner ∈ {0,1} (0 = original better, 1 = generated better) and a brief reason.
       **Every call randomizes the positions of the two questions** (default --order random), preventing the model from
       discovering a "who is first" pattern from question index or call order; `presentation` records who is at A,
       `raw_winner` is the raw A/B choice, and `winner` / `winner_label` are already mapped to 0=original / 1=generated,
       so downstream can use them directly; for byte-reproducible control experiments use --order deterministic
       (fixed by seed and question ID).

Output
------
Everything goes to `results/`:
    <input_filename>.eval.<judge_model>_thinking-<on|off>.jsonl       per-question results (one per line)
    <input_filename>.eval.<judge_model>_thinking-<on|off>.summary.json summary metrics
    <input_filename>.eval.<judge_model>_thinking-<on|off>.errors.jsonl failure records
With `--metrics-only`, use `<input_filename>.metrics.jsonl` and call no model.

Core fields per question record:
    id / question (generated) / reference (original) / metrics / quality / preference / judge

Usage
-----
    python Question_Generation_Evaluation.py --dry-run --files question_subgraph_<model>_thinking-off.jsonl --limit 2
    python Question_Generation_Evaluation.py --files question_subgraph_<model>_thinking-off.jsonl --limit 3
    python Question_Generation_Evaluation.py --files a.jsonl b.jsonl --workers 4
    python Question_Generation_Evaluation.py --files a.jsonl --metrics-only            # ROUGE/BLEU only
    python Question_Generation_Evaluation.py --files a.jsonl --model <model_name> --thinking --sample 30
    python Question_Generation_Evaluation.py                                          # evaluate all generated results in current directory
"""

from __future__ import annotations

import argparse
import glob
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
from typing import Any, ClassVar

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
DEFAULT_DATASET_DIR = ROOT / "dataset"                   # Question bank (fallback gold annotation when source is missing)
DEFAULT_RESULTS_DIR = TASK_DIR / "results"               # Evaluation outputs go here

# Model-call configuration (TO BE FILLED)
DEFAULT_MODEL = "TBD (model name)"
DEFAULT_BASE_URL = "TBD (base URL)"
DEFAULT_API_KEY = "TBD (API Key)"


# Prompt version: written into summary files to distinguish batches after revisions
PROMPT_VERSION = "question-eval-v1.0"

# BLEU smoothing function; ROUGE is instantiated on demand in compute_metrics to avoid shared state across threads
_SMOOTHER = SmoothingFunction().method4

# Order randomizer for the pairwise task: SystemRandom uses OS entropy, is thread-safe, and independent of --seed.
# Each call is independently random, so the judge cannot infer which question is the original from question index or file.
_ORDER_RNG = random.SystemRandom()

# Stop the whole batch after this many consecutive questions fail because "thinking consumed the output budget":
# this is a judge configuration issue (model/--max-tokens mismatch); retrying only costs more money.
BUDGET_FAIL_LIMIT = 3

# ---------------------------------------------------------------------------
# Prompts
#
# The two subtasks are independent: system prompts define role and judging discipline; human prompts supply materials and criteria.
# Neither task reveals to the judge "which question is the original", avoiding an unfair advantage.
# Braces in JSON examples must be written as {{ }}; otherwise ChatPromptTemplate treats them as variables.
# ---------------------------------------------------------------------------

QUALITY_SYSTEM_TEMPLATE = """\
你是一位初中数学教研员，负责审核由“解题认知标注”反推出来的新习题。
你的判断要严格但务实：只有当这道题确实能在初中课内完成，且解题过程确实走过标注给出的认知路径时，才算通过。
不要因为题目“看起来不像教材原题”、“所用语言为非中文”而否决它，也不要因为语言流畅就放过路径不吻合的问题。
"""

QUALITY_HUMAN_TEMPLATE = """\
【认知标注：解题认知路径】（共 {n_edges} 步，已按解题发生的先后顺序排列）
{edge_lines}

【待评审习题】
{question}

【评审标准】
1. 自洽可解：条件充分、互不矛盾，不需要标注之外的关键条件，初中课内知识即可完成；
2. 答案确定：设问明确，能写出确定的数、式或结论；不是“说明理由”“举例说明”这类开放设问；
3. 路径一致：解题时必须真实调用标注中的知识点，按标注的关系与顺序推进，
   并达到每一步学习表现指标所要求的能力程度（例如指标要求“判断过程是否正确”，就必须真的出现一次判断）；
4. 表述规范：不依赖图形（题干中没有“如图”“见右图”），公式书写规范，无明显笔误或语病；
5. 难度适切：符合常规初中习题的难度与题量，不是多小问的综合题。

【判定要求】
- 五条同时满足 → pass = 1；出现任一硬性缺陷（条件不足或矛盾、答案不唯一且未说明、
  路径明显不符、依赖图形、无法作答）→ pass = 0。
- reason 用一两句话点出决定性依据，不超过 60 字，不要复述题目，不要分条罗列。

只输出一个 JSON 对象，不要输出任何解释文字，不要使用 Markdown 代码块。格式为：
{{"pass": 1, "reason": "……"}}
"""

PAIRWISE_SYSTEM_TEMPLATE = """\
你是一位初中数学命题评审专家。你会看到同一份“解题认知标注”下的两道习题（题目A、题目B）。
两道题的来源不作说明，请只按题目本身的质量判断：
哪一道更适合承载这条认知路径、更像一道合格的初中数学习题。
"""

PAIRWISE_HUMAN_TEMPLATE = """\
【认知标注：解题认知路径】（共 {n_edges} 步，已按解题发生的先后顺序排列）
{edge_lines}

【题目A】
{question_a}

【题目B】
{question_b}

【比较要求】
- 两道题各自独立完整；不要猜测两道题的来源，也不要假设某一方更接近标注。
- 比较维度：
  ① 条件是否充分自洽、是否可解且答案确定；
  ② 是否真实需要走过标注中的每一步（步数、顺序、推进方式都对得上）；
  ③ 每一步的能力要求（学习表现指标）是否被兑现；
  ④ 语言与公式是否规范、是否依赖图形或外部信息；
  ⑤ 难度与题量是否适合初中常规练习。
- 必须选出一道；若确实难分高下，选条件更充分、路径更贴合、表述更清楚的那道。
- 不要因为“某道更像教材常见题”而偏袒。reason 不超过 60 字，点出决定性的差异。

只输出一个 JSON 对象，不要输出任何解释文字，不要使用 Markdown 代码块。格式为：
{{"winner": "A", "reason": "……"}}
"""


# ---------------------------------------------------------------------------
# Judge output parsing
# ---------------------------------------------------------------------------

def iter_json_objects(text: str) -> list[str]:
    """Scan all top-level balanced {...} fragments in text, skipping braces inside strings.

    Question stems may contain LaTeX (`\\frac{1}{2}`) and multiple text blocks; trying candidates one by one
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
    """Extract the first parsable JSON object from the model reply; raise ValueError on failure."""
    for span in iter_json_objects(text):
        try:
            obj = json.loads(span)
        except json.JSONDecodeError:
            try:
                obj = json.loads(span.replace("“", '"').replace("”", '"'))
            except json.JSONDecodeError:
                continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"No parsable JSON object in reply: {text[:120]!r}")


class JudgeParser(BaseOutputParser[dict]):
    """Parse judge replies into {pass/winner, reason} and normalize values.

    task="quality"    : requires pass ∈ {0,1} (accepts true/false, "通过"/"不通过")
    task="pairwise"   : requires winner ∈ {"A","B"} (accepts "a"/"题目A"/"生成题", etc.)
    Both tasks expect non-empty reason but allow missing (filled with empty string, not treated as failure).

    task is declared as a pydantic field rather than a plain class attribute: BaseOutputParser inherits
    from BaseModel, dynamic assignment on instances is rejected, and declaring it as a field allows
    passing it at construction time.
    """

    task: str = "quality"

    # BaseOutputParser inherits pydantic BaseModel, so class attributes must be annotated with ClassVar
    TRUE_WORDS: ClassVar[tuple[str, ...]] = ("1", "通过", "合格", "true", "yes", "是")
    FALSE_WORDS: ClassVar[tuple[str, ...]] = ("0", "不通过", "不合格", "false", "no", "否")

    # ---- Value normalization ----

    def _normalize_pass(self, value: Any, text: str) -> int:
        """Normalize various spellings to 0/1. Prefer field value; fall back to raw keywords if ambiguous."""
        if isinstance(value, bool):
            return 1 if value else 0
        s = str(value).strip().lower()
        if s in ("1", "1.0"):
            return 1
        if s in ("0", "0.0"):
            return 0
        for w in self.TRUE_WORDS:
            if w in s:
                return 1
        for w in self.FALSE_WORDS:
            if w in s:
                return 0
        # Field value inconclusive: search raw text for decision words (check negation before positive to avoid "不通过" matching "通过")
        body = text[:400]
        if "不通过" in body or "不合格" in body:
            return 0
        if "通过" in body or "合格" in body:
            return 1
        raise ValueError(f"Unable to determine pass value: {value!r}")

    @staticmethod
    def _normalize_winner(value: Any) -> str:
        """Normalize various spellings to "A"/"B"."""
        s = str(value).strip().upper()
        if s.startswith("A") or "题目A" in s or "题A" in s:
            return "A"
        if s.startswith("B") or "题目B" in s or "题B" in s:
            return "B"
        raise ValueError(f"Unable to determine winner value: {value!r}")

    def parse(self, text: str) -> dict:
        obj = load_json_object(text)

        if self.task == "quality":
            raw = next(
                (obj[k] for k in ("pass", "verdict", "result", "是否通过", "通过") if k in obj),
                None,
            )
            if raw is None:
                raise ValueError(f"Missing pass field: {obj}")
            passed = self._normalize_pass(raw, text)
            reason = str(obj.get("reason") or obj.get("理由") or "").strip()
            return {"pass": passed, "reason": reason}

        raw = next(
            (obj[k] for k in ("winner", "choice", "better", "选择", "更优") if k in obj),
            None,
        )
        if raw is None:
            raise ValueError(f"Missing winner field: {obj}")
        winner = self._normalize_winner(raw)
        reason = str(obj.get("reason") or obj.get("理由") or "").strip()
        return {"winner": winner, "reason": reason}


# ---------------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------------

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset_index(dataset_dir: Path) -> dict[str, dict]:
    """Load question bank as {question_id: data}, only used to fall back to original stem and subgraph when generation results lack source."""
    index: dict[str, dict] = {}
    for path in sorted(dataset_dir.glob("*.json")):
        try:
            doc = load_json(path)
        except (json.JSONDecodeError, OSError):
            continue
        qid = doc.get("id") or path.stem
        doc["id"] = qid
        index[qid] = doc
    return index


def resolve_input(raw: str) -> Path:
    """Resolve a filename from CLI to a real path: supports relative CWD and current-directory forms."""
    candidates = [Path(raw), TASK_DIR / raw, ROOT / raw]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise SystemExit(f"[error] Input file not found: {raw}")


def collect_files(args: argparse.Namespace) -> list[Path]:
    """Input file list: --files first (comma-separated), otherwise scan all generation results in the current directory."""
    if args.files:
        raws = [x.strip() for item in args.files for x in str(item).split(",") if x.strip()]
        if not raws:
            raise SystemExit("[error] --files is empty")
        return [resolve_input(x) for x in raws]

    found = sorted(
        Path(p) for p in glob.glob(str(TASK_DIR / "question_*.jsonl"))
    )
    if not found:
        raise SystemExit("[error] No question_*.jsonl found in current directory; specify with --files")
    return [p.resolve() for p in found]


def original_from_dataset(qid: str, dataset_index: dict[str, dict]) -> dict | None:
    """Fall back to dataset/ for original stem and gold annotation subgraph (used when generation record lacks source)."""
    doc = dataset_index.get(qid)
    if not doc:
        return None
    annotation = (doc.get("annotation") or [{}])[0]
    return {
        "question": str(doc.get("question") or "").strip(),
        "edges": annotation.get("subgraph") or [],
    }


def load_items(path: Path, dataset_index: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """Load one generation result file and organize evaluation items.

    Returns (items, skipped):
        items   each contains id / question (generated) / reference (original) / edges (gold subgraph) / meta
        skipped records with missing fields or abnormal status (accounted for in summary, not silently dropped)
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
            generated = str(rec.get("question") or "").strip()
            source = rec.get("source") or {}
            reference = str(source.get("question") or "").strip()
            edges = source.get("edges") or []

            # When source is missing (used --no-source or old files), fall back to dataset/
            if not reference or not edges:
                fallback = original_from_dataset(qid, dataset_index) if qid else None
                if fallback:
                    reference = reference or fallback["question"]
                    edges = edges or fallback["edges"]

            missing = [
                name
                for name, value in (("id", qid), ("question", generated), ("reference", reference))
                if not value
            ]
            if missing:
                skipped.append({"id": qid, "line": lineno, "reason": f"missing fields {missing}"})
                continue
            if not edges:
                skipped.append({"id": qid, "line": lineno, "reason": "missing gold subgraph"})
                continue

            items.append(
                {
                    "id": qid,
                    "question": generated,
                    "reference": reference,
                    "edges": edges,
                    "meta": {
                        "generator_model": rec.get("model"),
                        "scope": rec.get("scope"),
                        "thinking": rec.get("thinking"),
                        "prompt_version": rec.get("prompt_version"),
                    },
                }
            )
    return items, skipped


# ---------------------------------------------------------------------------
# Automatic metrics
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Normalize text before computing metrics.

    - Collapse all whitespace (question stems often contain newlines and full-width spaces);
    - Remove `$` delimiters: `$$x$$` and `$x$` differ only in typesetting and should not affect similarity.
    Formula commands themselves (\\frac, \\triangle, etc.) are kept because they carry mathematical meaning.
    """
    t = str(text or "").replace("\u3000", " ")
    t = t.replace("$", "")
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def compute_metrics(reference: str, candidate: str) -> dict:
    """Compute ROUGE-1/2/L and BLEU-4 (jieba tokenization, same as evaluation.ipynb).

    reference = original question, candidate = generated question. If text or tokenization is empty, return zeros
    to avoid division-by-zero in rouge_chinese / nltk aborting the whole batch.
    """
    ref_tokens = jieba.lcut(normalize_text(reference))
    gen_tokens = jieba.lcut(normalize_text(candidate))
    ref_text = normalize_text(reference)
    gen_text = normalize_text(candidate)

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

    stats: dict[str, Any] = {
        "len_reference": len(ref_text),
        "len_generated": len(gen_text),
        "len_ratio": round(len(gen_text) / len(ref_text), 4) if ref_text else None,
    }
    return {**metrics, **stats}


# ---------------------------------------------------------------------------
# LLM evaluation
# ---------------------------------------------------------------------------

def format_edge_lines(edges: list[dict]) -> str:
    """Render the gold annotation subgraph as 'step i | head —relation→ tail | indicator', consistent with other scripts."""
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
    """Select prompt templates by subtask; system and human prompts correspond one-to-one in both templates."""
    if task == "quality":
        system, human = QUALITY_SYSTEM_TEMPLATE, QUALITY_HUMAN_TEMPLATE
    elif task == "pairwise":
        system, human = PAIRWISE_SYSTEM_TEMPLATE, PAIRWISE_HUMAN_TEMPLATE
    else:
        raise ValueError(f"Unknown subtask: {task}")
    return ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(system),
            HumanMessagePromptTemplate.from_template(human),
        ]
    )


def resolve_thinking_style(model: str, base_url: str, style: str = "auto") -> str:
    """Decide which parameter expresses "thinking on/off".

    Compatible APIs use different parameter names; a wrong name causes no error, only silent ignoring, and consequences are hard to notice:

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
        max_retries=0,              # Retries are controlled by this script to record each failure reason
        model_kwargs={"extra_body": thinking_extra_body(args)},
    )


class JudgeBudgetError(RuntimeError):
    """The judge spent its entire output budget on thinking and returned empty content.

    Typical case: the judge is a reasoning model and --max-tokens caps "thinking + content", so thinking consumes
    the budget, finish_reason=length, content=''. Retrying is identical and only costs more, so raise directly
    for the caller to break the batch.
    """


def reply_diagnostics(response: Any) -> dict:
    """Extract metadata useful for diagnosing "empty content" from a reply (token usage and finish reason)."""
    meta = getattr(response, "response_metadata", None) or {}
    usage = meta.get("token_usage") or getattr(response, "usage_metadata", None) or {}
    details = usage.get("completion_tokens_details") or {}
    completion = usage.get("completion_tokens", usage.get("output_tokens"))
    reasoning = details.get("reasoning_tokens")
    return {
        "finish_reason": meta.get("finish_reason"),
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
    }


def is_budget_exhausted(diag: dict) -> bool:
    """Determine whether empty content is caused by "thinking consuming the output budget".

    Either condition means retry is pointless: finish_reason=length; or thinking tokens already consume
    all output tokens. Only truly "occasional empty replies" (no length, no thinking exhaustion) deserve retry.
    """
    if diag.get("finish_reason") == "length":
        return True
    reasoning = diag.get("reasoning_tokens") or 0
    completion = diag.get("completion_tokens") or 0
    return bool(reasoning and completion and reasoning >= completion)


def preflight(args: argparse.Namespace) -> None:
    """Verify the judge model is available before batch runs and really returns content.

    Sends "please reply ok only". Auth/model-name errors (401/403/404) exit immediately;
    empty content caused by thinking consuming max_tokens also exits immediately -- such config wastes
    thinking tokens on every question, so catching early is cheaper than running the whole batch.
    Other exceptions (network jitter, etc.) only warn and continue.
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
                hint = (
                    "The judge is a reasoning model; --max-tokens caps thinking + content together, and thinking consumed the whole budget. Options:\n"
                    "  1) Disable thinking: --no-thinking (default; if this error persists, the parameter style is wrong -- "
                    "specify --thinking-style thinking_type explicitly);\n"
                    "  2) Increase budget: --max-tokens 4096 (thinking still costs tokens);\n"
                    "  3) Use a non-reasoning judge (--model TBD);\n"
                    "  4) Compute automatic metrics only: --metrics-only (0 API cost)."
                )
                raise SystemExit(
                    "[error] Judge returned empty content: output budget exhausted by thinking"
                    f" (finish_reason={diag['finish_reason']}, "
                    f"completion_tokens={diag['completion_tokens']}, "
                    f"reasoning_tokens={diag['reasoning_tokens']}; "
                    f"current thinking-style={style}).\n" + hint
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
        hint = "Check that --model / --base-url / --api-key are correct."
        if fatal:
            raise SystemExit(f"[error] Judge model preflight failed: {text[:200]}\n{hint}")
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

    Returns (parsed result, descriptions of each failure). Raises RuntimeError after retries are exhausted
    for upper layers to write to the errors file; partial results never enter main results.

    Empty content caused by "thinking consuming the output budget" raises JudgeBudgetError without retry:
    retrying with the same parameters pays thinking cost again, so upper layers break the batch.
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
                # Check budget exhaustion first: reasoning_content is only a thinking fragment and parsing it wastes and misleads
                if is_budget_exhausted(diag):
                    raise JudgeBudgetError(
                        "Reply is empty and the output budget is exhausted"
                        f" (finish_reason={diag['finish_reason']}, "
                        f"completion_tokens={diag['completion_tokens']}, "
                        f"reasoning_tokens={diag['reasoning_tokens']}); "
                        "the judge is still in thinking mode: verify --no-thinking and --thinking-style match the provider convention"
                    )
                # A few reasoning models put content in reasoning_content; if content is present, parse that first
                fallback = (getattr(response, "additional_kwargs", None) or {}).get("reasoning_content")
                if isinstance(fallback, str) and fallback.strip():
                    raw = fallback
                else:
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
      and files, preventing a discoverable "question ID or file order <-> presentation position" pattern.
    - mode="deterministic": fixed by (seed, question ID), for byte-reproducible control experiments.

    The random value is returned and stored in results (`order_draw`) so the order can be recomputed.
    Retries reuse the same draw: retries of one question should not switch positions, which would obscure error attribution.
    """
    if mode == "deterministic":
        draw = random.Random(f"{seed}:{qid}").random()
    else:
        draw = _ORDER_RNG.random()
    return ("generated_first" if draw < 0.5 else "original_first"), draw


def map_winner(choice: str, presentation: str) -> tuple[int, str]:
    """Map the judge's A/B choice back to convention codes; return (winner, winner_label).

    Convention: winner = 0 means original better, = 1 means generated better (consistent with task definition);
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


def evaluate_item(
    item: dict,
    llm: ChatOpenAI,
    prompts: dict[str, ChatPromptTemplate],
    parsers: dict[str, JudgeParser],
    args: argparse.Namespace,
) -> dict:
    """Evaluate one question: compute automatic metrics first (no API), then run the two judge subtasks in order."""
    edge_lines = format_edge_lines(item["edges"])
    n_edges = len(item["edges"])
    metrics = compute_metrics(item["reference"], item["question"])

    record: dict[str, Any] = {
        "id": item["id"],
        "status": "ok",
        "file": args._current_file,          # Injected by caller so it can be aggregated in multiple places
        "question": item["question"],
        "reference": item["reference"],
        "n_edges": n_edges,
        "metrics": metrics,
        "quality": None,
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

    # ---- (1) Quality review: annotation only, no original question ----
    quality, q_errors = call_judge(
        llm,
        prompts["quality"],
        {"n_edges": n_edges, "edge_lines": edge_lines, "question": item["question"]},
        parsers["quality"],
        args.retries,
    )
    quality["errors"] = q_errors
    record["quality"] = quality

    # ---- (2) Pairwise comparison: annotation + two questions; random A/B position each call ----
    presentation, draw = decide_presentation(item["id"], args.seed, args.order)
    if presentation == "original_first":
        text_a, text_b = item["reference"], item["question"]
    else:
        text_a, text_b = item["question"], item["reference"]

    pairwise, p_errors = call_judge(
        llm,
        prompts["pairwise"],
        {"n_edges": n_edges, "edge_lines": edge_lines,
         "question_a": text_a, "question_b": text_b},
        parsers["pairwise"],
        args.retries,
    )
    choice = pairwise.pop("winner")
    winner, winner_label = map_winner(choice, presentation)
    pairwise.update(
        {
            "winner": winner,             # 0 = original better, 1 = generated better
            "winner_label": winner_label,  # original / generated, for human reading and downstream checks
            "raw_winner": choice,          # Raw model choice A/B
            "presentation": presentation,  # Who was placed at A this time
            "original_position": "A" if presentation == "original_first" else "B",
            "order_mode": args.order,
            "order_draw": round(draw, 6),
            "errors": p_errors,
        }
    )
    record["preference"] = pairwise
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


def existing_ids(path: Path, judge_tag: str) -> set[str]:
    """IDs of completed records (status=ok and all judge fields present), for incremental reruns."""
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
            if rec.get("judge", {}).get("tag", judge_tag) != judge_tag:
                continue
            if judge_tag != "metrics" and not (rec.get("quality") and rec.get("preference")):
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
    return f"{safe_name(args.model)}_thinking-{'on' if args.thinking else 'off'}"


def output_paths(input_path: Path, tag: str) -> tuple[Path, Path, Path]:
    """Three paths for one input file: (per-item results, summary, error records), all under results/."""
    if tag == "metrics":
        base = f"{input_path.stem}.metrics"
    else:
        base = f"{input_path.stem}.eval.{tag}"
    results = DEFAULT_RESULTS_DIR
    return (
        results / f"{base}.jsonl",
        results / f"{base}.summary.json",
        results / f"{base}.errors.jsonl",
    )


def mean_of(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 6) if values else None


def summarize(records: list[dict], skipped: list[dict], input_path: Path,
              args: argparse.Namespace) -> dict:
    """Aggregate metrics for one file: average automatic metrics; pass rate / generated-better rate for the two judges."""
    r1 = [r["metrics"]["rouge1"]["fmeasure"] for r in records]
    r2 = [r["metrics"]["rouge2"]["fmeasure"] for r in records]
    rl = [r["metrics"]["rougeL"]["fmeasure"] for r in records]
    bleu = [r["metrics"]["bleu"] for r in records]
    ratios = [r["metrics"]["len_ratio"] for r in records if r["metrics"]["len_ratio"]]
    passes = [r["quality"]["pass"] for r in records if r.get("quality")]
    wins = [r["preference"]["winner"] for r in records if r.get("preference")]

    return {
        "file": str(input_path),
        "n_items": len(records),
        "n_skipped": len(skipped),
        "metrics": {
            "rouge1_f": mean_of(r1),
            "rouge2_f": mean_of(r2),
            "rougeL_f": mean_of(rl),
            "bleu": mean_of(bleu),
            "len_ratio": mean_of(ratios),
        },
        "quality": {
            "n": len(passes),
            "pass_rate": mean_of([float(x) for x in passes]),
        },
        "preference": {
            "n": len(wins),
            "generated_better_rate": mean_of([float(x) for x in wins]),
        },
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


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Question-generation quality evaluation (ROUGE/BLEU + LLM quality review and pairwise comparison)"
    )
    p.add_argument("--files", nargs="+", default=None,
                   help="Generation result files to evaluate (multiple or comma-separated); default: all question_*.jsonl in current directory")
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR,
                   help="Question bank directory (fallback for original question and gold annotation when source is missing)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Judge model name (TBD)")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="API base URL (TBD)")
    p.add_argument("--api-key", default=DEFAULT_API_KEY, help="API key (TBD)")
    p.add_argument("--temperature", type=float, default=0.0, help="Judge sampling temperature (default 0)")
    p.add_argument("--max-tokens", type=int, default=512, help="Judge max output tokens per call (default 512)")
    p.add_argument("--timeout", type=int, default=120, help="Request timeout in seconds (default 120)")
    p.add_argument("--retries", type=int, default=2, help="Retries after a subtask parse/call failure")
    p.add_argument("--workers", type=int, default=2,
                   help="Number of questions evaluated in parallel (each thread handles one question; "
                        "subtasks run serially per question (quality review -> pairwise comparison); "
                        "total calls = questions x 2, independent of workers)")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable thinking mode for the judge (off by default)")
    p.add_argument("--thinking-style", choices=["auto", "thinking_type", "enable_thinking"],
                   default="auto",
                   help="Parameter style for thinking mode: auto=default enable_thinking; thinking_type sends "
                        "{'thinking':{'type':...}}; enable_thinking sends {'enable_thinking':...}")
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
    """No API call: print prompt examples, record scale, metric examples and estimated call count."""
    for path in files:
        items, skipped = load_items(path, args._dataset_index)
        picked = select_items(items, args)
        print(f"\n===== {path.name} =====")
        print(f"Evaluable {len(items)}, skipped {len(skipped)}, selected {len(picked)}")
        if not picked:
            if skipped[:3]:
                print(f"Skipped examples: {skipped[:3]}")
            continue

        sample = picked[0]
        metrics = compute_metrics(sample["reference"], sample["question"])
        print(f"Metric example ({sample['id']}): "
              f"R1-F={metrics['rouge1']['fmeasure']:.4f} "
              f"R2-F={metrics['rouge2']['fmeasure']:.4f} "
              f"RL-F={metrics['rougeL']['fmeasure']:.4f} "
              f"BLEU={metrics['bleu']:.4f}")

        if args.metrics_only:
            print("(--metrics-only: no model calls, prompts not rendered)")
            continue

        edge_lines = format_edge_lines(sample["edges"])
        n_edges = len(sample["edges"])
        print(f"\n----- Subtask (1) quality review prompt (question {len(sample['question'])} chars) -----")
        q_msgs = build_prompt("quality").format_messages(
            n_edges=n_edges, edge_lines=edge_lines, question=sample["question"]
        )
        for msg in q_msgs:
            print(f"[{type(msg).__name__}] {msg.content}")

        presentation, draw = decide_presentation(sample["id"], args.seed, args.order)
        a, b = ((sample["reference"], sample["question"])
                if presentation == "original_first" else (sample["question"], sample["reference"]))
        print(f"\n----- Subtask (2) pairwise comparison prompt (order mode: {args.order}, "
              f"this run {presentation}, draw {draw:.4f}) -----")
        p_msgs = build_prompt("pairwise").format_messages(
            n_edges=n_edges, edge_lines=edge_lines, question_a=a, question_b=b
        )
        for msg in p_msgs:
            print(f"[{type(msg).__name__}] {msg.content}")

        print(f"\nEstimated calls: {len(picked)} questions x 2 subtasks = {len(picked) * 2} (plus 1 preflight)")
    return 0


def evaluate_file(path: Path, args: argparse.Namespace,
                  llm: ChatOpenAI | None,
                  prompts: dict[str, ChatPromptTemplate],
                  parsers: dict[str, JudgeParser]) -> dict | None:
    """Evaluate one file: load records -> deduplicate -> concurrent scoring -> write -> return summary."""
    items, skipped = load_items(path, args._dataset_index)
    tag = judge_tag(args)
    out_path, summary_path, errors_path = output_paths(path, tag)

    done = set() if args.overwrite else existing_ids(out_path, tag)
    picked = [it for it in select_items(items, args) if it["id"] not in done]

    print(f"\n===== {path.name} =====")
    print(f"[info] judge={tag}; evaluable {len(items)}; skipped completed {len(select_items(items, args)) - len(picked)}; "
          f"pending {len(picked)}")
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
    # With --overwrite clear the main result file first: otherwise reruns append duplicates and double-count in summaries
    if args.overwrite and out_path.exists():
        out_path.unlink()
    args._current_file = path.name
    records: list[dict] = []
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
                records.append(record)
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
        # Explicitly report how many questions were not run, avoiding the impression that "everything failed"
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


def print_report(summaries: list[dict]) -> None:
    """CLI summary table: one row per input file for comparing generation models horizontally."""
    if not summaries:
        return
    header = (
        f"{'File':<52}{'N':>6}{'R1-F':>8}{'R2-F':>8}{'RL-F':>8}"
        f"{'BLEU':>8}{'Pass':>8}{'GenWin':>9}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for s in summaries:
        name = Path(s["file"]).name
        if len(name) > 50:
            name = name[:24] + "…" + name[-24:]
        m, q, p = s["metrics"], s["quality"], s["preference"]

        def fmt(value: float | None, scale: float = 1.0, suffix: str = "") -> str:
            return "-" if value is None else f"{value * scale:.1f}{suffix}" if scale != 1 else f"{value:.3f}"

        print(
            f"{name:<52}{s['n_items']:>6}{fmt(m['rouge1_f']):>8}{fmt(m['rouge2_f']):>8}"
            f"{fmt(m['rougeL_f']):>8}{fmt(m['bleu']):>8}"
            f"{fmt(q['pass_rate'], 100, '%'):>8}{fmt(p['generated_better_rate'], 100, '%'):>9}"
        )
    print("=" * len(header))
    print("Note: R1/R2/RL use F1; Pass = rate of subtask (1) pass=1; "
          "GenWin = rate subtask (2) prefers generated (otherwise original better).")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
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
        prompts = {"quality": build_prompt("quality"), "pairwise": build_prompt("pairwise")}
        parsers = {"quality": JudgeParser(task="quality"), "pairwise": JudgeParser(task="pairwise")}
        preflight(args)
        llm = make_llm(args)

    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[info] Files to evaluate: {len(files)}; results dir={DEFAULT_RESULTS_DIR}")
    print(f"[info] judge={judge_tag(args)}; thinking={'on' if args.thinking else 'off'}")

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
