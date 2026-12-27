#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Question_Generation.py — Question-generation ability test (reverse task: "annotation -> question stem", single output).

Task overview
-------------
Each item in `dataset/` is the forward product of "question -> solution cognition annotation":
    question stem (question) + knowledge subgraph (subgraph) + reasoning steps (reasoning_steps) + final result (result)
This script does the reverse: **give the model only the annotation and ask it to produce a new question stem**,
yielding "another question under the same cognitive path" for quality comparison with the original.

The model is called once: given a cognitive annotation, directly output one question stem, with no answer or solution.

Three information scopes (--scope, corresponding to the three-level granularity: node -> relation -> indicator)
------------------------------------------------------------------
    nodes     knowledge points only: list only the names of knowledge points involved in the subgraph;
    relations knowledge points + cognitive relations: list "predecessor —relation→ successor" in solution order;
    subgraph  full knowledge subgraph (default): on top of relations, also give each step's learning performance
              indicator (how far to push), i.e. all information in dataset's annotation.subgraph.

None of the three scopes provides the original question, reasoning steps, or final result, so there is no answer leak;
finer scope gives stronger structural constraints, so theoretically the generated question fits the original path better.

Prompt design
-------------
- System prompt (shared by all scopes): role -> task -> six hard constraints (self-consistent and solvable, path-consistent,
  determinate question, no reliance on figures, self-chosen context, controllable length) -> writing conventions -> output requirements.
- Human prompt (one per scope): cognitive annotation list + scope-specific requirements.
- "No reliance on figures" is necessary: the dataset has no figures; a stem saying "as shown" would be unsolvable.
- Output requirement is **plain-text stem**, not JSON: stems contain much inline LaTeX (`$$\frac{1}{2}$$`),
  JSON output is easily broken by backslash escapes; plain text + cleaner is more robust.

Output
------
Results are appended line by line to `question_<scope>_<model>_thinking-<on|off>.jsonl` in the current directory; core fields are
`id` (question ID) and `question` (newly generated stem), plus model, scope, thinking mode, latency, tokens,
and original-question summary (for manual comparison; disable with --no-source).
Failed calls or parses go to the same-name `.errors.jsonl`, not polluting main results.
On startup, successful `id`s in main results are skipped, so the same command can be rerun for incremental completion;
`--overwrite` forces rerun.

Usage
-----
    python Question_Generation.py --dry-run                       # render prompts only, no API call
    python Question_Generation.py --limit 1                       # debug: 1 question (1 call)
    python Question_Generation.py --id <question_id>              # specific question
    python Question_Generation.py --scope nodes --limit 3         # knowledge-points-only scope
    python Question_Generation.py --scope relations --workers 4   # knowledge points + relations scope
    python Question_Generation.py --workers 8                     # full run (default full-subgraph scope)
    python Question_Generation.py --thinking --workers 8          # enable thinking mode

By default results are written to question_<scope>_<model>_thinking-off.jsonl in the current directory;
with --thinking they go to ..._thinking-on.jsonl, so the two modes never mix.
"""

from __future__ import annotations

import argparse
import json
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

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_community.chat_models import ChatOpenAI

# Per project convention, use the langchain_community version of ChatOpenAI;
# its deprecation warning pollutes CLI output, so suppress it by message pattern.
warnings.filterwarnings("ignore", message=".*ChatOpenAI.*", category=DeprecationWarning)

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
DEFAULT_DATASET_DIR = ROOT / "dataset"                   # 2,015 questions (with gold annotations)

# Model-call configuration (TO BE FILLED)
DEFAULT_MODEL = "TBD (model name)"
DEFAULT_BASE_URL = "TBD (base URL)"
DEFAULT_API_KEY = "TBD (API Key)"

# Prompt version: written into each record to distinguish batches after prompt revisions
PROMPT_VERSION = "reverse-question-v1.0"

# Three information scopes. Names are used in CLI and filenames; Chinese names are used for display and prompt headings.
SCOPES = ("nodes", "relations", "subgraph")
SCOPE_NAME = {
    "nodes": "核心知识点",
    "relations": "认知推进路径（知识点 + 关系）",
    "subgraph": "完整认知路径（知识点 + 关系 + 学习表现指标）",
}


# ---------------------------------------------------------------------------
# Prompts
#
# The system prompt is shared by all three scopes: scope differences only affect "how much annotation information
# is given"; the question-posing specification itself stays unchanged so results are comparable.
# Note: literal braces in templates must be written as {{ }}; otherwise ChatPromptTemplate treats them
# as variable placeholders (`$$\underline{}$$` is one example).
# ---------------------------------------------------------------------------

SYSTEM_TEMPLATE = """\
你是一位初中数学专家教师，熟悉初中数学的知识结构、常见题型与命题规范。
这是一项命题任务：你拿到预期**解题认知标注**，然后生成一道**全新**的初中数学习题，使解题者解这道新题时走过的认知路径与标注一致。

【任务】
根据下面给出的认知标注，设计一道自洽、可解、答案确定的初中数学习题，仅输出题干文本。

【必须满足的条件】
1. 自洽可解：条件充分、互不矛盾，不需要标注之外的关键条件，初中生用课内知识即可完成。
2. 路径一致：解这道新题时真实发生的认知推进，要与标注所给的层级对得上——
   标注给了知识点，这些知识点就必须被真正调用；标注给了关系，推进方式与先后顺序就要一致；
   标注给了学习表现指标，每一步就要真的达到该指标所要求的能力程度。
   不要为了凑条件而引入标注之外的主要知识点；必要的基础运算、等式与图形基本性质可以出现。
3. 设问确定：只有一个明确的设问，答案可以写成具体的数、式子或结论；
   不要出现“请说明理由”“举例说明”“谈谈你的想法”这类无法判定的开放设问。
4. 不依赖图形：所有条件必须用文字和式子交代清楚，题干中不得出现“如图”“见右图”等字样。
5. 情境自拟：具体数据、字母与背景由你设计，不要求与原题相同，也不要直接复述常见教材原题；
   背景可用生活情境，但不要依赖物理、化学等其他学科的知识或结论。
6. 篇幅可控：常规习题体量，一般不超过 250 字；不要写成多小问的综合题。

【书写规范】
- 只写题干正文：不要题号、分值、答案、解析、提示、点评，也不要写“解：”“已知：”这类板书式前缀。
- 数学式子一律用 LaTeX 写在 $$...$$ 中，例如 $$y=x^2-5x+6$$、$$\\frac{{1}}{{2}}$$；
  不要使用单个 $ 包裹，也不要使用 \\( \\) 或 \\[ \\]。
- 若有填空，用 $$\\underline{{}}$$ 表示待填处。
- 用中文表述，语言简洁，不使用“我们”“让我们”这类讲课口吻，不要自问自答。
- 以句号或问号结尾。

【输出要求】
直接输出题干正文，前后不要加任何说明文字，不要使用 Markdown 代码块，不要输出 JSON。
若标注信息较弱（例如只给了知识点），只需保证这些知识点都被真正用到，其余细节自由设计；
不要输出“信息不足”“无法生成”之类的说明，也不要反问。
"""

# ---- Scope 1: knowledge points only ----------------------------------------
HUMAN_TEMPLATE_NODES = """\
【认知标注：核心知识点】（共 {n_nodes} 个，解题时都应被真正调用）
{node_lines}

【本题的具体要求】
- 设计一道题，使解题过程必须调用上面全部 {n_nodes} 个知识点；
  不要引入清单之外的任何主要知识点（必要的基础运算与图形基本性质除外）。
- 标注信息只到知识点这一级：这些知识点之间如何衔接、每一步做到什么程度，由你合理安排。
- 直接输出题干正文。
"""

# ---- Scope 2: knowledge points + cognitive relations -----------------------
HUMAN_TEMPLATE_RELATIONS = """\
【认知标注：认知推进路径】（共 {n_edges} 步，已按解题发生的先后顺序排列）
{relation_lines}

【本题的具体要求】
- 解这道新题的过程必须恰好按上面 {n_edges} 步推进：第 i 步完成第 i 条关系所描述的推进，
  不增步、不减步，顺序不变。
- 写法「前继 —关系→ 后继」表示从前一个知识点推进到后一个知识点；
  标为“自相关”的关系表示在**同一个知识点内部**完成一次能力递进（如从辨识到运用），不跨知识点。
- 标注只给出推进路径，具体的条件、数据与计算由你设计，但每一步都要有真实的发生位置。
- 直接输出题干正文。
"""

# ---- Scope 3: full subgraph (relations + indicators) -----------------------
HUMAN_TEMPLATE_SUBGRAPH = """\
【认知标注：完整认知路径】（共 {n_edges} 步，已按解题发生的先后顺序排列）
{subgraph_lines}

【本题的具体要求】
- 解这道新题的过程必须恰好按上面 {n_edges} 步推进：第 i 步对应第 i 条边，不增步、不减步。
- 每条边末尾是该步的“学习表现指标”，表示这一步必须真实达到的能力程度。
  例如指标为“能够辨识出二次函数表达式”，这一步就必须真的出现“从若干式子中辨认出二次函数表达式”
  的动作，而不是仅仅算出一个数；指标为“能判断求解过程是否正确”，就必须真的出现一次判断对错的动作。
- “自相关”表示知识点内部的**能力递进**（辨识 → 理解 → 运用 → 综合），不跨知识点；
  同一知识点上出现多条自相关边时，说明该知识点内部要连续完成几次不同层次的能力推进。
- 具体的条件、数据与计算由你设计，但要让每一条指标都有兑现的机会。
- 直接输出题干正文。
"""

HUMAN_TEMPLATES = {
    "nodes": HUMAN_TEMPLATE_NODES,
    "relations": HUMAN_TEMPLATE_RELATIONS,
    "subgraph": HUMAN_TEMPLATE_SUBGRAPH,
}


# ---------------------------------------------------------------------------
# Output parser
# ---------------------------------------------------------------------------

class StemParser(BaseOutputParser[str]):
    """Clean the model reply into one clean question stem.

    Plain text needs no JSON parsing, but must handle the model's common "writes a bit too much":
        1. Strip Markdown code fences;
        2. Remove leading label lines/intros such as "题干：" or "下面是我设计的题目：";
        3. Truncate at standalone "答案：/解析：/点评：" sections (models sometimes add answers);
        4. Remove overall wrapping quotes/book-title brackets;
        5. Normalize inline `$...$` to dataset style `$$...$$`;
        6. Validate: reasonable length, contains Chinese, looks like a question stem (otherwise raise for outer retry).
    """

    # BaseOutputParser inherits pydantic BaseModel, so class attributes must be annotated with ClassVar
    MIN_CHARS: ClassVar[int] = 8
    MAX_CHARS: ClassVar[int] = 800           # Longer than this usually means the solution was included

    # Standalone label lines such as "题干：", "【题目】", "**新题**："
    LABEL_LINE: ClassVar[re.Pattern] = re.compile(
        r"^\s*(?:#{1,6}\s*)?(?:\*{0,2})"
        r"【?(?:题干|题目|新题|习题|问题|生成结果|结果|题目如下)(?:】\*{0,2})?"
        r"\s*[:：]?\s*$"
    )
    # Inline label prefix on the first line: "题干：xxx"
    LABEL_PREFIX: ClassVar[re.Pattern] = re.compile(
        r"^\s*(?:#{1,6}\s*)?(?:\*{0,2})"
        r"【?(?:题干|题目|新题|习题|问题)(?:】\*{0,2})?"
        r"\s*[:：]\s*"
    )
    # Start line of trailing sections such as answer/analysis
    TRAILER_LINE: ClassVar[re.Pattern] = re.compile(
        r"^\s*(?:#{1,6}\s*)?(?:\*{0,2})"
        r"【?(?:参考答案|答案|解析|解答|分析|提示|点评|说明|备注|注)(?:】\*{0,2})?"
        r"\s*[:：]"
    )
    # Inline parenthesized answer: "（答案：……）"
    INLINE_ANSWER: ClassVar[re.Pattern] = re.compile(
        r"[（(]\s*(?:参考答案|答案|解析|解答)\s*[:：]"
    )
    # Check whether a line is an intro sentence: short, contains "题目/题干/如下", and ends with a colon
    INTRO_HINT: ClassVar[re.Pattern] = re.compile(r"(?:题目|题干|习题|新题|如下)")
    # Paired single-dollar signs (inline LaTeX); $$...$$ is not matched by this pattern
    SINGLE_DOLLAR: ClassVar[re.Pattern] = re.compile(
        r"(?<!\$)\$(?!\$)([^$\n]{1,200}?)(?<!\$)\$(?!\$)"
    )

    # ---------------- Internal cleanup steps ----------------

    @staticmethod
    def _strip_fence(text: str) -> str:
        """Remove Markdown code-fence lines while keeping inner content."""
        if "```" not in text:
            return text
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        return "\n".join(lines)

    @classmethod
    def _is_intro_line(cls, line: str) -> bool:
        """Check whether a line is an intro like "下面是我为你设计的题目："."""
        s = line.strip().strip("*").strip()
        if not s or len(s) > 40:
            return False
        # Ending with a colon and mentioning 题目/题干/如下 is treated as an intro
        return s.endswith(("：", ":")) and bool(cls.INTRO_HINT.search(s))

    @classmethod
    def _clean_lines(cls, text: str) -> str:
        """Line-by-line cleanup: strip fences, remove intros and label lines, truncate at answer sections."""
        lines = cls._strip_fence(text).splitlines()

        # 1) Remove leading blank lines, intros, and label lines
        i = 0
        while i < len(lines):
            s = lines[i].strip()
            if not s or cls.LABEL_LINE.match(s) or cls._is_intro_line(s):
                i += 1
                continue
            break
        lines = lines[i:]

        # 2) Truncate at standalone sections such as "答案：" / "解析："
        for j, line in enumerate(lines):
            if cls.TRAILER_LINE.match(line):
                lines = lines[:j]
                break

        text = "\n".join(lines)

        # 3) Remove inline label prefixes on first line and inline "（答案：……）"
        text = cls.LABEL_PREFIX.sub("", text, count=1)
        parts = cls.INLINE_ANSWER.split(text, maxsplit=1)
        if parts:
            text = parts[0].rstrip("（( \t")
        return text

    @staticmethod
    def _strip_wrapping(text: str) -> str:
        """Remove overall wrapping quotes/book-title brackets (only when they pair at both ends)."""
        s = text.strip().strip("*").strip()
        pairs = [('"', '"'), ("'", "'"), ("“", "”"), ("「", "」"), ("『", "』")]
        for left, right in pairs:
            if len(s) > 2 and s.startswith(left) and s.endswith(right):
                inner = s[len(left):-len(right)].strip()
                # Treat as "fully wrapped" only when no matching quote remains inside
                if left not in inner and right not in inner:
                    s = inner
        return s

    @classmethod
    def _normalize_latex(cls, text: str) -> str:
        """Normalize inline `$...$` to dataset style `$$...$$`.

        All formulas in the dataset use `$$...$$` (even inline in a sentence), while models often write single `$`.
        Only "paired and single-line" forms are converted; existing `$$...$$` is untouched to avoid breaking formulas.
        """
        return cls.SINGLE_DOLLAR.sub(lambda m: f"$${m.group(1)}$$", text)

    @staticmethod
    def _tidy(text: str) -> str:
        """Final tidy-up: strip trailing spaces, collapse multiple blank lines into one, remove leftover ** emphasis."""
        lines = [ln.rstrip() for ln in text.splitlines()]
        out: list[str] = []
        for ln in lines:
            if not ln.strip():
                if out and out[-1] != "":
                    out.append("")
                continue
            out.append(ln)
        s = "\n".join(out).strip()
        s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)      # Remove leftover bold markers
        return s.strip()

    # ---------------- Public interface ----------------

    def parse(self, text: str) -> str:
        if not isinstance(text, str):
            text = str(text)
        stem = self._tidy(
            self._normalize_latex(self._strip_wrapping(self._clean_lines(text)))
        )

        if not stem:
            raise OutputParserException("Cleaned question stem is empty")
        if len(stem) < self.MIN_CHARS:
            raise OutputParserException(f"Question stem too short ({len(stem)} chars): {stem!r}")
        if len(stem) > self.MAX_CHARS:
            raise OutputParserException(
                f"Question stem too long ({len(stem)} chars); appears to include a solution: {stem[:80]!r}..."
            )
        if not re.search(r"[\u4e00-\u9fff]", stem):
            raise OutputParserException(f"Question stem contains no Chinese: {stem[:80]!r}")
        return stem


# ---------------------------------------------------------------------------
# Data loading and annotation rendering
# ---------------------------------------------------------------------------

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset(dataset_dir: Path) -> dict[str, dict]:
    """Load question bank as {question_id: data}, sorted by filename for stable, reproducible selection order."""
    index: dict[str, dict] = {}
    for path in sorted(dataset_dir.glob("*.json")):
        try:
            item = load_json(path)
        except json.JSONDecodeError:
            print(f"[warn] Skipping unparsable file: {path.name}", file=sys.stderr)
            continue
        qid = item.get("id") or path.stem
        item["id"] = qid
        index[qid] = item
    return index


def get_subgraph(item: dict) -> list[dict]:
    """Take the (single) gold annotation subgraph; return an empty list if data is missing."""
    annotation = (item.get("annotation") or [{}])[0]
    return annotation.get("subgraph") or []


def collect_nodes(subgraph: list[dict]) -> list[str]:
    """Collect knowledge-point names involved in the subgraph in order of appearance (deduplicated, order preserved)."""
    seen: dict[str, None] = {}
    for edge in subgraph:
        for key in ("source", "target"):
            name = str(edge.get(key) or "").strip()
            if name:
                seen.setdefault(name, None)
    return list(seen)


def format_arrow(edge: dict) -> str:
    """Relation arrow: -> for directed; — for undirected (比较对比, 建模构建)."""
    relation = str(edge.get("relation") or "").strip()
    if edge.get("directed", True):
        return f"—{relation}→"
    return f"—{relation}（无向）—"


def format_node_lines(nodes: list[str]) -> str:
    """Scope 1 list: only knowledge-point names, without exposing relations or order."""
    return "\n".join(f"- {name}" for name in nodes)


def format_relation_lines(subgraph: list[dict]) -> str:
    """Scope 2 list: index + 'predecessor —relation→ successor', without indicator text."""
    lines: list[str] = []
    for i, edge in enumerate(subgraph, 1):
        source = str(edge.get("source") or "").strip()
        target = str(edge.get("target") or "").strip()
        lines.append(f"第{i}步 | {source} {format_arrow(edge)} {target}")
    return "\n".join(lines)


def format_subgraph_lines(subgraph: list[dict]) -> str:
    """Scope 3 list: scope 2 plus the edge's learning performance indicator."""
    lines: list[str] = []
    for i, edge in enumerate(subgraph, 1):
        source = str(edge.get("source") or "").strip()
        target = str(edge.get("target") or "").strip()
        indicator = " ".join(str(edge.get("indicator") or "").split())
        lines.append(f"第{i}步 | {source} {format_arrow(edge)} {target} | {indicator}")
    return "\n".join(lines)


def build_inputs(item: dict, scope: str) -> dict[str, Any]:
    """Build template variables for the scope: fill only keys actually used by that scope's template to avoid extra-variable errors."""
    subgraph = get_subgraph(item)

    if scope == "nodes":
        nodes = collect_nodes(subgraph)
        return {"n_nodes": len(nodes), "node_lines": format_node_lines(nodes)}
    if scope == "relations":
        return {
            "n_edges": len(subgraph),
            "relation_lines": format_relation_lines(subgraph),
        }
    return {
        "n_edges": len(subgraph),
        "subgraph_lines": format_subgraph_lines(subgraph),
    }


def build_source(item: dict, with_source: bool = True) -> dict | None:
    """Store the original stem and annotation summary in results for manual per-question comparison (not part of the prompt)."""
    if not with_source:
        return None
    annotation = (item.get("annotation") or [{}])[0]
    subgraph = annotation.get("subgraph") or []
    return {
        "question": str(item.get("question") or "").strip(),
        "n_nodes": len(collect_nodes(subgraph)),
        "nodes": collect_nodes(subgraph),
        "n_edges": len(subgraph),
        "edges": [
            {
                "source": edge.get("source"),
                "relation": edge.get("relation"),
                "target": edge.get("target"),
                "indicator": edge.get("indicator"),
                "edge_id": edge.get("edge_id"),
            }
            for edge in subgraph
        ],
        "check": annotation.get("check"),
    }


# ---------------------------------------------------------------------------
# Per-question execution
# ---------------------------------------------------------------------------

def safe_model_name(model: str) -> str:
    """Model name -> safe filename fragment."""
    return re.sub(r"[^0-9A-Za-z._-]+", "-", model).strip("-") or "model"


def extract_usage(response: Any) -> dict:
    """Handle token usage fields across versions."""
    usage = getattr(response, "usage_metadata", None) or {}
    if not usage:
        usage = (getattr(response, "response_metadata", None) or {}).get("token_usage", {}) or {}
    return {
        "prompt_tokens": usage.get("input_tokens", usage.get("prompt_tokens")),
        "completion_tokens": usage.get("output_tokens", usage.get("completion_tokens")),
        "total_tokens": usage.get("total_tokens"),
    }


def run_one(
    item: dict,
    prompt: ChatPromptTemplate,
    llm: ChatOpenAI,
    parser: StemParser,
    scope: str,
    retries: int,
    with_source: bool,
    thinking: bool,
) -> dict:
    """Single question, single output: render prompt -> call model -> clean/parse -> retry -> build record.

    Retries apply only to "call exception" and "cleaned text does not look like a question stem";
    every failure reason is recorded in errors, and finally failed records are written by the caller
    to the errors file, not main results.
    `thinking` is passed explicitly by the caller and written as-is into the record: the server may
    ignore enable_thinking, so the script's requested setting is authoritative for post-hoc checks.
    """
    inputs = build_inputs(item, scope)
    messages = prompt.format_messages(**inputs)
    prompt_chars = sum(len(str(m.content)) for m in messages)
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    errors: list[str] = []
    for attempt in range(1, retries + 2):              # 1 normal attempt + retries extra attempts
        started = time.time()
        try:
            response = llm.invoke(messages)
            latency = time.time() - started
            raw = response.content if isinstance(response.content, str) else str(response.content)
            stem = parser.parse(raw)
            return {
                "id": item["id"],
                "question": stem,
                "status": "ok",
                "model": llm.model_name,
                "scope": scope,
                "prompt_version": PROMPT_VERSION,
                "temperature": llm.temperature,
                "thinking": bool(thinking),
                "attempts": attempt,
                "n_chars": len(stem),
                "prompt_chars": prompt_chars,
                "latency_s": round(latency, 3),
                "usage": extract_usage(response),
                "finish_reason": (getattr(response, "response_metadata", None) or {}).get("finish_reason"),
                "raw": raw,
                "source": build_source(item, with_source),
                "timestamp": now,
            }
        except OutputParserException as exc:
            errors.append(f"attempt{attempt}: parser: {exc}")
        except Exception as exc:                        # Network / auth / rate-limit errors
            errors.append(f"attempt{attempt}: {type(exc).__name__}: {exc}")

    return {
        "id": item["id"],
        "status": "error",
        "model": llm.model_name,
        "scope": scope,
        "prompt_version": PROMPT_VERSION,
        "temperature": llm.temperature,
        "thinking": bool(thinking),
        "errors": errors,
        "prompt_chars": prompt_chars,
        "timestamp": now,
    }


# ---------------------------------------------------------------------------
# Result file I/O (append + deduplication)
# ---------------------------------------------------------------------------

def existing_ids(results_path: Path, scope: str, thinking: bool) -> set[str]:
    """Read IDs of successful records with the same scope and thinking mode for incremental skipping.

    Default filenames separate scope and thinking mode; filtering by fields here additionally
    prevents cross-skipping when someone uses --out to write different scopes/modes into one file
    (one extra safeguard compared with other task scripts that rely only on filenames).
    Historical records missing the thinking field are treated as "thinking off".
    """
    ids: set[str] = set()
    if not results_path.exists():
        return ids
    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("status") != "ok":
                continue
            if record.get("scope", scope) != scope:
                continue
            if bool(record.get("thinking", False)) != bool(thinking):
                continue
            qid = record.get("id")
            if qid:
                ids.add(qid)
    return ids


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


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Question generation test (annotation -> stem, single output): "
                    "results written to question_<scope>_<model>_thinking-<on|off>.jsonl"
    )
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR,
                   help="Question bank directory (default: dataset/)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model name under test (TBD)")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="API base URL (TBD)")
    p.add_argument("--api-key", default=DEFAULT_API_KEY, help="API key (TBD)")
    p.add_argument("--scope", default="relations", choices=list(SCOPES),
                   help="Information scope: nodes=knowledge points only / relations=knowledge points+relations / subgraph=full subgraph (default)")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="Sampling temperature (default 0; increase for more diverse questions at the cost of reproducibility)")
    p.add_argument("--max-tokens", type=int, default=1024, help="Max output tokens per call (default 1024)")
    p.add_argument("--timeout", type=int, default=120, help="Request timeout in seconds (default 120)")
    p.add_argument("--retries", type=int, default=2, help="Retries after parse/call failure (default 2)")
    p.add_argument("--workers", type=int, default=8, help="Number of worker threads (default 8)")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable thinking mode (off by default; use --thinking to enable, --no-thinking to disable explicitly)")
    p.add_argument("--limit", type=int, default=0, help="Run only the first N questions (0 = unlimited)")
    p.add_argument("--sample", type=int, default=0, help="Randomly sample N questions (takes priority over --limit)")
    p.add_argument("--seed", type=int, default=42, help="Random sampling seed (default 42)")
    p.add_argument("--id", dest="ids", default="", help="Specific question IDs, comma-separated")
    p.add_argument("--out", type=Path, default=None,
                   help="Result file path (default: question_<scope>_<model>_thinking-<on|off>.jsonl in the current directory)")
    p.add_argument("--overwrite", action="store_true", help="Ignore deduplication and rerun completed questions")
    p.add_argument("--no-source", action="store_true", help="Do not save original stem and annotation summary in results")
    p.add_argument("--dry-run", action="store_true", help="Only render prompts and estimate size; no API calls")
    return p.parse_args(argv)


def select_items(args: argparse.Namespace, index: dict[str, dict]) -> list[dict]:
    """Select questions: --id first, then --sample, then --limit; default all."""
    if args.ids:
        wanted = [x.strip() for x in args.ids.split(",") if x.strip()]
        missing = [x for x in wanted if x not in index]
        if missing:
            raise SystemExit(f"[error] IDs not found in the dataset: {missing}")
        return [index[x] for x in wanted]

    all_ids = sorted(index)
    if args.sample > 0:
        rng = random.Random(args.seed)
        picked = sorted(rng.sample(all_ids, min(args.sample, len(all_ids))))
        return [index[x] for x in picked]
    if args.limit > 0:
        return [index[x] for x in all_ids[: args.limit]]
    return [index[x] for x in all_ids]


def build_prompt(scope: str) -> ChatPromptTemplate:
    """All scopes share the system persona; only the annotation list and scope-specific requirements in the human prompt change."""
    if scope not in HUMAN_TEMPLATES:
        raise ValueError(f"Unknown scope: {scope}")
    return ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(SYSTEM_TEMPLATE),
            HumanMessagePromptTemplate.from_template(HUMAN_TEMPLATES[scope]),
        ]
    )


def make_llm(args: argparse.Namespace) -> ChatOpenAI:
    """Build ChatOpenAI; thinking mode is declared explicitly via extra_body, not relying on server defaults."""
    return ChatOpenAI(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        max_retries=0,          # Retries are controlled by this script to record each failure reason
        model_kwargs={"extra_body": {"enable_thinking": bool(args.thinking)}},
    )


def output_filename(scope: str, model: str, thinking: bool) -> str:
    """Output filename: encode both scope and thinking mode to keep different settings in separate files.

    Consistent with other tasks' results_<model>_thinking-on/off.jsonl:
    thinking off also carries the thinking-off suffix, making the "default setting" explicit in the filename,
    avoiding the ambiguity of "suffix = thinking on, no suffix = unknown".
    """
    tag = "thinking-on" if thinking else "thinking-off"
    return f"question_{scope}_{safe_model_name(model)}_{tag}.jsonl"


def default_out_path(args: argparse.Namespace) -> Path:
    """Default output path: question_<scope>_<model>_thinking-<on|off>.jsonl in the current directory."""
    return TASK_DIR / output_filename(args.scope, args.model, args.thinking)


def preflight_thinking(args: argparse.Namespace) -> None:
    """Send one tiny request before batch runs to confirm the server accepts the thinking-mode setting.

    Background: some models only allow thinking enabled and return HTTP 400 when enable_thinking=false.
    Without preflight, the whole first round would be recorded as failures.
    Sending "please reply ok only" costs almost nothing; warnings other than "cannot disable thinking" are logged
    without blocking, so network jitter is not mistaken for a config error.
    """
    probe = ChatOpenAI(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        temperature=0,
        max_tokens=16,
        timeout=min(args.timeout, 60),
        max_retries=0,
        model_kwargs={"extra_body": {"enable_thinking": bool(args.thinking)}},
    )
    try:
        probe.invoke("请只回复 ok")
    except Exception as exc:  # noqa: BLE001
        text = str(exc)
        lowered = text.lower()
        cannot_disable = not args.thinking and (
            "1210" in text
            or "不支持关闭思考" in text
            or "not support" in lowered
            or "only support" in lowered
        )
        if cannot_disable:
            raise RuntimeError(
                f"Model {args.model} does not support disabling thinking mode (server returned 400). "
                "Run with --thinking, or use a model that supports disabling thinking."
            ) from exc
        print(
            f"[warn] Thinking-mode preflight failed ({type(exc).__name__}): {text[:200]}; continuing.",
            file=sys.stderr,
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    dataset_dir = args.dataset_dir.resolve()
    index = load_dataset(dataset_dir)
    if not index:
        raise SystemExit(f"[error] Question bank is empty: {dataset_dir}")

    results_path = args.out or default_out_path(args)
    errors_path = results_path.with_suffix(".errors.jsonl")

    prompt = build_prompt(args.scope)
    parser = StemParser()
    tasks = select_items(args, index)

    # ---- dry-run: render prompts and sizes only, no API call ----
    if args.dry_run:
        print(f"[dry-run] model={args.model} scope={args.scope} ({SCOPE_NAME[args.scope]})")
        print(f"[dry-run] thinking={'on' if args.thinking else 'off'}")
        print(f"[dry-run] selected={len(tasks)}; results file={results_path.name}")
        sample = tasks[0]
        inputs = build_inputs(sample, args.scope)
        messages = prompt.format_messages(**inputs)
        for msg in messages:
            print(f"\n===== {type(msg).__name__} =====")
            print(msg.content)
        chars = sum(len(str(m.content)) for m in messages)
        subgraph = get_subgraph(sample)
        print(f"\n[dry-run] Prompt chars for this question ≈ {chars} (≈ {chars / 1.7:.0f} tokens, rough estimate)")
        print(f"[dry-run] Annotation: {len(collect_nodes(subgraph))} knowledge points, {len(subgraph)} edges")
        print(f"[dry-run] Original stem: {str(sample.get('question') or '').strip()[:80]}")
        return 0

    done = set() if args.overwrite else existing_ids(results_path, args.scope, args.thinking)
    pending = [t for t in tasks if t["id"] not in done]
    skipped = len(tasks) - len(pending)

    print(f"[info] model={args.model} scope={args.scope} ({SCOPE_NAME[args.scope]})")
    print(f"[info] thinking={'on' if args.thinking else 'off'}")
    print(f"[info] results file={results_path}")
    print(f"[info] selected {len(tasks)}; skipped completed {skipped}; pending {len(pending)}")
    if not pending:
        print("[info] No questions to run.")
        return 0

    # When thinking is off, run a tiny preflight first: some models do not allow disabling thinking and return HTTP 400;
    # catching this early is cheaper than failing the whole batch; no preflight when thinking is on.
    if not args.thinking:
        preflight_thinking(args)

    llm = make_llm(args)
    writer = JsonlWriter(results_path)
    err_writer = JsonlWriter(errors_path)

    ok = failed = 0
    char_counts: list[int] = []
    latencies: list[float] = []
    token_total = 0
    started_all = time.time()

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                run_one, item, prompt, llm, parser, args.scope,
                args.retries, not args.no_source, args.thinking,
            ): item["id"]
            for item in pending
        }
        for i, future in enumerate(as_completed(futures), 1):
            qid = futures[future]
            try:
                record = future.result()
            except Exception as exc:                    # Fallback to avoid a thread exception aborting the whole batch
                record = {
                    "id": qid, "status": "error", "model": args.model,
                    "scope": args.scope, "thinking": bool(args.thinking),
                    "errors": [f"thread: {exc}"],
                }
            if record.get("status") == "ok":
                writer.write(record)
                ok += 1
                char_counts.append(record.get("n_chars", 0))
                latencies.append(record.get("latency_s", 0.0))
                token_total += record.get("usage", {}).get("total_tokens") or 0
            else:
                err_writer.write(record)
                failed += 1
            if i % 10 == 0 or i == len(pending):
                print(f"[progress] {i}/{len(pending)}  ok {ok} failed {failed}", flush=True)

    elapsed = time.time() - started_all
    print("\n===== Summary =====")
    print(f"Succeeded {ok}, failed {failed}, skipped {skipped}, elapsed {elapsed:.1f}s")
    if char_counts:
        print(f"New stem length: mean {statistics.mean(char_counts):.1f} chars, "
              f"range {min(char_counts)}~{max(char_counts)} chars")
        print(f"Per-call latency: mean {statistics.mean(latencies):.2f}s")
        print(f"Total tokens: {token_total}")
    print(f"Results file: {results_path}")
    if failed:
        print(f"Error details: {errors_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[interrupt] Interrupted; completed results have been saved.")
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
