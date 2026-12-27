#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Problem_Solving.py — Solution-process generation test (basic version, plain-text output).

Task overview
-------------
Each question in `dataset/` comes with a "solution cognition annotation":
    reasoning_steps (ordered reasoning steps) + result (final result).
During evaluation these two parts are merged into one reference text and compared in quality
with the model's generated solution text.

So the task is simple: **give the model one question and let it output a complete solution
in a single call**. No JSON, no required fields, no structured knowledge annotation --
this measures the basic ability to "solve junior-high math and explain the process clearly".

The prompt does only two things (kept light to avoid format errors):
    1. Ask for step-by-step reasoning in Polya's four-stage progression order and a conclusion
       (understand -> plan -> execute -> reflect -> conclude), without requiring structured
       fields or headings;
    2. Lightly request a guided-teaching tone -- explain "why this approach", like a teacher
       writing while explaining.

Knowledge hint (optional)
-------------------------
By default no structured knowledge is given; the model solves directly (`--hint none`).
`--hint given` is kept for comparison experiments: the annotated knowledge subgraph
(edges + relation types + learning performance indicators) is supplied as hints, and the
solution is asked to follow them -- this setting leaks information and only tests the
"transcription ceiling".

Output
------
Results are appended line by line, one question per line, containing:
generated text + reference text (reasoning_steps merged with result) + tokens/latency metadata.
Call or validation failures go to the same-name `.errors.jsonl`, not polluting the main results.
On startup the script reads existing `id`s from the main result file and **skips questions
already present** (deduplication), so the same command can be rerun for incremental completion;
`--overwrite` forces a rerun.

Result filenames
----------------
Filenames explicitly encode both hint setting and thinking mode, keeping settings separate
(isomorphic to question-generation results `question_<scope>_<model>_thinking-<on|off>.jsonl`):

    results_hint-none_<model>_thinking-off.jsonl     # default: question only, thinking off
    results_hint-none_<model>_thinking-on.jsonl      # question only, thinking on
    results_hint-given_<model>_thinking-off.jsonl    # with knowledge-subgraph hint (information leak)

The `hint` in the filename corresponds to the record's `hint` field, which the evaluator checks;
`--out` overrides the default name, but keep the same `results_hint-<none|given>_..._thinking-<on|off>` pattern.

Thinking mode
-------------
Follows the common convention: declare thinking mode explicitly via
`extra_body={"enable_thinking": ...}`. **Off by default**; enable with `--thinking`
(`--no-thinking` explicitly disables it). Thinking mode is part of the filename (see above),
so results from the two modes are never mixed.

Each record also keeps `hint`, `thinking` and `temperature` fields for post-hoc checking.

Usage
-----
    python Problem_Solving.py --dry-run              # render prompts only, no API call
    python Problem_Solving.py --limit 1              # debug: 1 question (thinking off by default)
    python Problem_Solving.py --limit 1 --thinking   # debug: 1 question (thinking on)
    python Problem_Solving.py --id <question_id>     # specific question(s), comma-separated
    python Problem_Solving.py --sample 30            # random 30 questions (fixed seed, reproducible)
    python Problem_Solving.py --workers 8            # batch concurrency (completed questions skipped)
    python Problem_Solving.py --hint given --workers 8   # knowledge-hint comparison setting (leaks info)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_community.chat_models import ChatOpenAI

# Per project requirement, use the langchain_community version of ChatOpenAI;
# its deprecation warning pollutes CLI output, so suppress it by message pattern.
warnings.filterwarnings("ignore", message=".*ChatOpenAI.*", category=DeprecationWarning)


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

TASK_DIR = Path(__file__).resolve().parent               # Current directory (scripts, dataset/, KG/ are siblings)
ROOT = TASK_DIR                                           # Project root
DEFAULT_DATASET_DIR = ROOT / "dataset"                   # 2,015 questions (with annotations)
DEFAULT_KG_DIR = ROOT / "KG"                             # Knowledge graph (hint=none does not use the code table)

# Model-call configuration (TO BE FILLED)
DEFAULT_MODEL = "TBD (model name)"
DEFAULT_BASE_URL = "TBD (base URL)"
DEFAULT_API_KEY = "TBD (API Key)"


# ---------------------------------------------------------------------------
# Prompts
#
# Design principle: constrain "how to think and write", not "what output structure".
# The four stages describe reasoning order, not field names -- the biggest change from the previous version.
# ---------------------------------------------------------------------------

SYSTEM_TEMPLATE = """\
你是一位经验丰富的初中数学专家教师。请为下面这道初中数学习题写出一份完整、可读的解答过程。

【推理顺序】
按“理解问题 → 拟定计划 → 执行计划 → 回顾反思 → 得出结论”的顺序一步一步推进：
- 理解问题：交代已知条件与待求目标；必要时点出隐含条件（取值范围、是否分类讨论、答案是否唯一）。
- 拟定计划：说明选用什么方法，以及为什么想到这个方法。
- 执行计划：逐步写出推理与计算，每一步交代依据（定义、性质、定理、公式）。
- 回顾反思：检验结果是否满足条件，说明答案是否唯一、有无漏解。
- 得出结论：最后写出最终答案。
这几步要自然衔接成一段连贯的解答，像教师在黑板上边讲边写：
不要写“第一步”“理解问题”这类小标题，也不要分点编号。

【表达风格】
- 讲清思路的来源：多用“由……可知”“先……再……”“要得到……，只需……”这类衔接。
- 不要寒暄、不要用“我们”“让我们”、不要自问自答。
- 公式用行内 LaTeX（$...$）书写。
- 以讲清楚为准，一般 5~10 句。

【输出格式】
直接输出解答正文：不要 JSON、不要 Markdown 代码块、不要标题、不要额外的解释或说明。
"""

HUMAN_TEMPLATE_NONE = """\
【习题】
{question}

请写出上面这道题的完整解答。
"""

# Optional comparison setting: provide the annotated knowledge subgraph as hints
HUMAN_TEMPLATE_GIVEN = """\
【习题】
{question}

【知识线索（共 {n_edges} 条，按解题推进的先后顺序排列）】
{edge_lines}

【要求】
- 解答要沿上面 {n_edges} 条线索的顺序推进，每条线索对应解答中的一个推理环节。
- 线索只交代“哪两个知识点之间、以什么方式推进”，具体的设元、计算、论证必须由你补全。
- 知识点名称自然写进句子里，不要加括号标注，也不要写“第 i 步”。
"""


# ---------------------------------------------------------------------------
# Output parser
#
# Output is plain text; the parser only does three things: strip possible Markdown code fences,
# normalize whitespace, and verify non-emptiness.
# Unlike JSON, there is no "escape breaks formula" problem here (\neq is preserved as-is).
# ---------------------------------------------------------------------------

class SolutionTextParser(BaseOutputParser[str]):
    """Turn raw model output into clean solution text."""

    # Below this length output is treated as invalid (empty reply, "ok" only, etc.)
    MIN_CHARS: int = 20

    @staticmethod
    def _strip_fence(text: str) -> str:
        """Strip Markdown code fences the model may add on its own."""
        text = text.strip()
        fence = re.match(r"^```[a-zA-Z0-9_+-]*\s*\n(.*?)\n?```\s*$", text, re.S)
        if fence:
            return fence.group(1).strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z0-9_+-]*\s*\n?", "", text)
            text = re.sub(r"\n?```\s*$", "", text)
        return text.strip()

    def parse(self, text: str) -> str:  # type: ignore[override]
        body = self._strip_fence(text or "")
        body = body.replace("\r\n", "\n").replace("\r", "\n")
        body = re.sub(r"[ \t]+\n", "\n", body)          # Trailing spaces
        body = re.sub(r"\n{3,}", "\n\n", body)          # Collapse consecutive blank lines into one
        body = re.sub(r"^\s*(?:解答|解|答案)\s*[：:]\s*", "", body)  # Remove a leading "解：" ("Solution:")
        body = body.strip()

        if len(body) < self.MIN_CHARS:
            raise OutputParserException(f"Output too short; treated as invalid: {body!r}")
        return body


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset(dataset_dir: Path) -> dict[str, dict]:
    """Load question bank as {question_id: data}, sorted by ID for stable question order across runs."""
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


def format_edges(subgraph: list[dict]) -> str:
    """Render the knowledge subgraph as hint lines (used only with --hint given)."""
    lines: list[str] = []
    for i, edge in enumerate(subgraph, 1):
        relation = edge.get("relation", "")
        if edge.get("directed", True):
            arrow = f"—{relation}→"
        else:
            arrow = f"—{relation}（无向）—"
        lines.append(
            f"第{i}步 | {edge.get('source', '')} {arrow} {edge.get('target', '')} | "
            f"{str(edge.get('indicator', '')).strip()}"
        )
    return "\n".join(lines)


def build_reference(item: dict, with_reference: bool = True) -> dict | None:
    """Build the "reference text" from the original annotation: reasoning_steps merged with result.

    This is the comparison text for later quality analysis and is stored directly in the result
    record so the evaluator only needs that one file and does not have to re-read dataset/.
    """
    if not with_reference:
        return None
    annotation = (item.get("annotation") or [{}])[0]
    steps = [str(s).strip() for s in (annotation.get("reasoning_steps") or []) if str(s).strip()]
    result = str(annotation.get("result", "")).strip()
    text = "\n".join(steps + ([result] if result else []))
    return {
        "text": text,
        "n_steps": len(steps),
        "n_edges": len(annotation.get("subgraph") or []),
        "check": annotation.get("check"),
        "n_chars": len(text),
    }


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------

def build_prompt(hint: str) -> ChatPromptTemplate:
    """Select the human template by hint setting; both settings share the same system persona."""
    human_map = {"none": HUMAN_TEMPLATE_NONE, "given": HUMAN_TEMPLATE_GIVEN}
    if hint not in human_map:
        raise ValueError(f"Unknown hint setting: {hint} (options: none / given)")
    return ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(SYSTEM_TEMPLATE),
            HumanMessagePromptTemplate.from_template(human_map[hint]),
        ]
    )


def build_inputs(item: dict, hint: str) -> dict[str, Any]:
    """Build template variables for one question: only those actually used by the selected template."""
    question = str(item.get("question", "")).strip()
    if hint == "given":
        subgraph = (item.get("annotation") or [{}])[0].get("subgraph") or []
        return {
            "question": question,
            "n_edges": len(subgraph),
            "edge_lines": format_edges(subgraph),
        }
    return {"question": question}


# ---------------------------------------------------------------------------
# Per-question execution
# ---------------------------------------------------------------------------

def safe_model_name(model: str) -> str:
    """Convert the model name into a safe filename fragment."""
    return re.sub(r"[^0-9A-Za-z._-]+", "-", model).strip("-") or "model"


def results_filename(hint: str, model: str, thinking: bool) -> str:
    """Result filename: encode both hint setting and thinking mode.

    Isomorphic to question-generation results `question_<scope>_<model>_thinking-<on|off>.jsonl`:
        results_hint-<none|given>_<model>_thinking-<on|off>.jsonl
    The four combinations hint=none/given and thinking=on/off stay independent, never
    overwriting each other or being mistaken for the same experimental arm.
    """
    if hint not in ("none", "given"):
        raise ValueError(f"Unknown hint setting: {hint} (options: none / given)")
    tag = "thinking-on" if thinking else "thinking-off"
    return f"results_hint-{hint}_{safe_model_name(model)}_{tag}.jsonl"


def default_out_path(args: argparse.Namespace) -> Path:
    """Default output path: results_hint-<none|given>_<model>_thinking-<on|off>.jsonl in the current directory."""
    return TASK_DIR / results_filename(args.hint, args.model, args.thinking)


def make_llm(args: argparse.Namespace) -> ChatOpenAI:
    """Build the model client from arguments and declare thinking mode explicitly via extra_body.

    Passing `enable_thinking` explicitly rather than relying on server defaults keeps the same
    batch on the same setting across models and times; off by default, enable with --thinking.
    """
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


def preflight_thinking(args: argparse.Namespace) -> None:
    """Send one tiny request before batch runs to confirm the server accepts the thinking-mode setting.

    Background: some models only allow thinking enabled and return HTTP 400 for
    enable_thinking=false. Without preflight the whole batch could waste time retrying.
    Sending "please reply ok only" costs almost nothing; warnings other than "cannot disable thinking"
    are logged without blocking, so network jitter is not mistaken for a config error.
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
    except Exception as exc:                      # noqa: BLE001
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
    parser: SolutionTextParser,
    hint: str,
    thinking: bool,
    retries: int,
    with_reference: bool,
) -> dict:
    """Single-question pipeline: render prompt -> call model -> clean text -> retry -> build record.

    Retries apply only to "call exception" and "output too short"; every failure reason is recorded.
    """
    messages = prompt.format_messages(**build_inputs(item, hint))
    prompt_chars = sum(len(str(m.content)) for m in messages)
    temperature = getattr(llm, "temperature", None)

    errors: list[str] = []
    for attempt in range(1, retries + 2):            # 1 normal attempt + retries extra attempts
        started = time.time()
        try:
            response = llm.invoke(messages)
            latency = time.time() - started
            raw = response.content if isinstance(response.content, str) else str(response.content)
            output = parser.parse(raw)
            return {
                "id": item["id"],
                "status": "ok",
                "model": llm.model_name,
                "hint": hint,
                # Record sampling temperature and thinking mode for reproducibility; default temperature 0.2, thinking off.
                "temperature": temperature,
                "thinking": bool(thinking),
                "attempts": attempt,
                "question": str(item.get("question", "")).strip(),
                "output": output,
                "n_chars": len(output),
                "reference": build_reference(item, with_reference),
                "usage": extract_usage(response),
                "finish_reason": (getattr(response, "response_metadata", None) or {}).get("finish_reason"),
                "latency_s": round(latency, 3),
                "prompt_chars": prompt_chars,
                "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            }
        except OutputParserException as exc:
            errors.append(f"attempt{attempt}: parser: {exc}")
        except Exception as exc:                     # Network/auth/rate-limit errors
            errors.append(f"attempt{attempt}: {type(exc).__name__}: {exc}")

    return {
        "id": item["id"],
        "status": "error",
        "model": llm.model_name,
        "hint": hint,
        "temperature": temperature,
        "thinking": bool(thinking),
        "question": str(item.get("question", "")).strip(),
        "errors": errors,
        "prompt_chars": prompt_chars,
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Result file I/O (append + deduplication)
# ---------------------------------------------------------------------------

def existing_ids(results_path: Path) -> set[str]:
    """Read IDs of successful records in an existing result file to skip duplicates."""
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
            if record.get("id") and record.get("status") == "ok":
                ids.add(record["id"])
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

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Solution-text generation test: output one complete solution per call, "
                    "written to results_hint-<none|given>_<model>_thinking-<on|off>.jsonl"
    )
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR, help="Question bank directory (default: dataset/)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model name under test (TBD)")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="API base URL (TBD)")
    p.add_argument("--api-key", default=DEFAULT_API_KEY, help="API key (TBD)")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default 0.0)")
    p.add_argument("--max-tokens", type=int, default=4096, help="Max output tokens per call (default 4096)")
    p.add_argument("--timeout", type=int, default=120, help="Request timeout in seconds (default 120)")
    p.add_argument("--retries", type=int, default=2, help="Retries after call failure or too-short output (default 2)")
    p.add_argument("--workers", type=int, default=8, help="Number of worker threads (default 8)")
    p.add_argument("--hint", default="given", choices=["none", "given"],
                   help="Knowledge hint setting: none=question only (default) / given=include the annotated knowledge subgraph; "
                        "the setting is encoded in the result filename (hint-none / hint-given)")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable thinking mode (off by default; use --thinking to enable, --no-thinking to disable explicitly)")
    p.add_argument("--limit", type=int, default=0, help="Run only the first N questions sorted by ID (0 = unlimited)")
    p.add_argument("--sample", type=int, default=0, help="Randomly sample N questions (takes priority over --limit)")
    p.add_argument("--seed", type=int, default=42, help="Random sampling seed (default 42, for reproducibility)")
    p.add_argument("--id", dest="ids", default="", help="Specific question IDs, comma-separated")
    p.add_argument("--out", type=Path, default=None,
                   help="Result file path (default: results_hint-<none|given>_<model>_thinking-<on|off>.jsonl)")
    p.add_argument("--overwrite", action="store_true", help="Ignore deduplication and rerun completed questions")
    p.add_argument("--no-reference", action="store_true", help="Do not save reference text in results")
    p.add_argument("--dry-run", action="store_true", help="Only render prompts and estimate size; no API calls")
    return p.parse_args()


def select_items(args: argparse.Namespace, index: dict[str, dict]) -> list[dict]:
    """Select questions: --id first, then --sample, then --limit; default all (subject to deduplication)."""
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


def main() -> int:
    # Windows consoles default to GBK, which garbles Chinese output; use UTF-8 consistently.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    args = parse_args()

    index = load_dataset(args.dataset_dir.resolve())
    if not index:
        raise SystemExit(f"[error] Question bank is empty: {args.dataset_dir}")

    results_path = args.out or default_out_path(args)
    if args.out is not None and f"hint-{args.hint}" not in results_path.name:
        print(f"[warn] Result filename does not contain hint-{args.hint}, making the setting hard to tell; "
              f"consider using {results_filename(args.hint, args.model, args.thinking)}",
              file=sys.stderr, flush=True)
    # Failures go to a separate file: no pollution of main results, and failed questions are not permanently skipped by dedup.
    errors_path = results_path.with_suffix(".errors.jsonl")

    prompt = build_prompt(args.hint)
    parser = SolutionTextParser()
    tasks = select_items(args, index)
    thinking_label = "on" if args.thinking else "off"

    # ---- dry-run: render prompts only ----
    if args.dry_run:
        print(f"[dry-run] model={args.model} hint={args.hint} "
              f"thinking={thinking_label} selected={len(tasks)}")
        print(f"[dry-run] results file={results_path.name}")
        sample = tasks[0]
        messages = prompt.format_messages(**build_inputs(sample, args.hint))
        for msg in messages:
            print(f"\n===== {type(msg).__name__} =====")
            print(msg.content)
        chars = sum(len(str(m.content)) for m in messages)
        print(f"\n[dry-run] Prompt chars for this question ≈ {chars} (≈ {chars // 1.7:.0f} tokens, rough estimate)")
        ref = build_reference(sample) or {}
        print(f"[dry-run] Reference text {ref.get('n_chars', 0)} chars, "
              f"with {ref.get('n_steps', 0)} reasoning steps + result")
        return 0

    # ---- Deduplication: skip questions that already have successful records ----
    done = set() if args.overwrite else existing_ids(results_path)
    pending = [t for t in tasks if t["id"] not in done]
    skipped = len(tasks) - len(pending)

    print(f"[info] model={args.model} hint={args.hint} thinking={thinking_label} "
          f"temperature={args.temperature} results={results_path}")
    print(f"[info] selected {len(tasks)}; skipped completed {skipped}; pending {len(pending)}")
    if not pending:
        print("[info] No questions to run.")
        return 0

    # When thinking is off, run a tiny preflight first: some models only support thinking enabled and return 400;
    # catching this early avoids wasting a whole batch on meaningless retries.
    if not args.thinking:
        try:
            preflight_thinking(args)
        except RuntimeError as exc:
            print(f"[config error] {exc}", file=sys.stderr)
            return 2

    llm = make_llm(args)

    writer = JsonlWriter(results_path)
    err_writer = JsonlWriter(errors_path)
    ok = failed = 0
    lengths: list[int] = []
    token_total = 0
    started_all = time.time()

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(run_one, item, prompt, llm, parser, args.hint,
                        args.thinking, args.retries, not args.no_reference): item["id"]
            for item in pending
        }
        for i, future in enumerate(as_completed(futures), 1):
            qid = futures[future]
            try:
                record = future.result()
            except Exception as exc:                 # Fallback to avoid a thread exception aborting the whole batch
                record = {"id": qid, "status": "error", "model": args.model,
                          "hint": args.hint, "thinking": bool(args.thinking),
                          "errors": [f"thread: {exc}"]}
            if record.get("status") == "ok":
                writer.write(record)
                ok += 1
                lengths.append(record.get("n_chars", 0))
                token_total += record.get("usage", {}).get("total_tokens") or 0
            else:
                err_writer.write(record)
                failed += 1
            if i % 10 == 0 or i == len(pending):
                print(f"[progress] {i}/{len(pending)}  ok {ok} failed {failed}", flush=True)

    elapsed = time.time() - started_all
    print("\n===== Summary =====")
    print(f"Succeeded {ok}, failed {failed}, skipped {skipped}, elapsed {elapsed:.1f}s")
    print(f"model={args.model} thinking={thinking_label} hint={args.hint}")
    if lengths:
        import statistics
        print(f"Output chars: mean {statistics.mean(lengths):.0f}, "
              f"range {min(lengths)}~{max(lengths)}")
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
