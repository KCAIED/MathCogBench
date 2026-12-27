#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Error_Detection.py — Error-diagnosis ability test (two stages: locate the erroneous relation -> classify the error type).

Task overview
-------------
Each sample in `student.jsonl` is a student's self-report where "a certain question went wrong on a certain cognitive relation with a certain error type".
This script presents that sample as a **diagnosis question** to the tested model, testing two things:

    Stage 1  Localization: at which relation's step did this student's reasoning first go wrong? (choose one from E1..En)
    Stage 2  Attribution: which error type is it? (recall failure / conceptual gap / procedural error / transfer deficit)

Only three inputs are given: **question, this question's cognitive relation list (without original reasoning steps or standard solution), and the student's text**.
That is, the model sees neither the gold edge nor the correct reasoning process; it must read what the student wrote and judge.

The two stages are **chained**: stage 2 receives the edge the model itself selected in stage 1
(consistent with the three-stage annotation pipeline). Therefore stage 2 accuracy is contaminated by
stage 1 localization errors; records save `stage1.correct` so offline one can compute both overall
accuracy and conditional accuracy given correct stage 1 separately.

Prompts and fallback rules follow the three-level annotation task:
    - fixed JSON output (optional response_format=json_object);
    - retry each stage up to `retries` times; the parser tolerates code fences/noise/invalid escapes;
    - single candidate is adopted directly without calling the model;
    - repeated out-of-candidate answers (hallucination) trigger random fallback instead of failing the sample, and are marked;
    - outer multi-round auto retry, resume by uid; failures go to .errors.jsonl;
    - thinking off by default, with a preflight before batch runs (models that cannot disable thinking are reported).

Output
------
Results are appended line by line to `results_error_<model>_thinking-{on|off}.jsonl` in the current directory, one sample per line;
failures are written to the same-name `.errors.jsonl`. At the end the script prints:
    stage 1 localization accuracy (by candidate count), stage 2 type accuracy,
    conditional accuracy given correct stage 1, accuracy by gold type, confusion matrix, tokens and latency.

Usage
-----
    python Error_Detection.py --dry-run                 # inspect sample distribution and both prompts, no API call
    python Error_Detection.py --limit 3                 # debug: first 3 samples
    python Error_Detection.py --uid <uid>               # specific sample(s), repeatable
    python Error_Detection.py --id <question_id>        # all samples of a question
    python Error_Detection.py --sample 100 --workers 8  # small-sample evaluation
    python Error_Detection.py --workers 8               # full run (completed samples skipped automatically)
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
from typing import Any, Callable

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_community.chat_models import ChatOpenAI

# Reuse error-type definitions and JSON repair utilities from Error_Detection_Generate.py to prevent drift between definitions.
# (Module-level code in Error_Detection_Generate.py only defines constants and suppresses warnings; import triggers no calls.)
import Error_Detection_Generate as gen

try:  # pragma: no cover - affects console display only
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except (AttributeError, ValueError):
    pass

warnings.filterwarnings("ignore", message=".*ChatOpenAI.*", category=DeprecationWarning)


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

TASK_DIR = Path(__file__).resolve().parent          # Current directory (scripts, dataset/, KG/ are siblings)
ROOT = TASK_DIR                                     # Project root
DEFAULT_STUDENT_PATH = TASK_DIR / "student.jsonl"   # Student samples to diagnose
DEFAULT_DATASET_DIR = ROOT / "dataset"              # Question text and cognitive paths (subgraph) source

# Model-call configuration (TO BE FILLED)
DEFAULT_MODEL = "TBD (model name)"
DEFAULT_BASE_URL = "TBD (base URL)"
DEFAULT_API_KEY = "TBD (API Key)"

# Prompt version: written into each record to check settings across batches
PROMPT_VERSION = "error-diag-v1.0"

# Four candidates for stage 2: keys match generate.ERROR_TYPES
ERROR_KEYS = tuple(gen.ERROR_TYPES)          # recall / conceptual / procedural / transfer

# Small pause between stages to avoid bursting the API
SLEEP_TIME = 0.2

# Chinese rendering of relation types: "自相关" reads awkwardly in a sentence, so add an explanation (affects prompt readability only)
def render_relation(relation: str) -> str:
    if relation == "自相关":
        return "自相关（同一知识点内部的能力推进）"
    return relation


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

S1_SYSTEM_TEMPLATE = """\
你是一位初中数学专家教师，正在批改学生的解题过程。
你会得到：一道初中数学习题、这道题按课标应有的认知路线（若干条关系，按解题顺序编号 E1、E2……），
以及一名学生的解题思路文本。这段文本在路线的**某一步**上出了错，其余步骤正常。

【任务】
判断错误发生在哪一条关系对应的那一步，输出该关系的编号。

【判断依据】
- 看学生在这份文本里"实际做了什么、写了什么式子、下了什么判断"，而不是看语气、篇幅或书写是否工整；
- 如果错误导致后面的步骤也跟着偏离，要定位到**最早出错的那一步**，而不是错误最终暴露出来的那一步；
- 只能从给出的 E 编号中选一个，不要输出未出现的编号，也不要选多个；
- 学生文本是口语化的自述，可能包含犹豫、跳步、口水话，这些本身不算错误。

【输出要求】
只输出一个 JSON 对象，不要解释，不要 Markdown 代码块：
{{"edge": "E2"}}
"""

S1_HUMAN_TEMPLATE = """\
【题目】
{question}

【这道题按课标应有的认知路线（共 {n_edges} 条，按解题顺序）】
{edge_lines}

【学生解题思路文本】
{thinking}

请判断错误最早出现在哪一步，只输出 JSON：{{"edge": "E?"}}
"""

S2_SYSTEM_TEMPLATE = """\
你是一位初中数学专家教师，正在给一道错题归因。
你会得到题目、认知路线、学生文本，以及**已判定出错的那一步**（某一条关系，附能力要求）。
请判断该步的错误属于下面四类中的哪一类。

【四类错误的界定】
- recall（记忆提取失败）：学生此前学过并掌握过这个具体知识，但因记忆衰退，想不起基本的要素、
  术语、公式或定义，只能凭记错的版本硬做。
- conceptual（概念理解偏差）：学生记得术语，但对基本要素之间的关系、分类或适用范围存在根本性误解，
  例如把判定当性质、把两个概念混成一类、把某条性质当成所有情形都成立。
- procedural（程序性错误）：学生理解背后的概念、方向也对，但在执行算法、具体技巧或计算步骤时出错，
  例如移项不变号、漏项、约分错误、代入算错、作图次序错、证明对应关系写错。
- transfer（迁移不足）：学生在孤立情境下会，但缺少条件性知识，把旧题型套路直接搬到不适用的情境，
  或者该调用的已学知识完全没想到。

【区分要点】
- 错在"记错了/想不起具体内容" → recall；
- 错在一句说出来的错误规则、错误关系或错误分类判断 → conceptual；
- 方法方向对、只是具体运算或操作执行错 → procedural；
- 错在"把做过的旧题套路套到新情境"，或该用的知识根本没想到 → transfer；
- 只能选一个，不要输出四类之外的标签。

【输出要求】
只输出一个 JSON 对象，不要解释，不要 Markdown 代码块：
{{"error_type": "recall"}}
"""

S2_HUMAN_TEMPLATE = """\
【题目】
{question}

【这道题按课标应有的认知路线（共 {n_edges} 条，按解题顺序）】
{edge_lines}

【已判定出错的那一步】
{edge_desc}

【学生解题思路文本】
{thinking}

请判断这一步的错误类型，只输出 JSON：{{"error_type": "recall|conceptual|procedural|transfer"}}
"""


# ---------------------------------------------------------------------------
# JSON extraction and candidate validation
# ---------------------------------------------------------------------------

def iter_json_objects(text: str) -> list[str]:
    """Scan all top-level balanced {...} fragments in text, skipping braces inside strings.

    With thinking enabled the model may include reasoning text before/after JSON or even multiple JSON blocks;
    trying candidates one by one is safer than "first { to last }".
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
                    start = None
    return spans


class EmptySelectionError(OutputParserException):
    """The model confirmed "none fits" (returned null or an empty list), distinguished from format errors."""


class InvalidCandidateIDError(OutputParserException):
    """The model gave an ID/label outside the candidate list (hallucination or out-of-range); retry needed."""


class FallbackExhausted(RuntimeError):
    """Invalid selection for `retries` consecutive attempts in a stage triggers random fallback.

    Keeps cumulative latency, tokens and trigger reason for this round so fallback calls count in cost statistics.
    """

    def __init__(self, message: str, elapsed_ms: int, token_usage: dict,
                 attempts: int, reason: str) -> None:
        super().__init__(message)
        self.elapsed_ms = elapsed_ms
        self.token_usage = token_usage
        self.attempts = attempts
        self.reason = reason


# Stage 2 label normalization table: keys, Chinese names, English names and common abbreviations all map to one key
TYPE_ALIASES: dict[str, str] = {
    "recall": "recall", "记忆提取失败": "recall", "记忆提取": "recall", "记忆失败": "recall",
    "recall failure": "recall", "recall_failure": "recall", "遗忘": "recall",
    "conceptual": "conceptual", "概念理解偏差": "conceptual", "概念理解": "conceptual",
    "概念偏差": "conceptual", "conceptual gap": "conceptual", "conceptual_gap": "conceptual",
    "procedural": "procedural", "程序性错误": "procedural", "程序错误": "procedural",
    "程序性": "procedural", "计算错误": "procedural",
    "procedural error": "procedural", "procedural_error": "procedural",
    "transfer": "transfer", "迁移不足": "transfer", "迁移缺陷": "transfer", "迁移": "transfer",
    "transfer deficit": "transfer", "transfer_deficit": "transfer",
}


def normalize_edge_choice(value: Any) -> str:
    """Normalize the model's edge notation to E{i}.

    Accepts `E2` / `e2` / `第2条` / `2` / `step 2`, etc.
    Does format normalization only, not range checking -- run_stage validates against this question's
    candidate set and raises InvalidCandidateIDError for out-of-range, letting upper layers retry or fall back.
    """
    text = str(value).strip().strip('"').strip("'")
    m = re.search(r"[Ee]\s*(\d+)", text)
    if not m:
        m = re.search(r"(\d+)", text)
    if not m:
        raise OutputParserException(f"Unable to extract an edge number from {value!r}")
    return f"E{int(m.group(1))}"


def normalize_type_choice(value: Any) -> str:
    """Normalize the model's error type to one of the four keys."""
    text = str(value).strip().strip('"').strip("'")
    lowered = re.sub(r"\s+", " ", text.lower())
    if lowered in TYPE_ALIASES:
        return TYPE_ALIASES[lowered]
    if text in TYPE_ALIASES:
        return TYPE_ALIASES[text]
# Fallback: when the value contains explanatory text, use "longest alias first" inclusion matching so that
# short labels like "recall" do not capture "conceptual" first.
    for alias in sorted(TYPE_ALIASES, key=len, reverse=True):
        if alias in lowered or alias in text:
            return TYPE_ALIASES[alias]
    raise InvalidCandidateIDError(f"Error type {value!r} is not one of the four candidates")


class ChoiceParser(BaseOutputParser[dict]):
    """Parse JSON output from a single-choice stage.

    Fallback order:
        1. Strip Markdown code fences;
        2. Try the whole text and each balanced {...} fragment (from last to first; models often put the final answer last);
        3. If the target key is absent from JSON, fall back to regex search for candidate IDs/labels in raw text;
        4. After normalization, verify membership in candidates; raise InvalidCandidateIDError if out-of-range.
    The parsing method is recorded in the returned value (`parse_mode`) to count how many items were rescued by shallow parsing.
    """

    key: str
    normalizer: Callable[[Any], str]

    def parse(self, text: str) -> dict:  # type: ignore[override]
        raw = (text or "").strip()
        if not raw:
            raise OutputParserException("Model returned an empty response.")

        segments = [m.group(1).strip() for m in re.finditer(
            r"```(?:json)?\s*(.*?)```", raw, flags=re.S | re.I
        )]
        segments.append(raw)

        # First try JSON parsing (reuses JSON repair utilities from Error_Detection_Generate.py)
        for seg in segments:
            for cand in [seg] + list(reversed(iter_json_objects(seg))):
                cand = cand.strip()
                if not cand.startswith("{"):
                    continue
                body = gen.StudentOutputParser._fix_invalid_escapes(
                    gen.StudentOutputParser._repair_latex_escapes(cand)
                )
                for strict in (True, False):
                    try:
                        obj = json.loads(body, strict=strict)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and self.key in obj:
                        value = self.normalizer(obj[self.key])
                        return {self.key: value, "parse_mode": "json"}

        # Degenerate case: the model replied with a bare answer such as "E2" / "procedural"
        if self.key == "edge":
            m = re.search(r"[Ee]\s*(\d+)", raw) or re.search(r"(\d+)", raw)
            if m:
                value = self.normalizer(m.group(0))
                return {self.key: value, "parse_mode": "shallow"}
        else:
            for alias in sorted(TYPE_ALIASES, key=len, reverse=True):
                if alias in raw.lower() or alias in raw:
                    return {self.key: TYPE_ALIASES[alias], "parse_mode": "shallow"}

        raise OutputParserException(f"No JSON object containing {self.key} found: {raw[:300]!r}")

    def get_format_instructions(self) -> str:
        return f"输出一个 JSON 对象，含 {self.key} 字段。"


# ---------------------------------------------------------------------------
# Single-stage call (same structure as three-level annotation task's run_stage / choose_stage)
# ---------------------------------------------------------------------------

def extract_usage(ai_message) -> dict:
    """Extract token usage from an AIMessage, supporting usage_metadata and response_metadata."""
    usage = getattr(ai_message, "usage_metadata", None)
    if usage:
        return {
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "total_tokens": usage.get("total_tokens"),
        }
    meta = getattr(ai_message, "response_metadata", {}) or {}
    usage = meta.get("token_usage") or meta.get("usage") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


def run_stage(
    llm: ChatOpenAI,
    prompt: ChatPromptTemplate,
    parser: ChoiceParser,
    variables: dict,
    allowed: set,
    retries: int,
    stage_name: str,
) -> tuple[str, dict]:
    """Run one stage: call the model -> parse -> verify the answer is a candidate; retry on failure.

    If "invalid selection" (out-of-candidate ID/label) occurs for `retries` consecutive attempts, raise
    FallbackExhausted so choose_stage can apply random fallback; other failures (timeout, unparsable JSON)
    raise RuntimeError, mark the sample failed, and let it retry in the next round.
    """
    last_error: Exception | None = None
    elapsed_total = 0
    token_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    for attempt in range(1, retries + 1):
        started = time.perf_counter()
        counted = False
        try:
            ai_message = llm.invoke(prompt.format_prompt(**variables).to_messages())
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            elapsed_total += elapsed_ms
            counted = True
            usage = extract_usage(ai_message)
            for k in token_total:
                token_total[k] += int(usage.get(k) or 0)

            parsed = parser.parse(ai_message.content)
            chosen = parsed[parser.key]
            if chosen not in allowed:
                raise InvalidCandidateIDError(
                    f"{stage_name}: answer outside candidates: {chosen!r}"
                )
            return chosen, {
                "elapsed_ms": elapsed_ms,
                "token_usage": usage,
                "attempts": attempt,
                "parse_mode": parsed.get("parse_mode", "json"),
            }
        except Exception as exc:  # noqa: BLE001
            if not counted:
                elapsed_total += int((time.perf_counter() - started) * 1000)
            last_error = exc
            if attempt < retries:
                sleep_s = min(2 ** (attempt - 1), 10)
                print(f"[warn] {stage_name} failed on attempt {attempt}: {exc}; retrying in {sleep_s}s",
                      file=sys.stderr, flush=True)
                time.sleep(sleep_s)

    if isinstance(last_error, (EmptySelectionError, InvalidCandidateIDError)):
        reason = "empty_selection" if isinstance(last_error, EmptySelectionError) else "invalid_id"
        raise FallbackExhausted(
            f"{stage_name} gave invalid selections for {retries} consecutive attempts",
            elapsed_ms=elapsed_total,
            token_usage=token_total,
            attempts=retries,
            reason=reason,
        ) from last_error

    raise RuntimeError(f"{stage_name} failed for {retries} consecutive attempts: {last_error}")


def choose_stage(
    llm: ChatOpenAI,
    prompt: ChatPromptTemplate,
    parser: ChoiceParser,
    variables: dict,
    candidates: list[str],
    retries: int,
    stage_name: str,
    seed_key: str,
) -> tuple[str, dict]:
    """Run one single-choice selection: adopt directly if only one candidate, else call the model; fallback follows the three-level annotation task.

    - Only 1 candidate left (e.g. a question has only 1 relation): regardless of the model's answer there is only
      one legal outcome, so return it directly -- saves a call and avoids failures from random answers with no choice;
    - Repeated out-of-candidate answers: sample one from legal candidates, mark random_fallback, with seed
      (uid + stage name + reason) so reruns are reproducible.
    """
    if not candidates:
        raise RuntimeError(f"{stage_name} has no candidates; cannot continue")

    if len(candidates) == 1:
        return candidates[0], {
            "elapsed_ms": 0,
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "attempts": 0,
            "parse_mode": "auto",
            "auto_selected": True,
            "random_fallback": False,
            "fallback_reason": None,
        }

    try:
        chosen, meta = run_stage(llm, prompt, parser, variables,
                                 set(candidates), retries, stage_name)
    except FallbackExhausted as exc:
        picked = random.Random(f"{seed_key}:{stage_name}:{exc.reason}").choice(candidates)
        return picked, {
            "elapsed_ms": exc.elapsed_ms,
            "token_usage": exc.token_usage,
            "attempts": exc.attempts,
            "parse_mode": "fallback",
            "auto_selected": False,
            "random_fallback": True,
            "fallback_reason": exc.reason,
        }

    meta["auto_selected"] = False
    meta["random_fallback"] = False
    meta["fallback_reason"] = None
    return chosen, meta


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    """Read JSONL (skipping malformed lines) for student samples and historical results."""
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def load_questions(dataset_dir: Path) -> dict[str, dict]:
    """Load question bank as {question_id: {question, edges}}; edges are the question's gold cognitive path."""
    index: dict[str, dict] = {}
    for path in sorted(dataset_dir.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[warn] Skipping unparsable question {path.name}: {exc}", file=sys.stderr)
            continue
        qid = doc.get("id") or path.stem
        ann = (doc.get("annotation") or [{}])[0]
        index[qid] = {
            "id": qid,
            "question": (doc.get("question") or "").strip(),
            "edges": list(ann.get("subgraph") or []),
        }
    return index


def load_samples(
    path: Path,
    questions: dict[str, dict],
    uids: list[str] | None = None,
    ids: list[str] | None = None,
    limit: int | None = None,
    sample: int | None = None,
    seed: int = 42,
) -> list[dict]:
    """Load student samples and fill in "candidate edges for this question".

    Keep only successfully generated rows (meta.status == ok). Deduplicate by uid (last row for same uid),
    and sort by uid by default for stable order across runs.
    """
    wanted_uids = set(uids or [])
    wanted_ids = set(ids or [])
    latest: dict[str, dict] = {}
    for row in read_jsonl(path):
        if row.get("meta", {}).get("status") != "ok":
            continue
        uid = row.get("uid")
        if not uid:
            continue
        if wanted_uids and uid not in wanted_uids:
            continue
        if wanted_ids and row.get("id") not in wanted_ids:
            continue
        latest[uid] = row

    samples: list[dict] = []
    skipped = 0
    for uid in sorted(latest):
        row = latest[uid]
        q = questions.get(row.get("id"))
        if not q or not q["edges"]:
            skipped += 1
            continue
        gold_edge_id = row.get("edge_id", row.get("edge", {}).get("edge_id"))
        positions = [i for i, e in enumerate(q["edges"], 1) if e.get("edge_id") == gold_edge_id]
        if not positions:
            # The student sample's edge is not in the question's gold subgraph: inconsistent data, skip and warn
            skipped += 1
            continue
        samples.append({
            "uid": uid,
            "id": row["id"],
            "question": q["question"],
            "edges": q["edges"],
            "thinking": row.get("thinking") or "",
            "gold_edge_index": positions[0],           # E{idx}
            "gold_edge_id": gold_edge_id,
            "gold_type": row.get("error_type_key"),
            "n_edges": len(q["edges"]),
        })

    if skipped:
        print(f"[warn] Skipped {skipped} samples (missing question or edge)", file=sys.stderr)

    if sample is not None and sample > 0:
        rng = random.Random(seed)
        samples = sorted(rng.sample(samples, min(sample, len(samples))), key=lambda s: s["uid"])
    if limit is not None and limit >= 0:
        samples = samples[:limit]
    return samples


# ---------------------------------------------------------------------------
# Per-sample two-stage diagnosis
# ---------------------------------------------------------------------------

def format_edge_lines(edges: list[dict]) -> str:
    """Render candidate relations as an E1..En list (without gold reasoning steps or answer)."""
    lines = []
    for i, e in enumerate(edges, 1):
        lines.append(
            "E{i}：{s} —{r}→ {t}；能力要求：{ind}".format(
                i=i, s=e.get("source", ""), r=render_relation(e.get("relation", "")),
                t=e.get("target", ""), ind=str(e.get("indicator", "")).strip(),
            )
        )
    return "\n".join(lines)


def format_edge_desc(edge: dict, position: int) -> str:
    """Render "the step judged erroneous" for stage 2."""
    return (
        "E{pos}：{s} —{r}→ {t}\n该步的能力要求：{ind}".format(
            pos=position, s=edge.get("source", ""), r=render_relation(edge.get("relation", "")),
            t=edge.get("target", ""), ind=str(edge.get("indicator", "")).strip(),
        )
    )


def diagnose_one(
    sample: dict,
    llm: ChatOpenAI,
    prompts: dict[str, ChatPromptTemplate],
    parsers: dict[str, ChoiceParser],
    args: argparse.Namespace,
) -> dict:
    """Run two-stage diagnosis for one sample and return a record ready to write as JSONL."""
    started_at = datetime.now(timezone.utc)
    wall_start = time.perf_counter()
    edges = sample["edges"]
    n_edges = len(edges)
    edge_lines = format_edge_lines(edges)

    # ---- Stage 1: locate the erroneous relation (candidates = E1..En) ----
    candidates = [f"E{i}" for i in range(1, n_edges + 1)]
    edge_pick, meta1 = choose_stage(
        llm, prompts["s1"], parsers["s1"],
        {"question": sample["question"], "n_edges": n_edges,
         "edge_lines": edge_lines, "thinking": sample["thinking"]},
        candidates=candidates,
        retries=args.retries,
        stage_name=f"{sample['uid']} stage 1",
        seed_key=sample["uid"],
    )
    picked_index = int(edge_pick[1:])
    picked_edge = edges[picked_index - 1]
    time.sleep(SLEEP_TIME)

    # ---- Stage 2: classify error type (candidates = four types; input edge = stage 1 result) ----
    type_pick, meta2 = choose_stage(
        llm, prompts["s2"], parsers["s2"],
        {"question": sample["question"], "n_edges": n_edges,
         "edge_lines": edge_lines,
         "edge_desc": format_edge_desc(picked_edge, picked_index),
         "thinking": sample["thinking"]},
        candidates=list(ERROR_KEYS),
        retries=args.retries,
        stage_name=f"{sample['uid']} stage 2",
        seed_key=sample["uid"],
    )

    finished_at = datetime.now(timezone.utc)
    total_ms = int((time.perf_counter() - wall_start) * 1000)

    def sum_tokens(*metas: dict) -> dict:
        total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for meta in metas:
            usage = meta.get("token_usage") or {}
            for k in total:
                total[k] += int(usage.get(k) or 0)
        return total

    return {
        "uid": sample["uid"],
        "id": sample["id"],
        "model": args.model,
        "temperature": args.temperature,
        "thinking": bool(args.thinking),
        "prompt_version": PROMPT_VERSION,
        "question": sample["question"],
        "gold": {
            "edge_id": sample["gold_edge_id"],
            "edge_position": f"E{sample['gold_edge_index']}",
            "error_type": sample["gold_type"],
            "n_edges": n_edges,
        },
        "stage1": {
            "candidate_total": n_edges,
            "candidates": candidates,
            "selected": edge_pick,
            "selected_edge_id": picked_edge.get("edge_id"),
            "gold_edge_id": sample["gold_edge_id"],
            "correct": picked_edge.get("edge_id") == sample["gold_edge_id"],
            **meta1,
        },
        "stage2": {
            "candidate_total": len(ERROR_KEYS),
            "candidates": list(ERROR_KEYS),
            "selected": type_pick,
            "gold_type": sample["gold_type"],
            "correct": type_pick == sample["gold_type"],
            # Which edge stage 2 actually saw (stage 1 result), for post-hoc oracle analysis
            "input_edge": {
                "position": edge_pick,
                "edge_id": picked_edge.get("edge_id"),
                "source": picked_edge.get("source"),
                "relation": picked_edge.get("relation"),
                "target": picked_edge.get("target"),
                "indicator": picked_edge.get("indicator"),
            },
            **meta2,
        },
        "started_at": started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total": {"elapsed_ms": total_ms, "token_usage": sum_tokens(meta1, meta2)},
    }


# ---------------------------------------------------------------------------
# Batch execution (multi-round retry, same structure as three-level annotation task)
# ---------------------------------------------------------------------------

def sanitize_model_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")


def results_filename(model: str, thinking: bool) -> str:
    tag = "thinking-on" if thinking else "thinking-off"
    return f"results_error_{sanitize_model_name(model)}_{tag}.jsonl"


def read_done_uids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    for row in read_jsonl(path):
        if row.get("uid"):
            done.add(row["uid"])
    return done


def write_line(path: Path, record: dict, lock: threading.Lock) -> None:
    payload = json.dumps(record, ensure_ascii=False)
    with lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(payload + "\n")


def make_llm(args: argparse.Namespace) -> ChatOpenAI:
    """Build the model client: declare thinking mode explicitly, optionally enable JSON output."""
    kwargs: dict[str, Any] = dict(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        max_retries=0,          # Retries are controlled by this script to record each failure reason
    )
    model_kwargs: dict[str, Any] = {
        "extra_body": {"enable_thinking": bool(args.thinking)}
    }
    if not args.no_json_mode:
        model_kwargs["response_format"] = {"type": "json_object"}
    kwargs["model_kwargs"] = model_kwargs
    return ChatOpenAI(**kwargs)


def build_prompts() -> dict[str, ChatPromptTemplate]:
    return {
        "s1": ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(S1_SYSTEM_TEMPLATE),
            HumanMessagePromptTemplate.from_template(S1_HUMAN_TEMPLATE),
        ]),
        "s2": ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(S2_SYSTEM_TEMPLATE),
            HumanMessagePromptTemplate.from_template(S2_HUMAN_TEMPLATE),
        ]),
    }


def build_parsers() -> dict[str, ChoiceParser]:
    """Build parsers for the two stages (single choice).

    E-number range validation is not done here; run_stage checks each sample's own candidate set (E1..En),
    so the parser itself is question-independent and can be built once and reused.
    """
    return {
        "s1": ChoiceParser(key="edge", normalizer=normalize_edge_choice),
        "s2": ChoiceParser(key="error_type", normalizer=normalize_type_choice),
    }


def preflight_thinking(args: argparse.Namespace) -> None:
    """Send one tiny request before batch runs to confirm the server accepts the thinking-mode setting."""
    probe = ChatOpenAI(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        temperature=0,
        max_retries=0,
        timeout=min(args.timeout, 60.0),
        model_kwargs={"extra_body": {"enable_thinking": bool(args.thinking)}},
    )
    try:
        probe.invoke("请只回复 ok")
    except Exception as exc:  # noqa: BLE001
        text = str(exc)
        lowered = text.lower()
        cannot_disable = not args.thinking and (
            "1210" in text or "不支持关闭思考" in text
            or "not support" in lowered or "only support" in lowered
        )
        if cannot_disable:
            raise RuntimeError(
                f"Model {args.model} does not support disabling thinking mode (server returned 400). "
                "Run with --thinking, or use a model that supports disabling thinking."
            ) from exc
        print(f"[warn] Thinking-mode preflight failed ({type(exc).__name__}): {text[:200]}; continuing.",
              file=sys.stderr, flush=True)


def run_dry(args: argparse.Namespace, samples: list[dict]) -> None:
    """No API call: print sample distribution and both prompt sizes to check settings and cost."""
    prompts = build_prompts()
    print(f"Samples: {len(samples)}")
    dist = {}
    for s in samples:
        dist[s["n_edges"]] = dist.get(s["n_edges"], 0) + 1
    print("Candidate edge count distribution:", dict(sorted(dist.items())))
    gold = {}
    for s in samples:
        gold[s["gold_type"]] = gold.get(s["gold_type"], 0) + 1
    print("Gold error type distribution:", gold)
    print(f"Thinking mode: {'on' if args.thinking else 'off'}; JSON mode: {'off' if args.no_json_mode else 'on'}")
    print()

    for s in samples[:2]:
        vars1 = {"question": s["question"], "n_edges": s["n_edges"],
                 "edge_lines": format_edge_lines(s["edges"]), "thinking": s["thinking"]}
        picked_edge = s["edges"][0]
        vars2 = {**vars1, "edge_desc": format_edge_desc(picked_edge, 1)}
        for name, prompt, var in (("Stage 1 localization", prompts["s1"], vars1),
                                  ("Stage 2 attribution", prompts["s2"], vars2)):
            msgs = prompt.format_prompt(**var).to_messages()
            chars = sum(len(str(m.content)) for m in msgs)
            print(f"{s['uid']}  {name} prompt {chars} chars (~{chars // 2} tokens)")
    print("\nTo view full prompts, add --show-prompt and run a single sample.")


def show_prompt(samples: list[dict], prompts: dict[str, ChatPromptTemplate]) -> None:
    """Print both full prompts of the first sample (for manual inspection, no request sent)."""
    s = samples[0]
    vars1 = {"question": s["question"], "n_edges": s["n_edges"],
             "edge_lines": format_edge_lines(s["edges"]), "thinking": s["thinking"]}
    vars2 = {**vars1, "edge_desc": format_edge_desc(s["edges"][0], 1)}
    for title, prompt, var in (("Stage 1 localization", prompts["s1"], vars1),
                               ("Stage 2 attribution", prompts["s2"], vars2)):
        print("\n" + "=" * 78)
        print(f"{title} (sample {s['uid']})")
        print("=" * 78)
        for m in prompt.format_prompt(**var).to_messages():
            print(f"\n----- {m.type.upper()} -----\n{m.content}")


def summarize(results: list[dict]) -> None:
    """Print evaluation summary: localization accuracy, type accuracy, conditional accuracy, confusion matrix."""
    if not results:
        print("No results to summarize.")
        return

    n = len(results)
    s1_ok = sum(1 for r in results if r["stage1"]["correct"])
    s2_ok = sum(1 for r in results if r["stage2"]["correct"])
    chain_ok = sum(1 for r in results if r["stage1"]["correct"] and r["stage2"]["correct"])
    cond = [r for r in results if r["stage1"]["correct"]]
    cond_ok = sum(1 for r in cond if r["stage2"]["correct"])

    print("\n================ Summary ================")
    print(f"Samples: {n}")
    print(f"Stage 1 localization accuracy: {s1_ok}/{n} = {100 * s1_ok / n:.1f}%")
    print(f"Stage 2 type accuracy (chained, includes stage 1 errors): {s2_ok}/{n} = {100 * s2_ok / n:.1f}%")
    print(f"Both stages correct (cascade): {chain_ok}/{n} = {100 * chain_ok / n:.1f}%")
    if cond:
        print(f"Conditional stage 2 accuracy given correct stage 1: {cond_ok}/{len(cond)} = "
              f"{100 * cond_ok / len(cond):.1f}%")

    # Localization difficulty by candidate count (single-candidate questions are auto-adopted and excluded from "model judgment")
    print("\nStage 1 by candidate edge count:")
    for k in sorted({r["gold"]["n_edges"] for r in results}):
        sub = [r for r in results if r["gold"]["n_edges"] == k]
        ok = sum(1 for r in sub if r["stage1"]["correct"])
        auto = sum(1 for r in sub if r["stage1"].get("auto_selected"))
        note = f" ({auto} single-candidate auto-selected)" if auto else ""
        print(f"  {k} candidates: {ok}/{len(sub)} = {100 * ok / len(sub):.1f}%{note}")

    # Stage 1 by gold error type: see "which error types are easier to localize"
    print("\nStage 1 by gold error type:")
    for t in ERROR_KEYS:
        sub = [r for r in results if r["gold"]["error_type"] == t]
        if not sub:
            continue
        ok = sum(1 for r in sub if r["stage1"]["correct"])
        print(f"  {gen.ERROR_TYPES[t]['zh']:<8}{ok:>4}/{len(sub):<4}= {100 * ok / len(sub):.1f}%")

    # Type judgment by gold type (only when localization is correct, avoiding contamination by localization errors)
    print("\nStage 2 by gold type (only samples with correct stage 1):")
    for t in ERROR_KEYS:
        sub = [r for r in cond if r["gold"]["error_type"] == t]
        if not sub:
            continue
        ok = sum(1 for r in sub if r["stage2"]["correct"])
        print(f"  {gen.ERROR_TYPES[t]['zh']:<8}{ok:>4}/{len(sub):<4}= {100 * ok / len(sub):.1f}%")

    # Confusion matrix (rows = gold, columns = predicted)
    print("\nStage 2 confusion matrix (only correct stage 1; rows=gold, cols=predicted):")
    header = "".ljust(10) + "".join(gen.ERROR_TYPES[t]["zh"].ljust(10) for t in ERROR_KEYS)
    print(header)
    for gt in ERROR_KEYS:
        row = [r for r in cond if r["gold"]["error_type"] == gt]
        cells = []
        for pt in ERROR_KEYS:
            cnt = sum(1 for r in row if r["stage2"]["selected"] == pt)
            cells.append(str(cnt).ljust(10))
        print(gen.ERROR_TYPES[gt]["zh"].ljust(10) + "".join(cells))

    fb1 = sum(1 for r in results if r["stage1"].get("random_fallback"))
    fb2 = sum(1 for r in results if r["stage2"].get("random_fallback"))
    auto1 = sum(1 for r in results if r["stage1"].get("auto_selected"))
    if fb1 or fb2 or auto1:
        print(f"\nRule-based auto-selection (single candidate): stage 1 {auto1}; random fallback: stage 1 {fb1}, stage 2 {fb2}")
    shallow = sum(1 for r in results if r["stage1"].get("parse_mode") == "shallow") + \
        sum(1 for r in results if r["stage2"].get("parse_mode") == "shallow")
    if shallow:
        print(f"Stage counts rescued by shallow parsing (model did not return JSON): {shallow}")

    total_ms = sum(r["total"]["elapsed_ms"] for r in results)
    tin = sum(r["total"]["token_usage"].get("prompt_tokens") or 0 for r in results)
    tout = sum(r["total"]["token_usage"].get("completion_tokens") or 0 for r in results)
    print(f"\nPer-sample mean: {total_ms / n / 1000:.1f}s, input {tin / n:.0f} tok, output {tout / n:.0f} tok")
    print("=====================================")


def run_batch(
    args: argparse.Namespace,
    samples: list[dict],
    out_path: Path,
) -> bool:
    """Run one batch: outer loop automatically retries failed samples; return whether all are complete."""
    prompts = build_prompts()
    parsers = build_parsers()
    llm = make_llm(args)

    error_path = out_path.with_suffix(".errors.jsonl")
    if args.overwrite:
        cleared = False
        for stale in (out_path, error_path):
            if stale.exists():
                stale.unlink()
                cleared = True
        if cleared:
            print(f"Cleared previous results: {out_path}")

    print(f"Model {args.model}, temperature {args.temperature}, "
          f"thinking {'on' if args.thinking else 'off'}, workers {args.workers}, "
          f"up to {args.retries} calls per stage; max rounds {args.max_rounds or 'unlimited'}")
    print(f"Output: {out_path}")

    if not args.thinking and any(s["uid"] not in read_done_uids(out_path) for s in samples):
        preflight_thinking(args)

    lock = threading.Lock()
    total = len(samples)
    failed_total = 0
    round_no = 0
    interrupted = False

    try:
        while True:
            done = read_done_uids(out_path)
            pending = [s for s in samples if s["uid"] not in done]
            if not pending:
                break
            if args.max_rounds and round_no >= args.max_rounds:
                break

            round_no += 1
            round_done = 0
            round_failed = 0
            print(f"\n---- Round {round_no}: pending {len(pending)} samples, "
                  f"completed {len(done)}/{total} ----", flush=True)

            def handle(sample: dict, round_no: int = round_no) -> None:
                nonlocal round_done, round_failed
                try:
                    record = diagnose_one(sample, llm, prompts, parsers, args)
                except Exception as exc:  # noqa: BLE001
                    print(f"[error] round {round_no} {sample['uid']}: {exc}",
                          file=sys.stderr, flush=True)
                    with lock:
                        round_failed += 1
                        with error_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({
                                "uid": sample["uid"],
                                "id": sample["id"],
                                "round": round_no,
                                "error": str(exc),
                                "traceback": traceback.format_exc(),
                                "at": datetime.now(timezone.utc).isoformat(),
                            }, ensure_ascii=False) + "\n")
                    return

                write_line(out_path, record, lock)
                with lock:
                    round_done += 1
                    finished = round_done + round_failed
                    if (finished == 1 or finished % max(1, len(pending) // 10) == 0
                            or finished == len(pending)):
                        mark1 = "✓" if record["stage1"]["correct"] else "✗"
                        mark2 = "✓" if record["stage2"]["correct"] else "✗"
                        print(f"[round {round_no} {finished}/{len(pending)}] {sample['uid']} "
                              f"stage1 {record['stage1']['selected']}{mark1} "
                              f"type {record['stage2']['selected']}{mark2} "
                              f"{record['total']['elapsed_ms']}ms", flush=True)

            if args.workers <= 1:
                for sample in pending:
                    handle(sample)
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futures = {pool.submit(handle, s): s for s in pending}
                    for future in as_completed(futures):
                        future.result()

            failed_total += round_failed
            done_now = len(read_done_uids(out_path))
            print(f"Round {round_no} finished: success {round_done}, failed {round_failed}, "
                  f"completed {done_now}/{total}", flush=True)
            if done_now >= total:
                break
            if args.max_rounds and round_no >= args.max_rounds:
                break
            if args.round_sleep > 0:
                print(f"Starting round {round_no + 1} in {args.round_sleep:g}s...", flush=True)
                time.sleep(args.round_sleep)
    except KeyboardInterrupt:
        interrupted = True
        print("\n[interrupted] Completed results are kept; rerun the same command to resume.", file=sys.stderr)

    done = read_done_uids(out_path)
    remaining = [s["uid"] for s in samples if s["uid"] not in done]
    print(f"\nRounds: {round_no}; completed {len(done)}/{total}; total failures {failed_total}")
    if remaining:
        preview = ", ".join(remaining[:5])
        print(f"Still incomplete ({len(remaining)}): {preview} ...; failure details: {error_path}")
    else:
        print("All samples completed.")

        # Summarize from the result file (including earlier rounds, so stats survive reruns)
    results = [r for r in read_jsonl(out_path) if r.get("uid") in done]
        # The same uid may appear on multiple lines after reruns; keep the last one in file order
    dedup: dict[str, dict] = {}
    for r in results:
        dedup[r["uid"]] = r
    summarize(list(dedup.values()))
    return not remaining and not interrupted


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Error-diagnosis ability test: stage 1 locates the erroneous relation, stage 2 classifies the error type."
    )
    p.add_argument("--student", type=Path, default=DEFAULT_STUDENT_PATH,
                   help="Student samples file (default: student.jsonl in current directory)")
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR,
                   help="Question bank directory (provides question text and candidate relations)")
    p.add_argument("--out", type=Path, default=None,
                   help="Output JSONL; default: results_error_<model>_thinking-*.jsonl in the current directory")
    p.add_argument("--uid", action="append", dest="uids", help="Run only the specified sample uid; repeatable")
    p.add_argument("--id", action="append", dest="ids", help="Run all samples of the specified question ID; repeatable")
    p.add_argument("--limit", type=int, default=None, help="Run only the first N samples (for debugging)")
    p.add_argument("--sample", type=int, default=None, help="Randomly sample N samples")
    p.add_argument("--seed", type=int, default=42, help="Random sampling seed (default 42)")
    p.add_argument("--workers", type=int, default=8, help="Number of worker threads (default 8)")
    p.add_argument("--retries", type=int, default=3, help="Retry attempts per failed stage")
    p.add_argument("--max-rounds", type=int, default=0,
                   help="Maximum number of automatic retry rounds; 0 means unlimited (default 0)")
    p.add_argument("--round-sleep", type=float, default=30.0,
                   help="Seconds to wait between rounds (default 30)")
    p.add_argument("--timeout", type=float, default=120.0, help="Request timeout in seconds")
    p.add_argument("--max-tokens", type=int, default=1024, help="Max output tokens per call (classification answers are short)")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default 0.0)")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable thinking mode (off by default; use --thinking to enable)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model name under test (TBD)")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="API base URL (TBD)")
    p.add_argument("--api-key", default=DEFAULT_API_KEY, help="API key (TBD)")
    p.add_argument("--no-json-mode", action="store_true", help="Do not send response_format")
    p.add_argument("--overwrite", action="store_true", help="Clear the output file and rerun everything")
    p.add_argument("--dry-run", action="store_true", help="Only inspect samples and prompts; no API calls")
    p.add_argument("--show-prompt", action="store_true",
                   help="With --limit 1, print both full-stage prompts; no API calls")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    questions = load_questions(args.dataset_dir)
    samples = load_samples(args.student, questions, uids=args.uids, ids=args.ids,
                           limit=args.limit, sample=args.sample, seed=args.seed)
    if not samples:
        print("No matching samples.", file=sys.stderr)
        return 1

    out_path = args.out or (TASK_DIR / results_filename(args.model, args.thinking))

    if args.dry_run:
        run_dry(args, samples)
        return 0
    if args.show_prompt:
        show_prompt(samples, build_prompts())
        return 0

    try:
        all_done = run_batch(args, samples, out_path)
    except RuntimeError as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 2
    return 0 if all_done else 2


if __name__ == "__main__":
    raise SystemExit(main())
