#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Knowledge_Tagging.py — Three-level structured annotation evaluation:
"core concepts -> cognitive relations -> learning performance indicators".

Three-stage pipeline (at most 3 independent calls per question, with no shared context;
if a stage has only one candidate, it is selected directly by rule):

    Stage 1  Give all junior-high math core concepts (39 knowledge-point nodes) and ask the model
             to select the nodes relevant to the question.
    Stage 2  Based on stage 1, list all cognitive relation triples whose endpoints are both in the
             selected node set (predecessor —relation type→ successor; self-loop "自相关" relations
             are also candidates). Multiple indicators under the same relation are not distinguished
             at this stage; the model selects relations.
    Stage 3  Expand the relations selected in stage 2 into all attached learning performance
             indicators (identified by edge_id) and ask the model to select.

Each step only asks the model to output an ID list (JSON) without any rationale, while recording
the latency and input/output tokens of each call. Results are appended line by line to
results_<model>_thinking-<on|off>.jsonl in the current directory.

Single-candidate rule: when a stage has only 1 candidate, the model is not called; that candidate
is adopted directly. The stage is marked auto_selected=true with zero latency and tokens. This
avoids repeated retries when the model returns an empty list for a stage with "no choice space"
and also saves one call.

Invalid-selection fallback: if a stage has more than one candidate and the model gives an invalid
selection for `retries` consecutive attempts (a valid empty array, or repeatedly returns IDs outside
the candidate list), the whole question is not marked failed; instead one candidate is sampled from
the legal candidate set using a seed derived from (question ID + stage + reason). The stage is
marked random_fallback=true and fallback_reason records empty_selection or invalid_ids. Other
failures (timeout, JSON parse error) are retried as usual and recorded as failed if retries are
exhausted, without random fallback.

Knowledge-graph retrieval rules (see README.md):
    - Node set: the 39 knowledge points in KG/knowledges.json whose codes start with P2-MA;
    - Edge set: 817 records in KG/P2-MA.json deduplicated by
      "both endpoint codes + relation type + indicator text" -> 815 edges, edge_id 0~814
      (consistent with the numbers referenced by annotations in info/ and dataset/);
    - Relation triples: the 815 edges are merged by (head, tail, relation) into 156 triples,
      numbered T001~T156;
    - Stage 2 candidates: triples whose head and tail are both in the stage 1 selected set
      (undirected relations also require both endpoints to be selected);
    - Stage 3 candidates: all indicators attached to the relations selected in stage 2.
      One indicator corresponds to one edge, with edge_id as the indicator ID.

Usage:
    python Knowledge_Tagging.py --dry-run                  # check graph retrieval and prompt size only, no API call
    python Knowledge_Tagging.py --limit 1                  # debug: run 1 question (3 calls)
    python Knowledge_Tagging.py --id <question_id> --limit 1  # run a specific question
    python Knowledge_Tagging.py --workers 8                # batch concurrency; failed questions go to the next round
    python Knowledge_Tagging.py --thinking                 # enable thinking mode (off by default)
    python Knowledge_Tagging.py --max-rounds 10 --round-sleep 30
    python Knowledge_Tagging.py --out results_x.jsonl      # custom output file

By default results are written to results_<model>_thinking-off.jsonl in the current directory;
with --thinking they go to results_<model>_thinking-on.jsonl, keeping the two modes separate.

Automatic retry: a run loops "recompute unfinished questions -> run one round -> wait -> recompute"
until all questions have results or --max-rounds is reached (0 means unlimited rounds). Exit code
is 0 when everything is complete, and 2 when some questions remain unfinished.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_community.chat_models import ChatOpenAI


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

TASK_DIR = Path(__file__).resolve().parent               # Current directory (scripts, dataset/, KG/ are siblings)
ROOT = TASK_DIR                                           # Project root
DEFAULT_DATASET_DIR = ROOT / "dataset"                   # Question bank (2,015 annotated questions)
DEFAULT_KG_DIR = ROOT / "KG"                             # Knowledge graph

# Model-call configuration (TO BE FILLED)
DEFAULT_MODEL = "TBD (model name)"
DEFAULT_BASE_URL = "TBD (base URL)"
DEFAULT_API_KEY = "TBD (API Key)"

SLEEP_TIME = 0

# Undirected relation types: these two have no direction in the graph and are shown as "(undirected)" in the candidate list.
UNDIRECTED_RELATIONS = {"比较对比", "建模构建"}

# Domain/topic code -> Chinese name, used to group the node list.
DOMAIN_NAME = {"01": "数与代数", "02": "图形与几何", "03": "统计与概率"}
TOPIC_NAME = {
    "0101": "数与式",
    "0102": "方程与不等式",
    "0103": "函数",
    "0201": "图形的性质与认识",
    "0202": "图形的变化与坐标",
    "0301": "统计",
    "0302": "概率",
}


# ---------------------------------------------------------------------------
# Prompt templates
#
# The system prompts of the three stages share the same structure:
# role -> stage task -> selection criteria -> output format.
# Braces in JSON examples must be written as {{ }} to avoid ChatPromptTemplate's
# variable-placeholder syntax; otherwise they are treated as template variables and cause errors.
# ---------------------------------------------------------------------------

S1_SYSTEM_TEMPLATE = """\
你是一位初中数学专家教师，熟悉初中数学知识结构与解题认知过程。
这是一项“三级结构化标注”能力测试，共三个阶段；当前是第 1 阶段：选择核心概念（知识点节点）。

【任务】
你会得到一道初中数学习题和一份按领域、主题分组的核心概念清单（每个概念带 12 位编码）。
请判断：解这道题时的认知过程需要调用清单中的哪些知识点，并给出它们的编码。

【选择标准】
- 以“解题时实际发生的认知活动”为准，而不是题目字面提到了什么。
- 为完成解题所必需的基础知识点也要选，例如必要的有理数运算、等式性质、图形性质。
- 只选必要的：背景性、与本题解法无关的知识点不要选，也不要为了凑数多选。
- 至少选择 1 个知识点。
- 只能使用清单中给出的编码，不要臆造编码或名称。

【输出要求】
只输出一个 JSON 对象，不要输出任何解释文字，不要使用 Markdown 代码块。格式为：
{{"nodes": ["P2-MAK010101", "P2-MAK010201"]}}
"""

S2_SYSTEM_TEMPLATE = """\
你是一位初中数学专家教师，熟悉初中数学知识结构与解题认知过程。
这是一项“三级结构化标注”能力测试，共三个阶段；当前是第 2 阶段：选择认知关系（三元组）。

【任务】
你会得到一道初中数学习题、上一阶段选中的知识点，以及一份候选认知关系清单。
清单里的每一项是知识图谱中的一条关系——「前继知识点 → 关系类型 → 后继知识点」，
并带有一个固定的三元组编号（形如 T012）。候选范围是两端知识点都在上一阶段选中范围内的关系。
注意：一条关系上可能挂载多条学习表现指标，本阶段只判断这条关系是否被用到，
不区分具体指标（指标留到第 3 阶段选择）。每行格式为：
    T012 | 前继知识点 —关系类型→ 后继知识点
无向关系写作：
    T013 | 知识点 —关系类型（无向）— 知识点
请选出解这道题时认知过程真正需要的关系，输出三元组编号。

【关系类型的含义】
- 自相关：前继与后继是同一个知识点的自环关系，不跨知识点；它承载该知识点内部的能力层次推进
  （辨识 → 理解 → 运用 → 综合），相当于一条“能力桶”关系。
- 应用实践：前知识点是相关工具、线索或条件，后知识点是某项任务、程序或知识。
- 推理论证：从前知识点出发，通过逻辑链条形成与后知识点的联系。
- 建模构建：需要整合两知识点从而建立进阶的关系与模型。
- 整体与部分：后知识点是前知识点的组成部分或子类。
- 比较对比：两知识点之间具有有较为丰富的异同点需要进行对比、分析。
- 扩展延伸：后知识点可由前知识点拓展范围或条件后得到。
- 转化迁移：通过对前知识点基于相应情境需求进行适应性调整后得到后知识点。
- 实例化：前知识点是相对抽象的概念，后知识点是更为具体的表现、情境或案例。
- 等价表述：后知识点是表征前知识点的某种形式。

【关于自相关关系】
- 自相关与其他关系不互斥：同一个知识点既可能通过自相关关系体现内部能力递进，也可能同时与
  其他知识点构成应用实践、转化迁移等关系，两类关系可以同时选中。
- 一条关系可能承载多个能力动作；本阶段只判断“这条关系是否被用到”，具体匹配哪条指标
  留到下一阶段判断，因此不要因为“一条关系说不清所有细节”就放弃它。
- 若只选跨知识点关系、漏掉真正承担该步骤的自相关关系，下一阶段会因为缺少可选指标而无法标注；
  宁可覆盖完整，也不要刻意压到最少。

【选择标准】
- 凡是在解题认知过程中真实发生的关系都应选中：不要为了让清单变短而刻意只选一条，
  也不要为了凑数选择与本题无关的关系。
- 每条选中的关系都应能对应解题中的一个实际推进步骤；同一条关系可以覆盖多个步骤，不必拆成多条。
- 只在候选清单中选择，不要臆造三元组编号。
- 至少选择 1 条关系。

【输出要求】
只输出一个 JSON 对象，不要输出任何解释文字，不要使用 Markdown 代码块。格式为：
{{"triples": ["T012", "T013"]}}
"""

S3_SYSTEM_TEMPLATE = """\
你是一位初中数学专家教师，熟悉初中数学知识结构与解题认知过程。
这是一项“三级结构化标注”能力测试，共三个阶段；当前是第 3 阶段：选择学习表现指标。

【任务】
你会得到一道初中数学习题、上一阶段选中的认知关系，以及这些关系上挂载的全部学习表现指标。
一条关系可能挂载多条指标（例如同一知识点的自相关关系下可以有多个能力层次或多元内容），
每条指标用其所在边的 edge_id 标识，格式为：
    edge_id | 指标文本
请逐条判断指标是否与本题解题过程相符，输出被选中指标的 edge_id。

【选择标准】
- 指标文本描述的是该条关系上的能力要求；只有它与本题实际发生的认知动作一致时才选。
- 如果某条指标与本题无关、范围过宽或过窄，不要选它。
- 同一条关系下可以同时选中多条指标；若该关系下的指标都不贴切，可以只选其他关系下的指标。
- 只使用清单中的 edge_id，不要臆造。
- 至少选择 1 条指标。

【输出要求】
只输出一个 JSON 对象，不要输出任何解释文字，不要使用 Markdown 代码块。格式为：
{{"indicators": [12, 34]}}
"""

S1_HUMAN_TEMPLATE = """\
【习题】
{question}

【核心概念清单（共 {n_nodes} 个）】
{nodes}
"""

S2_HUMAN_TEMPLATE = """\
【习题】
{question}

【上一阶段选中的知识点】
{selected_nodes}

【候选认知关系（共 {n_triples} 条三元组）】
{triples}
"""

S3_HUMAN_TEMPLATE = """\
【习题】
{question}

【上一阶段选中的认知关系（共 {n_triples} 条三元组）】
{selected_triples}

【候选学习表现指标（共 {n_indicators} 条，格式：edge_id | 指标文本）】
{indicators}
"""


# ---------------------------------------------------------------------------
# Knowledge-graph loading and retrieval
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class KnowledgeGraph:
    """Read-only index of the junior-high math knowledge graph.

    Responsibilities:
    1. Read the knowledge-point code table and relation records, and rebuild edges with edge_id;
    2. Merge edges by (endpoints + relation type) into a triple (relation) index;
    3. Retrieve candidate relations and indicators whose endpoints are both in the given node set;
    4. Render nodes/relations/indicators as concise candidate lists for prompts.
    """

    def __init__(self, kg_dir: Path) -> None:
        # Knowledge points: knowledges.json[0] maps {name: [code, ...]}; keep only junior-high math P2-MA.
        kn = load_json(kg_dir / "knowledges.json")
        self.code2name: dict[str, str] = {}
        for name, codes in kn[0].items():
            for code in codes:
                if code.startswith("P2-MA"):
                    self.code2name[code] = name

        # Relation records: build edges in file order; records with identical four-element keys share one edge_id.
        # For undirected relations (比较对比, 建模构建), normalize both endpoint codes in ascending order so that
        # forward and backward spellings merge. This matches section 6 of the KG documentation, and the rebuilt
        # ids correspond directly to the edge_id values annotated in info/ and dataset/ (verified against all
        # 4,666 annotated edge instances).
        records = load_json(kg_dir / "P2-MA.json")
        self.edges: list[dict] = []
        seen: dict[tuple, int] = {}
        for rec in records:
            head_name, head_code = rec["head"]
            tail_name, tail_code = rec["tail"]
            if head_code not in self.code2name or tail_code not in self.code2name:
                continue
            rel_type, rel_text = rec["relation"]
            if rel_type in UNDIRECTED_RELATIONS:
                a, b = sorted([head_code, tail_code])
                key = (a, b, rel_type, rel_text)
            else:
                a, b = head_code, tail_code
                key = (a, b, rel_type, rel_text)
            if key in seen:
                continue
            seen[key] = len(self.edges)
            self.edges.append(
                {
                    "edge_id": len(self.edges),
                    "head": a,
                    "tail": b,
                    "head_name": self.code2name[a],
                    "tail_name": self.code2name[b],
                    "relation": rel_type,
                    "text": rel_text,
                    "directed": rel_type not in UNDIRECTED_RELATIONS,
                }
            )
        self.by_id = {e["edge_id"]: e for e in self.edges}
        self.node_codes = sorted(self.code2name)

        # Triple index: stage 2 distinguishes only "predecessor —relation type→ successor", not indicator text,
        # so the 815 edges are merged by (head, tail, relation). In practice this yields 156 relations, each with
        # 1~32 indicators (i.e. 1~32 edges). IDs look like T001 and are assigned after sorting by
        # (head, tail, relation), ensuring identical numbering on every run for the same graph.
        grouped_triples: dict[tuple, list[int]] = {}
        for e in self.edges:
            grouped_triples.setdefault(
                (e["head"], e["tail"], e["relation"]), []
            ).append(e["edge_id"])

        self.triples: list[dict] = []
        for key in sorted(grouped_triples):
            head, tail, relation = key
            edge_ids = sorted(grouped_triples[key])
            self.triples.append(
                {
                    "id": f"T{len(self.triples) + 1:03d}",
                    "head": head,
                    "tail": tail,
                    "head_name": self.code2name[head],
                    "tail_name": self.code2name[tail],
                    "relation": relation,
                    "directed": self.by_id[edge_ids[0]]["directed"],
                    "edge_ids": edge_ids,
                }
            )
        self.triple_by_id = {t["id"]: t for t in self.triples}

        # Triple-index fingerprint: sha256 over a canonical serialization of ids, endpoints, relation types and indicator lists.
        # The fingerprint is identical for the same KG; results from different models are comparable if fingerprints match.
        canonical = json.dumps(
            [
                {
                    "id": t["id"],
                    "head": t["head"],
                    "relation": t["relation"],
                    "tail": t["tail"],
                    "edge_ids": t["edge_ids"],
                }
                for t in self.triples
            ],
            ensure_ascii=False,
            sort_keys=True,
        )
        self.triple_fingerprint = hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest()

    # ---- Retrieval --------------------------------------------------------

    def candidate_triples(self, node_codes: Iterable[str]) -> list[dict]:
        """Return all triples whose two endpoints are in node_codes (in fixed id order).

        Stage 2 candidates are "relations", not "edges": multiple indicators under the same
        relation are not expanded at this stage and are left for stage 3. Undirected relations
        also require both endpoints to be selected, avoiding nodes in the candidate list that
        stage 1 did not mark.
        """
        selected = set(node_codes)
        return [
            t
            for t in self.triples
            if t["head"] in selected and t["tail"] in selected
        ]

    def edges_for_triples(self, triple_ids: Iterable[str]) -> list[dict]:
        """Expand the triples selected in stage 2 into all indicators (edges attached to those relations)."""
        wanted = set(triple_ids)
        edge_ids = sorted(
            {
                eid
                for t in self.triples
                if t["id"] in wanted
                for eid in t["edge_ids"]
            }
        )
        return [self.by_id[i] for i in edge_ids]

    # ---- Rendering --------------------------------------------------------

    def format_nodes(self) -> str:
        """Render the 39 knowledge points grouped by domain/topic as list text."""
        grouped: dict[str, dict[str, list[tuple[str, str]]]] = {}
        for code in self.node_codes:
            digits = code[6:]                   # P2-MAK + 6 digits
            domain, topic = digits[:2], digits[:4]
            grouped.setdefault(domain, {}).setdefault(topic, []).append(
                (code, self.code2name[code])
            )

        lines: list[str] = []
        for domain in sorted(grouped):
            lines.append(f"[{domain} {DOMAIN_NAME.get(domain, domain)}]")
            for topic in sorted(grouped[domain]):
                lines.append(f"  {topic} {TOPIC_NAME.get(topic, topic)}")
                for code, name in grouped[domain][topic]:
                    lines.append(f"    {code}  {name}")
        return "\n".join(lines)

    @staticmethod
    def format_node_list(node_codes: Iterable[str]) -> str:
        """Echo the stage 1 selected knowledge points in stage 2 input for the model's reference."""
        return "\n".join(f"- {c}" for c in node_codes)

    @staticmethod
    def format_triple_line(triple: dict) -> str:
        """Compact rendering of one relation: `T012 | head —relation→ tail` (without indicator text)."""
        if triple["directed"]:
            return (
                f"{triple['id']} | {triple['head_name']} "
                f"—{triple['relation']}→ {triple['tail_name']}"
            )
        return (
            f"{triple['id']} | {triple['head_name']} "
            f"—{triple['relation']}（无向）— {triple['tail_name']}"
        )

    @classmethod
    def format_triples(cls, triples: Iterable[dict]) -> str:
        return "\n".join(cls.format_triple_line(t) for t in triples)

    @classmethod
    def format_selected_triples(cls, triples: Iterable[dict]) -> str:
        return "\n".join(f"- {cls.format_triple_line(t)}" for t in triples)

    @staticmethod
    def format_indicators(edges: Iterable[dict]) -> str:
        """Stage 3 candidate list: indicators are identified by edge ID, with text stripped."""
        return "\n".join(
            f"{e['edge_id']} | {str(e['text']).strip()}" for e in edges
        )


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def iter_json_objects(text: str) -> list[str]:
    """Scan all top-level balanced {...} fragments in text, skipping braces inside strings.

    With thinking enabled, the response may contain reasoning text with braces or multiple JSON
    blocks; trying candidates one by one is safer than "first { to last }", which could merge two
    JSON objects.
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
    """The model returned a valid empty array (confirming none is suitable), not a format error."""


class InvalidCandidateIDError(OutputParserException):
    """The model returned IDs outside the candidate list (hallucination or out-of-range); retry needed."""


class FallbackExhausted(RuntimeError):
    """Invalid selections (empty array or out-of-list IDs) for `retries` consecutive attempts trigger random fallback.

    Carries cumulative latency and tokens for the round so fallback calls count toward cost;
    `reason` records which invalid-selection type triggered it (empty_selection / invalid_ids).
    """

    def __init__(
        self,
        message: str,
        elapsed_ms: int,
        token_usage: dict,
        attempts: int,
        reason: str,
    ) -> None:
        super().__init__(message)
        self.elapsed_ms = elapsed_ms
        self.token_usage = token_usage
        self.attempts = attempts
        self.reason = reason


class IDListParser(BaseOutputParser[dict]):
    """Parse the ID-list JSON returned by the model.

    Responsibilities:
    1. Tolerate Markdown code fences and surrounding noise (the model occasionally adds commentary);
    2. Accept only the allowed keys (nodes / edges / indicators) and coerce elements to target types;
    3. Deduplicate while preserving order; raise EmptySelectionError on an empty list
       (upper layers decide whether to use random fallback).

    Note: BaseOutputParser is pydantic-based; fields must be declared as class attributes and
    cannot be assigned directly in __init__.
    """

    key: str
    cast: Any = str

    def parse(self, text: str) -> dict:
        raw = (text or "").strip()
        if not raw:
            raise OutputParserException("Model returned an empty response.")

        # Try in order: fenced code-block content, the whole text, then each balanced {...} fragment (from last to first).
        segments = [m.group(1).strip() for m in re.finditer(
            r"```(?:json)?\s*(.*?)```", raw, flags=re.S | re.I
        )]
        segments.append(raw)

        data = None
        for seg in segments:
            candidates = [seg] + list(reversed(iter_json_objects(seg)))
            for cand in candidates:
                cand = cand.strip()
                if not cand.startswith("{"):
                    continue
                try:
                    obj = json.loads(cand)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and self.key in obj:
                    data = obj
                    break
            if data is not None:
                break

        if data is None:
            raise OutputParserException(
                f"No JSON object containing {self.key} found: {raw[:300]!r}"
            )

        items = data.get(self.key)
        if not isinstance(items, list):
            raise OutputParserException(f"Missing {self.key} list: {data!r}")

        out: list[Any] = []
        for item in items:
            try:
                value = self.cast(item)
            except (TypeError, ValueError) as exc:
                raise OutputParserException(f"Unable to cast {self.key} element: {item!r}") from exc
            if value not in out:
                out.append(value)

        if not out:
# Use dedicated exception types to distinguish "model confirms nothing fits (empty array)" from other parse errors,
# so upper layers can decide whether to enable random-fallback sampling.
            raise EmptySelectionError(f"{self.key} is empty; each stage requires selecting at least 1 item.")
        return {self.key: out}


# ---------------------------------------------------------------------------
# Single-stage call
# ---------------------------------------------------------------------------

def extract_usage(ai_message) -> dict:
    """Extract token usage from an AIMessage, supporting both usage_metadata and response_metadata."""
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


def choose_stage(
    llm: ChatOpenAI,
    prompt: ChatPromptTemplate,
    parser: IDListParser,
    variables: dict,
    candidate_ids: list,
    allowed: set,
    retries: int,
    stage_name: str,
) -> tuple[list, dict]:
    """Run one stage: single candidate is adopted by rule; otherwise call the model.

    Rule 1: if only 1 candidate remains, there is only one legal answer regardless of what the
    model says, so return it directly. This saves a call and prevents repeated retries caused by
    an empty model response when there is "no choice space".

    Rule 2: if there is more than 1 candidate but the model gives an invalid selection for
    `retries` consecutive attempts -- a valid empty array (confirming none fits), or repeatedly
    IDs outside the candidate list (hallucination/out-of-range) -- do not fail the whole question.
    Instead sample one from the legal candidate set and mark random_fallback=True. The seed is
    derived from (question ID + stage name + fallback reason), so reruns on the same question
    reproduce the same fallback choice.

    Returns (selected ID list, stage metadata). On auto-selection elapsed_ms=0, tokens are all 0,
    and attempts=0 with auto_selected=True; random fallback keeps the cumulative latency and tokens
    of the attempts.
    """
    if not candidate_ids:
        raise RuntimeError(f"{stage_name} has no candidates; cannot continue")

    if len(candidate_ids) == 1:
        return [candidate_ids[0]], {
            "elapsed_ms": 0,
            "token_usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            "attempts": 0,
            "auto_selected": True,
            "random_fallback": False,
            "fallback_reason": None,
        }

    try:
        chosen, meta = run_stage(
            llm, prompt, parser, variables, allowed, retries, stage_name
        )
    except FallbackExhausted as exc:
# Consecutive invalid selections (empty array or out-of-list IDs) trigger random fallback instead of failing the question.
# The seed includes the fallback reason so reruns of the same question are reproducible.
        seed = f"{stage_name}:{exc.reason}"
        picked = random.Random(seed).choice(list(candidate_ids))
        return [picked], {
            "elapsed_ms": exc.elapsed_ms,
            "token_usage": exc.token_usage,
            "attempts": exc.attempts,
            "auto_selected": False,
            "random_fallback": True,
            "fallback_reason": exc.reason,
        }
    meta["auto_selected"] = False
    meta["random_fallback"] = False
    meta["fallback_reason"] = None
    return chosen, meta


def run_stage(
    llm: ChatOpenAI,
    prompt: ChatPromptTemplate,
    parser: IDListParser,
    variables: dict,
    allowed: set,
    retries: int,
    stage_name: str,
) -> tuple[list, dict]:
    """Run one stage: call the model -> parse -> verify all IDs are within the candidate set.

    Verification failures (empty array, out-of-list IDs, JSON parse errors, etc.) are treated as
    failed attempts and retried. After `retries` consecutive failures:
      - if the failure is an invalid selection (empty array / out-of-list IDs), raise
        FallbackExhausted so choose_stage can apply random fallback;
      - otherwise (timeout, parse failure), raise RuntimeError so upper layers record a failure.
    Returns (selected ID list, stage latency and token metadata).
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

            invalid = [x for x in chosen if x not in allowed]
            if invalid:
                # Use a dedicated exception for "out-of-list ID (hallucination/out-of-range)" so retries can end with random fallback.
                raise InvalidCandidateIDError(
                    f"{stage_name}: IDs outside the candidate list: {invalid[:5]}"
                )

            return chosen, {
                "elapsed_ms": elapsed_ms,
                "token_usage": usage,
                "attempts": attempt,
            }
        except Exception as exc:  # noqa: BLE001
            # Even when the call itself fails (timeout, connection error), include this round's latency in fallback statistics.
            if not counted:
                elapsed_total += int((time.perf_counter() - started) * 1000)
            last_error = exc
            if attempt < retries:
                sleep_s = min(2 ** (attempt - 1), 10)
                print(
                    f"[warn] {stage_name} failed on attempt {attempt}: {exc}; retrying in {sleep_s}s",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(sleep_s)

# Distinguish "invalid selection" (empty array / out-of-list IDs) from other failures:
# only the former allows upper layers to apply random fallback; timeouts and JSON parse errors are still failures.
    if isinstance(last_error, (EmptySelectionError, InvalidCandidateIDError)):
        if isinstance(last_error, EmptySelectionError):
            reason, label = "empty_selection", "empty list"
        else:
            reason, label = "invalid_ids", "out-of-list IDs"
        raise FallbackExhausted(
            f"{stage_name} gave invalid selections for {retries} consecutive attempts ({label})",
            elapsed_ms=elapsed_total,
            token_usage=token_total,
            attempts=retries,
            reason=reason,
        ) from last_error

    raise RuntimeError(f"{stage_name} failed for {retries} consecutive attempts: {last_error}")


# ---------------------------------------------------------------------------
# Three-stage pipeline for one question
# ---------------------------------------------------------------------------

def annotate_one(
    item: dict,
    kg: KnowledgeGraph,
    llm: ChatOpenAI,
    prompts: dict[str, ChatPromptTemplate],
    parsers: dict[str, IDListParser],
    args: argparse.Namespace,
) -> dict:
    """Run all three stages for one question and return a record ready to write as JSONL."""
    qid = item["id"]
    question = (item.get("question") or "").strip()
    started_at = datetime.now(timezone.utc)
    wall_start = time.perf_counter()

    # ---- Stage 1: select core concepts (candidates = all 39 knowledge points) ----
    all_nodes = kg.node_codes
    nodes_chosen, meta1 = choose_stage(
        llm, prompts["s1"], parsers["s1"],
        {
            "question": question,
            "n_nodes": len(all_nodes),
            "nodes": kg.format_nodes(),
        },
        candidate_ids=list(all_nodes),
        allowed=set(all_nodes),
        retries=args.retries,
        stage_name=f"{qid} stage 1",
    )
    time.sleep(SLEEP_TIME)

    # ---- Stage 2: select cognitive relations (candidates = triples with both endpoints in stage 1 output) ----
    # Only the "relation" level is expanded here; multiple indicators under the same relation are not candidates yet.
    cand_triples = kg.candidate_triples(nodes_chosen)
    if not cand_triples:
        raise RuntimeError(f"{qid} stage 2 has no candidate relations (stage 1 selected only {nodes_chosen})")
    triples_chosen, meta2 = choose_stage(
        llm, prompts["s2"], parsers["s2"],
        {
            "question": question,
            "selected_nodes": kg.format_node_list(nodes_chosen),
            "n_triples": len(cand_triples),
            "triples": kg.format_triples(cand_triples),
        },
        candidate_ids=[t["id"] for t in cand_triples],
        allowed={t["id"] for t in cand_triples},
        retries=args.retries,
        stage_name=f"{qid} stage 2",
    )
    time.sleep(SLEEP_TIME)

    # ---- Stage 3: select learning performance indicators (candidates = all indicators attached to stage 2 relations) ----
    # A relation may have multiple indicators, so the candidate count is usually larger than stage 2's selection.
    # If only one candidate remains (e.g. a relation with a single indicator), adopt it directly without calling the model.
    selected_triples = [kg.triple_by_id[t] for t in triples_chosen]
    selected_edges = kg.edges_for_triples(triples_chosen)
    indicators_chosen, meta3 = choose_stage(
        llm, prompts["s3"], parsers["s3"],
        {
            "question": question,
            "n_triples": len(selected_triples),
            "selected_triples": kg.format_selected_triples(selected_triples),
            "n_indicators": len(selected_edges),
            "indicators": kg.format_indicators(selected_edges),
        },
        candidate_ids=[e["edge_id"] for e in selected_edges],
        allowed={e["edge_id"] for e in selected_edges},
        retries=args.retries,
        stage_name=f"{qid} stage 3",
    )

    finished_at = datetime.now(timezone.utc)
    total_ms = int((time.perf_counter() - wall_start) * 1000)
    time.sleep(SLEEP_TIME)

    def sum_tokens(*metas: dict) -> dict:
        """Sum token usage across the three stages, treating missing fields as 0."""
        total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for meta in metas:
            usage = meta.get("token_usage") or {}
            for k in total:
                total[k] += int(usage.get(k) or 0)
        return total

    return {
        "id": qid,
        "model": args.model,
        # Record sampling temperature and thinking mode for reproducibility; default temperature 0 with thinking off.
        "temperature": args.temperature,
        "thinking": bool(args.thinking),
        "question": question,
        "started_at": started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage1": {
            "candidate_total": len(all_nodes),
            "selected_nodes": nodes_chosen,
            **meta1,
        },
        "stage2": {
            "candidate_total": len(cand_triples),
            "candidate_triples": [t["id"] for t in cand_triples],
            "selected_triples": triples_chosen,
            **meta2,
        },
        "stage3": {
            "candidate_total": len(selected_edges),
            "candidate_indicators": [e["edge_id"] for e in selected_edges],
            "selected_indicators": indicators_chosen,
            **meta3,
        },
        "total": {
            "elapsed_ms": total_ms,
            "token_usage": sum_tokens(meta1, meta2, meta3),
        },
    }


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_items(dataset_dir: Path, ids: list[str] | None, limit: int | None) -> list[dict]:
    """Read questions from dataset/ (id and question only), sorted by filename for reproducibility."""
    wanted = set(ids) if ids else None
    items: list[dict] = []
    for path in sorted(dataset_dir.glob("*.json")):
        if wanted is not None and path.stem not in wanted:
            continue
        doc = load_json(path)
        items.append({"id": doc["id"], "question": doc.get("question") or ""})
    if limit is not None and limit >= 0:
        items = items[:limit]
    return items


def sanitize_model_name(model: str) -> str:
    """Use the model name in filenames: replace slashes, colons, etc. with underscores."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")


def results_filename(model: str, thinking: bool) -> str:
    """Result filename: include thinking mode to keep the two modes in separate files."""
    tag = "thinking-on" if thinking else "thinking-off"
    return f"results_{sanitize_model_name(model)}_{tag}.jsonl"


def read_done_ids(path: Path) -> set[str]:
    """Read completed question IDs from an existing JSONL file for resume support."""
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def write_line(path: Path, record: dict, lock: threading.Lock) -> None:
    """Append one JSON line in a thread-safe manner."""
    payload = json.dumps(record, ensure_ascii=False)
    with lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(payload + "\n")


def make_llm(args: argparse.Namespace) -> ChatOpenAI:
    kwargs: dict[str, Any] = dict(
        openai_api_key=args.api_key,
        openai_api_base=args.base_url,
        model_name=args.model,
        temperature=args.temperature,
        max_retries=0,
        request_timeout=args.timeout,
    )
# Thinking mode is passed explicitly to the model API via extra_body:
#   off by default (enable_thinking=false); enable with --thinking.
# Explicit declaration rather than relying on server defaults keeps settings consistent across models and runs.
    model_kwargs: dict[str, Any] = {
        "extra_body": {"enable_thinking": bool(args.thinking)}
    }
    if not args.no_json_mode:
        model_kwargs["response_format"] = {"type": "json_object"}
    kwargs["model_kwargs"] = model_kwargs
    return ChatOpenAI(**kwargs)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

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
        "s3": ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(S3_SYSTEM_TEMPLATE),
            HumanMessagePromptTemplate.from_template(S3_HUMAN_TEMPLATE),
        ]),
    }


def build_parsers() -> dict[str, IDListParser]:
    # Stage 1/2/3 keys are nodes / triples / indicators respectively;
    # stage 1 outputs knowledge-point codes, stage 2 outputs triple IDs (T001 form), stage 3 outputs integer edge_ids.
    return {
        "s1": IDListParser(key="nodes", cast=str),
        "s2": IDListParser(key="triples", cast=str),
        "s3": IDListParser(key="indicators", cast=int),
    }


def triple_index_payload(kg: KnowledgeGraph) -> list[dict]:
    """Serializable form of the triple index: id, endpoints, relation type, directedness, indicator edge IDs."""
    return [
        {
            "id": t["id"],
            "head": t["head"],
            "head_name": t["head_name"],
            "relation": t["relation"],
            "tail": t["tail"],
            "tail_name": t["tail_name"],
            "directed": t["directed"],
            "edge_ids": t["edge_ids"],
        }
        for t in kg.triples
    ]


def _write_json_file(path: Path, payload) -> None:
    """Atomically write JSON (write a temporary file, then replace)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def write_triple_index(kg: KnowledgeGraph, path: Path) -> str:
    """Export the triple index and return its fingerprint.

    Write rules (to keep results comparable across models):
    - file does not exist: write directly to path;
    - file exists with identical content: do not rewrite;
    - file exists with different content (KG changed; ids may have shifted): keep the old file,
      save the new index as `triple_index.<first 8 chars of fingerprint>.json` with a warning,
      so historical results' numbering is never silently overwritten.
    """
    payload = triple_index_payload(kg)
    fp = kg.triple_fingerprint

    if path.exists():
        try:
            existing = load_json(path)
        except (json.JSONDecodeError, OSError):
            existing = None
        if existing == payload:
            return fp

        alt_path = path.with_name(f"{path.stem}.{fp[:8]}{path.suffix}")
        if alt_path.exists():
            try:
                if load_json(alt_path) == payload:
                    return fp
            except (json.JSONDecodeError, OSError):
                pass
        _write_json_file(alt_path, payload)
        print(
            f"[warn] {path.name} differs from the current graph (new fingerprint {fp[:8]}); "
            f"kept the existing index and wrote the new one to {alt_path.name}; "
            "verify triple_index_fingerprint matches across result rows before comparing models.",
            file=sys.stderr,
            flush=True,
        )
        return fp

    _write_json_file(path, payload)
    return fp


def run_dry(args: argparse.Namespace, kg: KnowledgeGraph, items: list[dict]) -> None:
    """No API call: print graph size and stage 1 prompt size to check retrieval rules and cost."""
    prompts = build_prompts()
    print("Graph size:")
    print(f"  Nodes: {len(kg.node_codes)}")
    print(f"  Edges (indicators): {len(kg.edges)} (undirected "
          f"{sum(1 for e in kg.edges if not e['directed'])}, "
          f"self-loops {sum(1 for e in kg.edges if e['head'] == e['tail'])})")
    print(f"  Triples (relations): {len(kg.triples)}, "
          f"each with {min(len(t['edge_ids']) for t in kg.triples)}~"
          f"{max(len(t['edge_ids']) for t in kg.triples)} indicators")
    print(f"  Triple index fingerprint: {kg.triple_fingerprint[:8]}")
    print(f"  Thinking mode: {'on' if args.thinking else 'off'}")
    print(f"  Stage 1 prompt node-list chars: {len(kg.format_nodes())}")
    print()

    show = min(len(items), 3)
    for item in items[:show]:
        msgs = prompts["s1"].format_prompt(
            question=item["question"],
            n_nodes=len(kg.node_codes),
            nodes=kg.format_nodes(),
        ).to_messages()
        chars = sum(len(m.content) for m in msgs)
        print(f"{item['id']}  question {len(item['question'])} chars  stage 1 prompt {chars} chars")


def preflight_thinking(args: argparse.Namespace) -> None:
    """Send one tiny request before batch runs to confirm the server accepts the thinking-mode setting.

    Background: some models only allow thinking enabled and return HTTP 400 when
    enable_thinking=false. Without this preflight, the whole first round would fail.
    Sending "please reply ok only" has negligible cost; warnings other than "cannot disable thinking"
    are logged without blocking, so network jitter is not mistaken for a config error.
    """
    probe = ChatOpenAI(
        openai_api_key=args.api_key,
        openai_api_base=args.base_url,
        model_name=args.model,
        temperature=0,
        max_retries=0,
        request_timeout=min(args.timeout, 60.0),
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


def run_batch(
    args: argparse.Namespace,
    kg: KnowledgeGraph,
    items: list[dict],
    out_path: Path,
) -> bool:
    """Process one batch: the outer loop automatically retries failed questions.

    At the start of each round it recomputes unfinished questions from the result file and runs
    only those; stops when all are complete or --max-rounds is reached. Returns whether all
    questions are complete (used by main to set the exit code).
    """
    prompts = build_prompts()
    parsers = build_parsers()
    llm = make_llm(args)

    # ---------- Resume from checkpoint ----------
    # --overwrite clears output files and reruns everything; otherwise continue from existing results.
    # Unfinished questions are recomputed from the result file each round, so failed questions enter the next round automatically.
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
          f"up to 3 calls per question (single candidates auto-selected); max rounds {args.max_rounds or 'unlimited'}")
    print(f"Output: {out_path}")

    # Export the triple index alongside the run so T ids can later be mapped back to concrete relations/indicators.
    # Every result row in the same run carries the index fingerprint for checking numbering across models.
    index_path = out_path.parent / "triple_index.json"
    fingerprint = write_triple_index(kg, index_path)
    print(f"Triple index: {index_path} (fingerprint {fingerprint[:8]})")

    # When thinking is off by default, run a preflight first: some models only support thinking enabled and return
    # HTTP 400 when disabled. Catching this early avoids wasting a whole round on meaningless retries.
    if not args.thinking and any(
        it["id"] not in read_done_ids(out_path) for it in items
    ):
        preflight_thinking(args)

    lock = threading.Lock()
    total_items = len(items)

    # Cross-round cumulative statistics (successful questions only)
    stage_stats = {
        s: {"elapsed_ms": 0, "prompt_tokens": 0, "completion_tokens": 0, "n": 0}
        for s in ("stage1", "stage2", "stage3")
    }
    node_counts: list[int] = []
    triple_counts: list[int] = []
    indicator_counts: list[int] = []
    auto_counts = {"stage1": 0, "stage2": 0, "stage3": 0}
    fallback_counts = {"stage1": 0, "stage2": 0, "stage3": 0}
    fallback_reason_counts = {"empty_selection": 0, "invalid_ids": 0}
    failed_total = 0
    round_no = 0
    interrupted = False

    try:
    # ---------- Outer automatic retry loop ----------
    # Each round recomputes unfinished questions from the result file, so failures from the previous round re-enter.
    # Exit when all complete or --max-rounds is reached (0 means unlimited rounds).
        while True:
            done_ids = read_done_ids(out_path)
            pending = [it for it in items if it["id"] not in done_ids]
            if not pending:
                break
            if args.max_rounds and round_no >= args.max_rounds:
                break

            round_no += 1
            round_done = 0
            round_failed = 0
            print(
                f"\n---- Round {round_no}: pending {len(pending)} questions, "
                f"completed {len(done_ids)}/{total_items} ----",
                flush=True,
            )

            def handle(item: dict, round_no: int = round_no) -> None:
                nonlocal round_done, round_failed
                try:
                    record = annotate_one(item, kg, llm, prompts, parsers, args)
                except Exception as exc:  # noqa: BLE001
                    print(f"[error] round {round_no} {item['id']}: {exc}",
                          file=sys.stderr, flush=True)
                    with lock:
                        round_failed += 1
                        with error_path.open("a", encoding="utf-8") as f:
                            f.write(
                                json.dumps(
                                    {
                                        "id": item["id"],
                                        "round": round_no,
                                        "error": str(exc),
                                        "traceback": traceback.format_exc(),
                                        "at": datetime.now(timezone.utc).isoformat(),
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                    return

                record["triple_index_fingerprint"] = fingerprint
                write_line(out_path, record, lock)
                with lock:
                    round_done += 1
                    for s in stage_stats:
                        meta = record[s]
                        usage = meta.get("token_usage") or {}
                        stage_stats[s]["elapsed_ms"] += int(meta.get("elapsed_ms") or 0)
                        stage_stats[s]["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                        stage_stats[s]["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                        stage_stats[s]["n"] += 1
                    node_counts.append(len(record["stage1"]["selected_nodes"]))
                    triple_counts.append(len(record["stage2"]["selected_triples"]))
                    indicator_counts.append(len(record["stage3"]["selected_indicators"]))
                    for s in auto_counts:
                        if record[s].get("auto_selected"):
                            auto_counts[s] += 1
                        if record[s].get("random_fallback"):
                            fallback_counts[s] += 1
                            reason = record[s].get("fallback_reason")
                            if reason in fallback_reason_counts:
                                fallback_reason_counts[reason] += 1

                    finished = round_done + round_failed
                    if (
                        finished == 1
                        or finished % max(1, len(pending) // 10) == 0
                        or finished == len(pending)
                    ):
                        print(
                            f"[round {round_no} {finished}/{len(pending)}] {item['id']} "
                            f"nodes {len(record['stage1']['selected_nodes'])} / "
                            f"relations {len(record['stage2']['selected_triples'])} / "
                            f"indicators {len(record['stage3']['selected_indicators'])} "
                            f"elapsed {record['total']['elapsed_ms']}ms",
                            flush=True,
                        )

            if args.workers <= 1:
                for item in pending:
                    handle(item)
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futures = {pool.submit(handle, it): it for it in pending}
                    for future in as_completed(futures):
                        future.result()

            failed_total += round_failed
            done_now = len(read_done_ids(out_path))
            print(
                f"Round {round_no} finished: success {round_done}, failed {round_failed}, "
                f"completed {done_now}/{total_items}",
                flush=True,
            )
            if done_now >= total_items:
                break
            if args.max_rounds and round_no >= args.max_rounds:
                break

            # Unfinished questions remain: wait before the next round to leave headroom for rate limits.
            if args.round_sleep > 0:
                print(f"Starting round {round_no + 1} in {args.round_sleep:g}s...", flush=True)
                time.sleep(args.round_sleep)
    except KeyboardInterrupt:
        interrupted = True
        print(
            "\n[interrupted] Completed results are kept; rerun the same command to resume.",
            file=sys.stderr,
            flush=True,
        )

    # ---------- Summary ----------
    done_ids = read_done_ids(out_path)
    remaining = [it["id"] for it in items if it["id"] not in done_ids]
    print("\n================ Summary ================")
    print(f"Rounds: {round_no}; completed {len(done_ids)}/{total_items}; "
          f"total failures {failed_total}")
    for s, label in (("stage1", "Stage 1"), ("stage2", "Stage 2"), ("stage3", "Stage 3")):
        st = stage_stats[s]
        if not st["n"]:
            continue
        print(
            f"{label}: avg {st['elapsed_ms'] / st['n'] / 1000:.1f}s, "
            f"input {st['prompt_tokens'] / st['n']:.0f} tok, "
            f"output {st['completion_tokens'] / st['n']:.0f} tok"
        )
    if node_counts:
        print(
            f"Selection size: avg nodes {sum(node_counts) / len(node_counts):.1f}, "
            f"avg relations {sum(triple_counts) / len(triple_counts):.1f}, "
            f"avg indicators {sum(indicator_counts) / len(indicator_counts):.1f}"
        )
        if any(auto_counts.values()):
            print(
                "Rule-based auto-selection (single candidate, no model call): "
                f"stage 1 {auto_counts['stage1']}, "
                f"stage 2 {auto_counts['stage2']}, "
                f"stage 3 {auto_counts['stage3']}"
            )
        if any(fallback_counts.values()):
            print(
                "Random fallback (3 consecutive invalid selections): "
                f"stage 1 {fallback_counts['stage1']}, "
                f"stage 2 {fallback_counts['stage2']}, "
                f"stage 3 {fallback_counts['stage3']} "
                f"(empty list {fallback_reason_counts['empty_selection']}, "
                f"out-of-list IDs {fallback_reason_counts['invalid_ids']})"
            )
    if remaining:
        preview = ", ".join(remaining[:10])
        more = f" ... ({len(remaining)} total)" if len(remaining) > 10 else ""
        print(f"Still incomplete: {preview}{more}")
        print(f"Failure details: {error_path}")
    else:
        print("All questions completed.")
    print("=====================================")

    # Return whether everything is complete, so main can set the exit code (useful for external scripts).
    return not remaining and not interrupted


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Three-stage structured annotation evaluation: core concepts -> cognitive relations -> learning performance indicators."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR,
                        help="Question bank directory (default: dataset/)")
    parser.add_argument("--kg-dir", type=Path, default=DEFAULT_KG_DIR,
                        help="Knowledge graph directory (default: KG/)")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output JSONL; default: results_<model>_thinking-<on|off>.jsonl in the current directory")
    parser.add_argument("--id", action="append", dest="ids", help="Run only the specified question ID(s); repeatable")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N questions (for debugging)")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker threads (default 8)")
    parser.add_argument("--retries", type=int, default=3, help="Retry attempts per failed stage")
    parser.add_argument("--max-rounds", type=int, default=10,
                        help="Maximum number of automatic retry rounds; 0 means unlimited (default 10)")
    parser.add_argument("--round-sleep", type=float, default=30.0,
                        help="Seconds to wait between rounds (default 30)")
    parser.add_argument("--timeout", type=float, default=180.0, help="Request timeout in seconds")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default 0.0)")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable thinking mode (off by default; use --thinking to enable, --no-thinking to disable explicitly)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name under test (TBD)")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="API base URL (TBD)")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="API key (TBD)")
    parser.add_argument("--no-json-mode", action="store_true", help="Do not send response_format")
    parser.add_argument("--overwrite", action="store_true",
                        help="Clear the output file and rerun all questions")
    parser.add_argument("--dry-run", action="store_true", help="Only check graph retrieval and prompts; no API calls")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    args = parse_args(argv)
    kg = KnowledgeGraph(args.kg_dir)
    items = load_items(args.dataset_dir, args.ids, args.limit)
    if not items:
        print("No matching questions.", file=sys.stderr)
        return 1

    out_path = args.out or (
        TASK_DIR / results_filename(args.model, args.thinking)
    )

    if args.dry_run:
        run_dry(args, kg, items)
        return 0

    try:
        all_done = run_batch(args, kg, items, out_path)
    except RuntimeError as exc:
        # Config errors (e.g. model cannot disable thinking) get a clean message without a traceback.
        print(f"[config error] {exc}", file=sys.stderr)
        return 2
    return 0 if all_done else 2


if __name__ == "__main__":
    raise SystemExit(main())
