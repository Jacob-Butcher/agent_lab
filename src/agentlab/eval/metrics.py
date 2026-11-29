"""检索评测指标：解析标题页码、判断相关性，并计算 recall / MRR / nDCG。"""

import math
import re
from typing import Any

from agentlab.models import Retrieved

PAGE_RE = re.compile(r"(?:第\s*(\d+)\s*页|幻灯片\s*(\d+))")
NEGATIVE_TYPES = {"negative", "distractor"}


def page_from_heading(heading: str) -> int | None:
    match = PAGE_RE.search(heading or "")
    if not match:
        return None
    return int(match.group(1) or match.group(2))


def is_relevant(row: Retrieved, relevant: list[dict]) -> bool:
    page = page_from_heading(row.heading)
    for entry in relevant:
        if entry.get("doc_id") != row.doc_id:
            continue
        expected = entry.get("page")
        # page=0 是通配：不区分页码（如整篇文档题），任意页命中都算相关。
        if expected == 0 or page == expected:
            return True
    return False


def recall_at(hits: list[bool], k: int) -> float:
    return 1.0 if any(hits[:k]) else 0.0


def mrr_at(hits: list[bool], k: int) -> float:
    for index, hit in enumerate(hits[:k]):
        if hit:
            return 1.0 / (index + 1)
    return 0.0


def ndcg_at(hits: list[bool], k: int, ideal_count: int | None = None) -> float:
    window = hits[:k]
    dcg = sum(
        1.0 / math.log2(index + 2)
        for index, hit in enumerate(window)
        if hit
    )
    relevant_count = min(
        k, max(1, ideal_count or 1, sum(1 for hit in window if hit))
    )
    ideal = sum(1.0 / math.log2(index + 2) for index in range(relevant_count))
    return min(1.0, dcg / ideal) if ideal else 0.0


def finite(value: Any) -> float | None:
    """把任意值转为有限浮点数；转换失败或非有限值时返回 None。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def mean(values: list[float]) -> float | None:
    """求平均值并保留 4 位小数，忽略 None 与 NaN；无有效值时返回 None。"""
    kept = [value for value in values if value is not None and not math.isnan(value)]
    return round(sum(kept) / len(kept), 4) if kept else None
