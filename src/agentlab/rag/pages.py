"""页码标题解析：从「第 N 页 / 幻灯片 N」等 Markdown 标题中提取页码。"""

import re

PAGE_RE = re.compile(r"(?:第\s*(\d+)\s*页|幻灯片\s*(\d+))")


def page_from_heading(heading: str) -> int | None:
    """从标题中提取页码/幻灯片号；找不到返回 None。"""
    match = PAGE_RE.search(heading or "")
    if not match:
        return None
    return int(match.group(1) or match.group(2))
