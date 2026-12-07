"""评测数据存储：以 JSON 文件维护源文档、分页、候选、评测集与报告。"""

import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentlab.core.config import Settings

PAGE_HEADING = re.compile(
    r"^##\s*(?:第\s*(\d+)\s*页|幻灯片\s*(\d+))\s*$", re.MULTILINE
)
SOURCE_NAME = re.compile(r"^(?P<doc_id>.+)__page-(?P<page>\d+)\.md$")
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
QUESTION_TYPES = {"factual", "semantic", "negative", "distractor"}


class EvalStorageError(ValueError):
    """评测存储错误：参数或文件不合法。"""
    pass


def _root(settings: Settings) -> Path:
    return Path(settings.eval_dir)


def ensure_layout(settings: Settings) -> dict[str, Path]:
    """确保评测目录结构存在并返回各子目录路径。"""
    root = _root(settings)
    dirs = {
        name: root / name
        for name in ("source", "pages", "candidates", "sets", "reports")
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 先写同目录临时文件再 os.replace 原子替换，避免并发读取到半截 JSON。
    fd, tmp = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def safe_name(name: str) -> str:
    """校验名称仅含安全字符，避免路径穿越。"""
    if not NAME_PATTERN.fullmatch(name):
        raise EvalStorageError("名称只能包含小写字母、数字、点、下划线、短横线，且不超过 64 字符")
    return name


def split_pages(body: str) -> list[tuple[int, str]]:
    """按「第 N 页 / 幻灯片 N」标题切分正文，返回 (页码, 内容) 列表。"""
    matches = list(PAGE_HEADING.finditer(body))
    if not matches:
        text = body.strip()
        return [(0, text)] if text else []
    pages: list[tuple[int, str]] = []
    seen: set[int] = set()
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        content = body[start:end].strip()
        number = int(match.group(1) or match.group(2))
        # 页码重复会让分页文件互相覆盖，直接报错比静默丢页更安全。
        if number in seen:
            raise EvalStorageError(f"页码重复：{number}")
        seen.add(number)
        if content:
            pages.append((number, content))
    return pages


def write_source_documents(
    settings: Settings, docs: list[dict], replace_all: bool = True
) -> list[dict]:
    """写入评测源文档与分页文件，返回清单。"""
    dirs = ensure_layout(settings)
    prepared: list[tuple[str, str, str, list[tuple[int, str]]]] = []
    for doc in docs:
        doc_id = safe_name(str(doc["doc_id"]))
        title = str(doc.get("title") or doc_id)
        body = str(doc.get("body") or "")
        prepared.append((doc_id, title, body, split_pages(body)))

    if replace_all:
        for path in dirs["source"].glob("*.md"):
            path.unlink()
        for path in dirs["pages"].glob("*.md"):
            path.unlink()

    manifest: list[dict] = []
    for doc_id, title, body, pages in prepared:
        for stale in dirs["pages"].glob(f"{doc_id}__page-*.md"):
            stale.unlink()
        (dirs["source"] / f"{doc_id}.md").write_text(body, encoding="utf-8")
        for page, content in pages:
            target = dirs["pages"] / f"{doc_id}__page-{page:03d}.md"
            target.write_text(f"# {title}\n\n{content}\n", encoding="utf-8")
        manifest.append({"doc_id": doc_id, "title": title, "pages": len(pages)})
    return manifest


def list_source_docs(settings: Settings) -> list[dict]:
    """列出已拉取的源文档及其分页数。"""
    dirs = ensure_layout(settings)
    docs: list[dict] = []
    for source in sorted(dirs["source"].glob("*.md")):
        pages = len(list(dirs["pages"].glob(f"{source.stem}__page-*.md")))
        docs.append({"doc_id": source.stem, "pages": pages})
    return docs


def candidate_from_pair(pair: dict, index: int) -> dict:
    """把 evalseed 生成的问答对转换为候选题目结构。"""
    source = Path(str(pair.get("source") or "")).name
    match = SOURCE_NAME.match(source)
    if not match:
        raise EvalStorageError(f"无法从 source 解析文档/页码：{source}")
    doc_id = match.group("doc_id")
    page = int(match.group("page"))
    qa_type = str(pair.get("qa_type") or "single_hop")
    type_map = {
        "single_hop": "factual",
        "multi_hop": "semantic",
        "distractor": "distractor",
        "negative": "negative",
    }
    if qa_type not in type_map:
        raise EvalStorageError(f"未知 qa_type：{qa_type}")
    qtype = type_map[qa_type]
    relevant = (
        [] if qtype in {"distractor", "negative"} else [{"doc_id": doc_id, "page": page}]
    )
    return {
        "id": f"c{index:03d}",
        "question": str(pair.get("question") or "").strip(),
        "answer": str(pair.get("answer") or "").strip(),
        "qa_type": qa_type,
        "type": qtype,
        "difficulty": pair.get("difficulty"),
        "source": source,
        "doc_id": doc_id,
        "page": page,
        "context_preview": str(pair.get("context") or "")[:300],
        "relevant": relevant,
        "filter_results": pair.get("filter_results") or [],
    }


def save_candidates(settings: Settings, job_id: str, candidates: list[dict]) -> None:
    """按任务 id 保存候选题目。"""
    _write_json(ensure_layout(settings)["candidates"] / f"{safe_name(job_id)}.json", candidates)


def load_candidates(settings: Settings, job_id: str) -> list[dict]:
    """按任务 id 读取候选题目。"""
    path = _root(settings) / "candidates" / f"{safe_name(job_id)}.json"
    if not path.is_file():
        raise EvalStorageError("候选不存在")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_questions(questions: list[dict], max_questions: int) -> list[dict]:
    """校验并规范化评测集题目，拒绝重复 id 与非法字段。"""
    if not isinstance(questions, list) or not questions:
        raise EvalStorageError("评测集至少需要 1 条问题")
    if len(questions) > max_questions:
        raise EvalStorageError(f"评测集最多 {max_questions} 条问题")
    seen: set[str] = set()
    cleaned: list[dict] = []
    for item in questions:
        if not isinstance(item, dict):
            raise EvalStorageError("问题必须是对象")
        qid = str(item.get("id") or "").strip()
        if not qid or qid in seen:
            raise EvalStorageError("问题 id 缺失或重复")
        seen.add(qid)
        question = str(item.get("question") or "").strip()
        qtype = str(item.get("type") or "")
        reference = str(item.get("reference_answer") or "").strip()
        if not question or not reference:
            raise EvalStorageError("问题或参考答案为空")
        if qtype not in QUESTION_TYPES:
            raise EvalStorageError(f"未知题型：{qtype}")
        relevant = item.get("relevant")
        if not isinstance(relevant, list):
            raise EvalStorageError("relevant 必须是数组")
        clean_relevant: list[dict] = []
        for entry in relevant:
            if not isinstance(entry, dict):
                raise EvalStorageError("relevant 项必须是对象")
            doc_id = str(entry.get("doc_id") or "")
            page = entry.get("page")
            if not NAME_PATTERN.fullmatch(doc_id):
                raise EvalStorageError("relevant.doc_id 不合法")
            if not isinstance(page, int) or page < 0:
                raise EvalStorageError("relevant.page 必须是非负整数")
            clean_relevant.append({"doc_id": doc_id, "page": page})
        cleaned.append(
            {
                "id": qid,
                "question": question,
                "type": qtype,
                "relevant": clean_relevant,
                "reference_answer": reference,
                "notes": str(item.get("notes") or ""),
            }
        )
    return cleaned


def save_set(settings: Settings, name: str, questions: list[dict]) -> dict:
    """校验后保存命名评测集；覆盖已有集合时保留原创建时间。"""
    safe_name(name)
    cleaned = validate_questions(questions, settings.eval_max_questions)
    path = ensure_layout(settings)["sets"] / f"{name}.json"
    created_at = datetime.now(UTC).isoformat()
    if path.is_file():
        # 编辑既有集合属于更新而非重建，保留原 created_at，避免创建时间被覆盖。
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                created_at = str(existing.get("created_at") or created_at)
        except (OSError, ValueError):
            pass
    payload = {
        "name": name,
        "created_at": created_at,
        "questions": cleaned,
    }
    _write_json(path, payload)
    return payload


def load_set(settings: Settings, name: str) -> dict:
    """读取命名评测集。"""
    path = _root(settings) / "sets" / f"{safe_name(name)}.json"
    if not path.is_file():
        raise EvalStorageError("评测集不存在")
    return json.loads(path.read_text(encoding="utf-8"))


def list_sets(settings: Settings) -> list[dict]:
    """列出全部评测集及其题量。"""
    dirs = ensure_layout(settings)
    items = []
    for path in sorted(dirs["sets"].glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        items.append(
            {
                "name": data.get("name", path.stem),
                "count": len(data.get("questions", [])),
                "created_at": data.get("created_at"),
            }
        )
    return items


def delete_set(settings: Settings, name: str) -> None:
    """删除命名评测集。"""
    path = _root(settings) / "sets" / f"{safe_name(name)}.json"
    if not path.is_file():
        raise EvalStorageError("评测集不存在")
    path.unlink()


def save_report(settings: Settings, job_id: str, report: dict) -> None:
    """按任务 id 保存评测报告。"""
    _write_json(ensure_layout(settings)["reports"] / f"{safe_name(job_id)}.json", report)


def load_report(settings: Settings, name: str) -> dict:
    """读取命名报告。"""
    path = _root(settings) / "reports" / f"{safe_name(name)}.json"
    if not path.is_file():
        raise EvalStorageError("报告不存在")
    return json.loads(path.read_text(encoding="utf-8"))


def list_reports(settings: Settings) -> list[dict]:
    """列出报告摘要，按创建时间倒序。"""
    dirs = ensure_layout(settings)
    items: list[dict] = []
    for path in dirs["reports"].glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        items.append(
            {
                "name": path.stem,
                "created_at": data.get("created_at"),
                "summary": data.get("aggregate")
                or {"retrieval": data.get("retrieval"), "answer": data.get("answer")},
            }
        )
    items.sort(key=lambda item: item.get("created_at") or "", reverse=True)
    return items
