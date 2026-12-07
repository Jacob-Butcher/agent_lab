"""候选题目生成：调用 evalseed 流水线从分页文档生成问答对，并适配存储结构。"""

import asyncio
import importlib.util
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from agentlab.core.config import Settings
from agentlab.eval import storage

JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
ALLOWED_TYPES = {"single_hop", "multi_hop", "distractor"}


class EvalUnavailable(RuntimeError):
    """评测依赖缺失或模型调用不可用。"""
    pass


def evalseed_available() -> bool:
    """检查 evalseed 是否已安装。"""
    return importlib.util.find_spec("evalseed") is not None


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    match = JSON_FENCE.search(text)
    if match:
        text = match.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise EvalUnavailable(f"模型未返回 JSON：{content[:200]}") from exc
    if not isinstance(parsed, dict):
        raise EvalUnavailable("模型返回的 JSON 不是对象")
    return parsed


class DashScopeJudge:
    """基于 DashScope OpenAI 兼容接口实现的 evalseed Judge 协议。"""

    def __init__(self, settings: Settings, client=None) -> None:
        if settings.is_mock or not settings.dashscope_api_key:
            raise EvalUnavailable("需要真实的 DashScope Key（非 mock 模式）")
        if client is not None:
            self._client = client
        else:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=settings.dashscope_api_key,
                base_url=settings.dashscope_base_url,
                timeout=60,
                max_retries=1,
            )
        self.model = settings.chat_model

    @staticmethod
    def _wrap_error(exc: Exception) -> Exception:
        from evalseed.exceptions import JudgeAuthError, JudgeError
        from openai import AuthenticationError, PermissionDeniedError

        if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
            return JudgeAuthError(f"DashScope 认证失败：{exc}")
        return JudgeError(f"DashScope 请求失败：{exc}")

    def _request(self, messages: list[dict], json_mode: bool):
        kwargs = {
            "model": self.model,
            "temperature": 0,
            "messages": messages,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return self._client.chat.completions.create(**kwargs)

    def judge(self, system: str, user: str) -> dict[str, Any]:
        """以 JSON 模式请求评委打分；不支持时回退到普通模式。"""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            response = self._request(messages, json_mode=True)
        except Exception as exc:
            from openai import BadRequestError, UnprocessableEntityError

            detail = str(exc).lower()
            can_retry = isinstance(exc, (BadRequestError, UnprocessableEntityError)) and (
                "response_format" in detail or "json_object" in detail
            )
            if not can_retry:
                raise self._wrap_error(exc) from exc
            try:
                response = self._request(messages, json_mode=False)
            except Exception as retry_exc:
                raise self._wrap_error(retry_exc) from retry_exc
        content = response.choices[0].message.content or "{}"
        try:
            return _parse_json_object(content)
        except EvalUnavailable as exc:
            from evalseed.exceptions import JudgeError

            raise JudgeError(str(exc)) from exc

    def generate(self, system: str, user: str) -> str:
        """请求纯文本生成（供 evalseed 使用）。"""
        try:
            response = self._request(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                json_mode=False,
            )
        except Exception as exc:
            raise self._wrap_error(exc) from exc
        return response.choices[0].message.content or ""


def _pages_dir(settings: Settings, docs: list[str] | None) -> tuple[Path, Any]:
    layout = storage.ensure_layout(settings)
    if not docs:
        return layout["pages"], None
    temp = tempfile.TemporaryDirectory()
    target = Path(temp.name)
    for doc_id in docs:
        storage.safe_name(doc_id)
        pages = list(layout["pages"].glob(f"{doc_id}__page-*.md"))
        if not pages:
            temp.cleanup()
            raise ValueError(f"文档没有分页数据：{doc_id}")
        for page in pages:
            shutil.copy2(page, target / page.name)
    return target, temp


async def generate_candidates(
    settings: Settings,
    n_pairs: int,
    types: list[str],
    docs: list[str] | None,
    job,
) -> dict[str, Any]:
    """生成候选题目；失败时抛 EvalUnavailable/ValueError，并清理临时目录。"""
    if not evalseed_available():
        raise EvalUnavailable("评测依赖未安装，请运行 uv sync --group eval")
    invalid = set(types) - ALLOWED_TYPES
    if not types or invalid:
        raise ValueError(f"题型不合法：{sorted(invalid)}")
    if not 5 <= n_pairs <= settings.eval_max_generate_pairs:
        raise ValueError(
            f"n_pairs 必须在 5..{settings.eval_max_generate_pairs} 之间"
        )
    temp = None
    try:
        pages_dir, temp = _pages_dir(settings, docs)
        if not any(pages_dir.glob("*.md")):
            raise ValueError("没有可用的分页文档，请先拉取知识库文档")
        judge = DashScopeJudge(settings)
        if job is not None:
            job.message = "调用 evalseed 生成候选题（可能需要几分钟）"

        def _run():
            from evalseed import Pipeline

            pipeline = Pipeline(
                judge=judge,
                n_pairs=n_pairs,
                types=types,
                seed=42,
                verbose=False,
            )
            return pipeline.generate_from_corpus(pages_dir)

        dataset = await asyncio.to_thread(_run)
        stats = dataset.stats()
        candidates = [
            storage.candidate_from_pair(pair.model_dump(mode="json"), index)
            for index, pair in enumerate(dataset.passed, 1)
        ]
        if job is not None:
            job.message = f"生成完成：{len(candidates)} 条候选"
        return {"candidates": candidates, "stats": stats}
    finally:
        if temp is not None:
            temp.cleanup()
