"""把带负向 score 的 trace 批量加入 Langfuse 标注队列（如 badcase-triage）。

默认筛选条件（最近 24 小时，最多 50 条）：
    user_feedback=0, answer_empty=1, retrieval_empty=1, error=1, tool_error=1, cancelled=1

用法示例：
    uv run python scripts/langfuse_queue_triage.py --dry-run
    uv run python scripts/langfuse_queue_triage.py --hours 72 --limit 100
    uv run python scripts/langfuse_queue_triage.py --score user_feedback=0 --score error=1
"""

from __future__ import annotations

import argparse
import json
import sys

from agentlab.core.config import Settings
from agentlab.eval.langfuse_loop import build_client, enqueue_triage_traces


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="把负向 score 的 trace 加入 Langfuse 标注队列")
    parser.add_argument("--queue", default="badcase-triage")
    parser.add_argument(
        "--score",
        dest="scores",
        action="append",
        default=None,
        help="分数筛选条件 name=value，可重复；不传时使用默认负向信号集合",
    )
    parser.add_argument("--hours", type=float, default=24.0, help="回看小时数，默认 24")
    parser.add_argument("--limit", type=int, default=50, help="最多入队 trace 数，默认 50")
    parser.add_argument("--environment", default=None, help="可选环境过滤，如 production")
    parser.add_argument("--dry-run", action="store_true", help="只列出将入队的 trace，不写入")
    parser.add_argument("--delay", type=float, default=0.2, help="逐条入队间隔秒数，默认 0.2")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = Settings()
    try:
        client = build_client(settings)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    try:
        result = enqueue_triage_traces(
            client,
            queue_name=args.queue,
            conditions=args.scores,
            hours=args.hours,
            limit=args.limit,
            environment=args.environment,
            dry_run=args.dry_run,
            delay_seconds=max(0.0, args.delay),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    finally:
        client.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
