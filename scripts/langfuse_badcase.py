"""Langfuse 坏例库操作：导入本地评测集，以及把人工确认的 trace 提升为坏例。

用法示例：

    uv run python scripts/langfuse_badcase.py import-sets
    uv run python scripts/langfuse_badcase.py import-sets --set smoke --dataset agentlab-badcases
    uv run python scripts/langfuse_badcase.py promote-trace \\
        --trace-id 9f8c... --question "用户问题" --expected-answer "人工确认的答案" \\
        --relevant gc-tuning:3 --category retrieval_miss --severity P1
"""

from __future__ import annotations

import argparse
import json
import sys

from agentlab.core.config import Settings
from agentlab.eval.langfuse_loop import (
    DEFAULT_DATASET,
    build_client,
    import_eval_sets,
    promote_trace,
)


def _parse_relevant(raw: str) -> dict[str, object]:
    doc_id, sep, page = raw.rpartition(":")
    if not sep or not doc_id:
        raise argparse.ArgumentTypeError("格式应为 doc_id:page，例如 gc-tuning:3")
    try:
        number = int(page)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"页码必须是整数：{raw}") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("页码必须是非负整数")
    return {"doc_id": doc_id, "page": number}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agent Lab Langfuse 坏例库工具")
    sub = parser.add_subparsers(dest="command", required=True)

    import_parser = sub.add_parser("import-sets", help="把 data/eval/sets/*.json 导入 Dataset")
    import_parser.add_argument("--dataset", default=DEFAULT_DATASET)
    import_parser.add_argument(
        "--set", dest="sets", action="append", default=None, help="指定评测集名，可重复；默认全部"
    )
    import_parser.add_argument("--eval-dir", default=None, help="覆盖 EVAL_DIR")

    promote_parser = sub.add_parser("promote-trace", help="把一条 trace 提升为坏例 dataset item")
    promote_parser.add_argument("--dataset", default=DEFAULT_DATASET)
    promote_parser.add_argument("--trace-id", required=True)
    promote_parser.add_argument("--question", required=True)
    promote_parser.add_argument("--expected-answer", required=True)
    promote_parser.add_argument(
        "--relevant",
        action="append",
        type=_parse_relevant,
        default=[],
        help="相关页，可重复，格式 doc_id:page（page=0 表示整篇）",
    )
    promote_parser.add_argument("--category", default=None, help="failure_category")
    promote_parser.add_argument("--severity", default=None, help="P0/P1/P2")
    promote_parser.add_argument("--comment", default=None)
    promote_parser.add_argument("--observation-id", default=None)
    promote_parser.add_argument("--id", dest="item_id", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = Settings()
    if getattr(args, "eval_dir", None):
        settings = settings.model_copy(update={"eval_dir": args.eval_dir})
    try:
        client = build_client(settings)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    try:
        if args.command == "import-sets":
            result = import_eval_sets(
                client, settings, dataset=args.dataset, set_names=args.sets
            )
        else:
            result = promote_trace(
                client,
                dataset=args.dataset,
                trace_id=args.trace_id,
                question=args.question,
                expected_answer=args.expected_answer,
                relevant=args.relevant,
                failure_category=args.category,
                severity=args.severity,
                comment=args.comment,
                observation_id=args.observation_id,
                item_id=args.item_id,
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        client.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
