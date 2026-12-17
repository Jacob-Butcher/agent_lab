"""运行 Langfuse 坏例回归实验。

用法示例：

    uv run python scripts/run_langfuse_experiment.py
    uv run python scripts/run_langfuse_experiment.py --judge --expand-neighbors --top-k 5
    uv run python scripts/run_langfuse_experiment.py --run-name release-2026-12-17
"""

from __future__ import annotations

import argparse
import json
import sys

from agentlab.core.config import Settings
from agentlab.eval.langfuse_loop import (
    DEFAULT_DATASET,
    build_client,
    run_dataset_experiment,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行 Langfuse Dataset 离线回归实验")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--run-name", default=None, help="实验 run 名称；默认 local-时间戳")
    parser.add_argument("--top-k", type=int, default=None, help="覆盖检索 top_k（1-20）")
    parser.add_argument("--threshold", type=float, default=None, help="覆盖相似度阈值（0-1）")
    parser.add_argument("--expand-neighbors", action="store_true", help="开启邻页扩展")
    parser.add_argument("--judge", action="store_true", help="开启回答质量评审（RAGAS/fallback）")
    parser.add_argument("--max-concurrency", type=int, default=2)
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
        result = run_dataset_experiment(
            client,
            settings,
            dataset=args.dataset,
            run_name=args.run_name,
            top_k=args.top_k,
            threshold=args.threshold,
            expand_neighbors=args.expand_neighbors,
            judge=args.judge,
            max_concurrency=max(1, args.max_concurrency),
        )
        summary = {
            "name": result.name,
            "run_name": result.run_name,
            "experiment_id": result.experiment_id,
            "experiment_url": result.experiment_url,
            "items": len(result.item_results),
            "run_evaluations": [
                {"name": ev.name, "value": ev.value} for ev in result.run_evaluations
            ],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        client.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
