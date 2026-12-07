"""评测打分：优先使用 RAGAS 指标，失败时回退到内置 LLM 评委。

RAGAS 及其依赖较重且在部分环境下不可用，因此所有 ragas 相关导入都延迟到
实际打分时才执行；一旦失败就回退到内置的简单 JSON 评分，保证评测不中断。
"""

import logging
import warnings
from typing import Any

from agentlab.core.config import Settings
from agentlab.eval.answers import message_text
from agentlab.eval.metrics import finite
from agentlab.observability import observation, trace_attributes

logger = logging.getLogger(__name__)


async def fallback_judge(settings: Settings, samples: list[dict]) -> list[dict]:
    from langchain_core.messages import HumanMessage

    from agentlab.core.llm import build_chat_model
    from agentlab.eval.generate import _parse_json_object

    def _clamp(value: Any) -> float:
        number = finite(value)
        if number is None:
            return 0.0
        return max(0.0, min(1.0, number))

    chat = build_chat_model(settings)
    scores = []
    for sample in samples:
        prompt = (
            "请按 JSON 返回 0 到 1 的评分："
            '{"correctness":0-1,"faithfulness":0-1,"reason":"..."}。\n'
            f"问题：{sample['question']}\n参考答案：{sample['reference']}\n"
            f"模型回答：{sample['answer']}\n参考资料：{sample['contexts']}"
        )
        with (
            trace_attributes(trace_name="eval-judge", tags=["eval"]),
            observation(
                "eval-judge",
                model=getattr(chat, "model_name", None),
                input=prompt,
            ) as span,
        ):
            result = await chat.ainvoke([HumanMessage(content=prompt)])
            raw = message_text(result.content)
            if span is not None:
                span.update(output=raw)
        try:
            data = _parse_json_object(raw)
            scores.append(
                {
                    "correctness": _clamp(data.get("correctness", 0)),
                    "faithfulness": _clamp(data.get("faithfulness", 0)),
                }
            )
        except Exception:
            logger.warning("fallback judge parse failed")
            scores.append({"correctness": 0.0, "faithfulness": 0.0})
    return scores


async def ragas_scores(settings: Settings, samples: list[dict]) -> list[dict]:
    # ragas 延迟导入：它依赖较重且可能缺失，导入失败由 judge_samples 捕获并回退。
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas import EvaluationDataset, SingleTurnSample, aevaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )

        from agentlab.core.llm import build_chat_model, build_embeddings

        dataset = EvaluationDataset(
            samples=[
                SingleTurnSample(
                    user_input=sample["question"],
                    response=sample["answer"],
                    retrieved_contexts=sample["contexts"],
                    reference=sample["reference"],
                )
                for sample in samples
            ]
        )
        metrics = [
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ]
        llm = LangchainLLMWrapper(build_chat_model(settings))
        embeddings = LangchainEmbeddingsWrapper(build_embeddings(settings))
    with (
        trace_attributes(trace_name="eval-judge", tags=["eval"]),
        observation(
            "eval-judge-ragas",
            as_type="span",
            input={
                "samples": len(samples),
                "metrics": [type(metric).__name__ for metric in metrics],
            },
        ) as span,
    ):
        result = await aevaluate(
            dataset=dataset,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
            raise_exceptions=False,
            show_progress=False,
        )
        if span is not None:
            span.update(output=list(result.scores))
    return list(result.scores)


async def judge_samples(
    settings: Settings,
    samples: list[dict],
    judge_fn=None,
) -> tuple[list[dict], str]:
    if judge_fn is not None:
        return await judge_fn(samples)
    try:
        return await ragas_scores(settings, samples), "ragas"
    except Exception:
        logger.warning("RAGAS unavailable, using fallback judge", exc_info=True)
        return await fallback_judge(settings, samples), "fallback"
