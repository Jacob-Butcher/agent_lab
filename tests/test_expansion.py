from agentlab.rag.expansion import LlmQueryExpander, build_expander


class FakeChat:
    def __init__(self, text: str | Exception) -> None:
        self.text = text

    async def ainvoke(self, messages):
        if isinstance(self.text, Exception):
            raise self.text

        class Reply:
            content = self.text

        return Reply()


async def test_expand_includes_original_and_dedupes():
    chat = FakeChat("ThreadLocal 内存泄漏\n- Spring 事务传播\n1. threadlocal 内存泄漏\n\n")
    expander = LlmQueryExpander(chat, count=2)
    assert await expander.expand("ThreadLocal 泄漏") == [
        "ThreadLocal 泄漏",
        "ThreadLocal 内存泄漏",
        "Spring 事务传播",
    ]


async def test_expand_limits_count_and_filters_long_lines():
    chat = FakeChat("一\n二\n三\n" + "x" * 300)
    expander = LlmQueryExpander(chat, count=1)
    assert await expander.expand("问题") == ["问题", "一"]


async def test_expand_failure_keeps_original_query():
    expander = LlmQueryExpander(FakeChat(RuntimeError("boom")), count=2)
    assert await expander.expand("问题") == ["问题"]


async def test_build_expander_disabled_in_mock():
    from agentlab.core.config import Settings

    settings = Settings(_env_file=None, model_provider="mock")
    assert build_expander(settings, FakeChat("x")) is None
    settings = Settings(
        _env_file=None,
        model_provider="dashscope",
        dashscope_api_key="k",
        query_expansion_enabled=False,
    )
    assert build_expander(settings, FakeChat("x")) is None
