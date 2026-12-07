import pytest

from agentlab.core.config import Settings
from agentlab.eval import generate as generate_module
from agentlab.eval import storage
from agentlab.eval.generate import DashScopeJudge, EvalUnavailable, _parse_json_object


def _settings(**kwargs):
    return Settings(_env_file=None, model_provider="mock", **kwargs)


def test_parse_json_object_handles_fences():
    assert _parse_json_object('{"ok": true}') == {"ok": True}
    assert _parse_json_object('```json\n{"ok": true}\n```') == {"ok": True}
    with pytest.raises(EvalUnavailable):
        _parse_json_object("not json")


def test_judge_requires_real_provider_and_key():
    with pytest.raises(EvalUnavailable):
        DashScopeJudge(_settings(dashscope_api_key="x"))
    with pytest.raises(EvalUnavailable):
        DashScopeJudge(
            Settings(_env_file=None, model_provider="dashscope", dashscope_api_key="")
        )


def test_judge_parses_client_response():
    settings = Settings(
        _env_file=None,
        model_provider="dashscope",
        dashscope_api_key="key",
        dashscope_base_url="http://example.invalid",
    )

    class Message:
        content = '{"faithful": true}'

    class Choice:
        message = Message()

    class Response:
        choices = [Choice()]

    class Completions:
        def create(self, **kwargs):
            return Response()

    class Client:
        chat = type("Chat", (), {"completions": Completions()})()

    judge = DashScopeJudge(settings, client=Client())
    assert judge.judge("system", "user") == {"faithful": True}
    assert judge.generate("system", "user") == '{"faithful": true}'


def test_judge_wraps_request_errors():
    pytest.importorskip("evalseed")
    from evalseed.exceptions import JudgeError as EvalseedJudgeError

    settings = Settings(
        _env_file=None,
        model_provider="dashscope",
        dashscope_api_key="key",
        dashscope_base_url="http://example.invalid",
    )

    class Completions:
        def create(self, **kwargs):
            raise RuntimeError("upstream down")

    class Client:
        chat = type("Chat", (), {"completions": Completions()})()

    judge = DashScopeJudge(settings, client=Client())
    with pytest.raises(EvalseedJudgeError):
        judge.judge("system", "user")
    with pytest.raises(EvalseedJudgeError):
        judge.generate("system", "user")


def test_pages_dir_rejects_missing_doc(tmp_path):
    settings = Settings(_env_file=None, eval_dir=str(tmp_path / "eval"))
    storage.ensure_layout(settings)
    with pytest.raises(ValueError, match="没有分页数据"):
        generate_module._pages_dir(settings, ["nope"])
