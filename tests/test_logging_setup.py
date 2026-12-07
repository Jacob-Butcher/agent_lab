"""LOG_LEVEL 接线：日志级别应用、非法值降级与入口装配。"""

import logging

import pytest

import agentlab.app.main as main_module
import agentlab.app.mcp_server as mcp_module
from agentlab.core.config import Settings
from agentlab.core.logging_setup import configure_logging


def _settings(**kwargs) -> Settings:
    return Settings(_env_file=None, model_provider="mock", **kwargs)


@pytest.fixture(autouse=True)
def _restore_log_levels():
    root = logging.getLogger()
    app = logging.getLogger("agentlab")
    saved = (root.level, app.level)
    yield
    root.setLevel(saved[0])
    app.setLevel(saved[1])


def test_configure_logging_applies_level():
    configure_logging(_settings(log_level="debug"))
    assert logging.getLogger("agentlab").level == logging.DEBUG


def test_configure_logging_invalid_falls_back(caplog):
    with caplog.at_level(logging.WARNING):
        configure_logging(_settings(log_level="LOUD"))
    assert logging.getLogger("agentlab").level == logging.INFO
    assert "invalid LOG_LEVEL" in caplog.text


def test_app_entrypoints_configure_logging(monkeypatch):
    calls: list[Settings] = []
    monkeypatch.setattr(main_module, "configure_logging", calls.append)
    monkeypatch.setattr(mcp_module, "configure_logging", calls.append)
    settings = _settings(log_level="WARNING")

    main_module.create_app(settings=settings)
    mcp_module.create_mcp_app(settings=settings)

    assert calls == [settings, settings]
