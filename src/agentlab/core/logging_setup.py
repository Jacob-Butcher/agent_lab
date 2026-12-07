"""日志初始化：把 ``LOG_LEVEL`` 设置应用到应用日志。"""

import logging

from agentlab.core.config import Settings

_VALID_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def configure_logging(settings: Settings) -> None:
    """应用 ``LOG_LEVEL``；非法值降级为 INFO 并记录警告。

    保留已有 handler（如 Uvicorn 的配置）；仅当 root 尚无 handler 时
    由 ``basicConfig`` 补一个，保证 INFO 级应用日志可见。
    """
    level_name = settings.log_level.strip().upper()
    if level_name not in _VALID_LEVELS:
        logging.getLogger(__name__).warning(
            "invalid LOG_LEVEL %r, falling back to INFO", settings.log_level
        )
        level_name = "INFO"
    level = getattr(logging, level_name)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # 应用 logger 独立设置级别，不受 root / Uvicorn handler 过滤影响。
    logging.getLogger("agentlab").setLevel(level)
