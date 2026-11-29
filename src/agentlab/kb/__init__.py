"""知识库管理包：对外暴露门面 KBManager、错误类型与 doc_id 规则。"""

from agentlab.kb.errors import DOC_ID_PATTERN, KbError
from agentlab.kb.manager import KBManager

__all__ = ["DOC_ID_PATTERN", "KBManager", "KbError"]
