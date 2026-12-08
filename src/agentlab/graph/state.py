"""图状态定义：对话在各节点间传递的字段结构。"""

from typing import TypedDict


class AgentState(TypedDict, total=False):
    """对话图状态（字段全部可选），由各节点逐步填充。"""

    query: str
    session_id: str
    # 记忆归属：认证开启时为 Principal.subject，关闭时为 anonymous
    owner: str
    # 超出窗口的较早对话摘要，由 normalize 维护并注入 Prompt
    summary: str
    history: list[dict]
    retrieved: list[dict]
    citations: list[dict]
    context: str
    answer: str
    error: str | None
    # 调用 MCP 工具时透传的 access token；为空时由 Gateway 决定是否放行
    mcp_token: str
    # classify 节点输出的意图：chit_chat / kb_question / tool_use / clarify / out_of_scope
    intent: str
