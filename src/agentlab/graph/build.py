"""组装 LangGraph：按 normalize → retrieve → respond 线性连接节点。"""

from langgraph.graph import END, START, StateGraph

from agentlab.graph.nodes import Nodes
from agentlab.graph.state import AgentState


def _route_after_classify(state: dict) -> str:
    """知识库/工具意图先检索；闲聊、澄清、越界直接回答。"""
    return "retrieve" if state.get("intent") in {"kb_question", "tool_use"} else "respond"


def build_graph(nodes: Nodes):
    """装配图：默认线性；开启意图识别时在 normalize 后分流。"""
    graph = StateGraph(AgentState)
    graph.add_node("normalize", nodes.normalize)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("respond", nodes.respond)
    graph.add_edge(START, "normalize")

    if nodes.classify is None:
        graph.add_edge("normalize", "retrieve")
    else:
        graph.add_node("classify", nodes.classify)
        graph.add_edge("normalize", "classify")
        graph.add_conditional_edges(
            "classify",
            _route_after_classify,
            {"retrieve": "retrieve", "respond": "respond"},
        )

    graph.add_edge("retrieve", "respond")
    graph.add_edge("respond", END)
    return graph.compile()
