from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class InvestAgentState(TypedDict):
    """
    Invest Agent 全局状态
    - messages: 对话历史（累加式）
    - tool_call_count: 工具调用计数，用于限制循环次数
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    tool_call_count: int
