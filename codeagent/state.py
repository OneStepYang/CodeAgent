from typing import Annotated, Sequence, TypedDict, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Agent 全局状态
    - messages: 对话历史（累加式）
    - current_file: 当前操作的文件路径
    - tool_call_count: 工具调用计数，用于限制循环次数
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    current_file: str
    tool_call_count: int
    # 新增：待用户确认的工具调用列表
    pending_tool_calls: list
    # 新增：用户确认结果 None=未确认 / True=同意 / False=拒绝
    user_confirmation: Optional[bool]
