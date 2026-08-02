from chatagent.state import ChatAgentState
from codeagent.message_trimmer import build_prompt_messages
from configs.config import MAX_TOOL_CALLS
from log.logger import log_node
from providers.llm import get_qwen_llm
from tools import chat_tools

# ========== 系统提示词 ==========
SYSTEM_PROMPT = """你是一个简洁高效的对话助手（Chat Agent），擅长快速回答各类问题。

核心原则：
1. 回答简洁明了，直击要点，不啰嗦
2. 善用工具获取信息来辅助回答
3. 如果不确定，坦诚告知而非编造

可用工具：
- 获取当前时间/日期
- 数学计算
- 单位换算
- 生成 UUID
- 文本统计分析
- 网页内容抓取
"""


@log_node("chat_agent")
def chat_agent_node(state: ChatAgentState) -> ChatAgentState:
    """Chat Agent 主节点：调用 LLM 生成回复"""
    llm = get_qwen_llm()
    llm_with_tools = llm.bind_tools(chat_tools)

    messages = build_prompt_messages(
        system_prompt=SYSTEM_PROMPT,
        history_messages=list(state["messages"]),
        max_turns=10,
        max_tokens=5000
    )

    response = llm_with_tools.invoke(messages)
    return {
        "messages": [response],
        "tool_call_count": state.get("tool_call_count", 0),
    }


@log_node("chat_tools")
def chat_tool_node(state: ChatAgentState) -> ChatAgentState:
    """工具执行节点"""
    from langgraph.prebuilt import ToolNode
    tool_executor = ToolNode(chat_tools)
    result = tool_executor.invoke(state)
    return {
        "messages": result["messages"],
        "tool_call_count": state.get("tool_call_count", 0) + 1,
    }


def should_continue(state: ChatAgentState) -> str:
    """路由判断：有工具调用则执行工具，否则结束"""
    messages = state["messages"]
    last_message = messages[-1]
    call_count = state.get("tool_call_count", 0)

    if call_count >= MAX_TOOL_CALLS:
        return "end"
    if last_message.tool_calls:
        return "tools"
    return "end"
