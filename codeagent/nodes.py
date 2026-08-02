from langchain_core.messages import ToolMessage

from codeagent.message_trimmer import build_prompt_messages
from codeagent.state import AgentState
from configs.config import MAX_TOOL_CALLS
from log.logger import log_node
from providers.llm import get_qwen_llm
from skills import get_skill_tools
from tools import code_tools, DANGEROUS_TOOLS

# ========== 配置：需要人工确认的危险工具（写操作） ==========
SYSTEM_PROMPT = """你是一个专业的代码助手（Code Agent），擅长编写、审查和修改代码。
你的能力：
1. 读取、写入、追加文件内容
2. 查看目录结构
3. 编写高质量的代码

工作流程：
1. 先理解用户需求
2. 如需了解现有代码，先读取相关文件
3. 根据需求编写或修改代码
4. 将结果写入文件
5. 向用户汇报完成情况

注意事项：
- 编写代码时注意代码规范和最佳实践
- 修改文件前务必先读取原文件内容
- 每次操作后清晰地告诉用户做了什么
"""


@log_node("agent")
def agent_node(state: AgentState) -> AgentState:
    llm = get_qwen_llm()
    # 提取当前会话 thread_id
    thread_id = state.get("thread_id", "unknown")
    # 合并原子工具 + Skill 工具
    all_tools = code_tools + get_skill_tools(thread_id)
    llm_with_tools = llm.bind_tools(all_tools)
    # llm_with_tools = llm.bind_tools(code_tools)

    messages = build_prompt_messages(
        system_prompt=SYSTEM_PROMPT,
        history_messages=list(state["messages"]),
        max_turns=5,
        max_tokens=3500
    )

    response = llm_with_tools.invoke(messages)
    return {
        "messages": [response],
        "tool_call_count": state.get("tool_call_count", 0),
        "current_file": state.get("current_file", ""),
        "pending_tool_calls": state.get("pending_tool_calls", []),
        "user_confirmation": state.get("user_confirmation"),
    }


@log_node("check_tool_safety")
def check_tool_safety(state: AgentState) -> AgentState:
    """
    安全校验节点：检测工具调用是否包含危险写操作
    - 无危险操作：自动标记为同意，直接执行
    - 有危险操作：保存待执行操作，等待用户确认
    """
    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls if hasattr(last_message, "tool_calls") else []

    has_dangerous = any(tc["name"] in DANGEROUS_TOOLS for tc in tool_calls)

    if has_dangerous:
        return {
            "pending_tool_calls": tool_calls,
            "user_confirmation": None,
            "tool_call_count": state.get("tool_call_count", 0),
            "current_file": state.get("current_file", ""),
        }
    else:
        return {
            "pending_tool_calls": [],
            "user_confirmation": True,  # 只读操作自动放行
            "tool_call_count": state.get("tool_call_count", 0),
            "current_file": state.get("current_file", ""),
        }


def route_after_check(state: AgentState) -> str:
    """安全校验后的路由：需要确认走人工节点，无需确认直接执行工具"""
    if state.get("user_confirmation") is None:
        return "human_confirm"
    else:
        return "tools"


@log_node("human_confirm")
def human_confirm_node(state: AgentState) -> AgentState:
    """
    人工确认节点（中断点）
    - 用户同意：清空待确认项，流向工具执行
    - 用户拒绝：生成拒绝消息，返回给 Agent
    """
    confirmed = state.get("user_confirmation", False)
    pending = state.get("pending_tool_calls", [])

    if not confirmed:
        # 用户拒绝：构造工具拒绝消息，加入对话历史
        reject_messages = []
        for tc in pending:
            reject_messages.append(ToolMessage(
                content="该操作被用户手动拒绝，未执行",
                tool_call_id=tc["id"],
            ))
        return {
            "messages": reject_messages,
            "pending_tool_calls": [],
            "user_confirmation": None,
            "tool_call_count": state.get("tool_call_count", 0),
            "current_file": state.get("current_file", ""),
        }
    else:
        # 用户同意：清空待确认项，准备执行工具
        return {
            "pending_tool_calls": [],
            "user_confirmation": None,
            "tool_call_count": state.get("tool_call_count", 0),
            "current_file": state.get("current_file", ""),
        }


def route_after_confirm(state: AgentState) -> str:
    """确认后的路由：同意走工具，拒绝回 Agent 生成回复"""
    if state.get("user_confirmation"):
        return "tools"
    else:
        return "agent"


@log_node("tools")
def tool_node(state: AgentState) -> AgentState:
    from langgraph.prebuilt import ToolNode
    tool_executor = ToolNode(code_tools)
    result = tool_executor.invoke(state)
    return {
        "messages": result["messages"],
        "tool_call_count": state.get("tool_call_count", 0) + 1,
        "current_file": state.get("current_file", ""),
        "pending_tool_calls": state.get("pending_tool_calls", []),
        "user_confirmation": state.get("user_confirmation"),
    }


def should_continue(state: AgentState) -> str:
    """Agent 输出后的总路由：无工具调用结束，有工具调用先过安全校验"""
    messages = state["messages"]
    last_message = messages[-1]
    call_count = state.get("tool_call_count", 0)

    if call_count >= MAX_TOOL_CALLS:
        return "end"
    if last_message.tool_calls:
        return "check_safety"
    return "end"
