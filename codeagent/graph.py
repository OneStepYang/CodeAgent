from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END

from codeagent.nodes import (
    agent_node,
    tool_node,
    should_continue,
    check_tool_safety,
    route_after_check,
    human_confirm_node,
    route_after_confirm
)
from codeagent.state import AgentState


def build_agent_graph():
    workflow = StateGraph(AgentState)

    # 注册所有节点
    workflow.add_node("agent", agent_node)
    workflow.add_node("check_tool_safety", check_tool_safety)
    workflow.add_node("human_confirm", human_confirm_node)
    workflow.add_node("tools", tool_node)

    # 入口：起始 → Agent
    workflow.add_edge(START, "agent")

    # Agent 输出后：判断是否需要继续执行工具
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "check_safety": "check_tool_safety",
            "end": END,
        },
    )

    # 安全校验后：判断是否需要人工确认
    workflow.add_conditional_edges(
        "check_tool_safety",
        route_after_check,
        {
            "human_confirm": "human_confirm",
            "tools": "tools",
        },
    )

    # 人工确认后：同意执行工具，拒绝回 Agent
    workflow.add_conditional_edges(
        "human_confirm",
        route_after_confirm,
        {
            "tools": "tools",
            "agent": "agent",
        },
    )

    # 工具执行完成：回到 Agent 继续推理
    workflow.add_edge("tools", "agent")

    # 初始化检查点
    checkpointer = MemorySaver()

    # 编译图：在 human_confirm 节点前触发中断
    app = workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_confirm"]
    )

    return app


code_agent = build_agent_graph()
