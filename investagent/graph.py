from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END

from investagent.nodes import invest_agent_node, invest_tool_node, should_continue
from investagent.state import InvestAgentState


def build_invest_graph():
    workflow = StateGraph(InvestAgentState)

    # 注册节点
    workflow.add_node("agent", invest_agent_node)
    workflow.add_node("tools", invest_tool_node)

    # 入口
    workflow.add_edge(START, "agent")

    # Agent 输出后：判断是否需要执行工具
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END,
        },
    )

    # 工具执行完成：回到 Agent 继续推理
    workflow.add_edge("tools", "agent")

    # 初始化检查点
    checkpointer = MemorySaver()

    # 编译图
    app = workflow.compile(checkpointer=checkpointer)

    return app


invest_agent = build_invest_graph()
