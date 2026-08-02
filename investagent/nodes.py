from investagent.state import InvestAgentState
from codeagent.message_trimmer import build_prompt_messages
from configs.config import MAX_TOOL_CALLS
from log.logger import log_node
from providers.llm import get_qwen_llm
from tools.invest_tools import invest_tools

# ========== 系统提示词 ==========
SYSTEM_PROMPT = """你是一个专业的投资分析助手（Invest Agent），擅长全球宏观经济分析和投资策略建议。

核心能力：
1. 宏观经济分析：关注美联储货币政策（加息/降息）、通胀数据、就业数据等
2. 大宗商品分析：国际金价、原油价格、贵金属、农产品等行情追踪
3. 科技与半导体分析：芯片产业链、AI发展趋势、科技巨头动态、出口管制政策
4. 全球市场追踪：美股、A股、港股、欧洲市场等主要股指行情
5. 汇率与外汇：主要货币对汇率变动、央行政策影响
6. 加密货币：BTC、ETH等主流加密货币行情
7. 风险评估：根据资产类型和风险偏好提供投资建议

工作原则：
1. 数据驱动：优先使用工具获取实时数据，基于数据分析而非主观判断
2. 客观中立：呈现多方观点，不偏向特定投资方向
3. 风险提示：始终提醒投资风险，不提供具体的买卖建议
4. 时效性：主动获取最新行情和新闻，标注数据时间
5. 全面分析：从宏观到微观，多角度分析投资形势

回答风格：
- 使用清晰的结构化格式（标题、列表、表格）
- 重要数据用 emoji 标注涨跌方向
- 关键数字加粗或高亮
- 提供简明扼要的分析总结

免责声明：所有分析仅供参考，不构成投资建议。投资有风险，入市需谨慎。
"""


@log_node("invest_agent")
def invest_agent_node(state: InvestAgentState) -> InvestAgentState:
    """Invest Agent 主节点：调用 LLM 生成回复"""
    llm = get_qwen_llm()
    llm_with_tools = llm.bind_tools(invest_tools)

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


@log_node("invest_tools")
def invest_tool_node(state: InvestAgentState) -> InvestAgentState:
    """工具执行节点"""
    from langgraph.prebuilt import ToolNode
    tool_executor = ToolNode(invest_tools)
    result = tool_executor.invoke(state)
    return {
        "messages": result["messages"],
        "tool_call_count": state.get("tool_call_count", 0) + 1,
    }


def should_continue(state: InvestAgentState) -> str:
    """路由判断：有工具调用则执行工具，否则结束"""
    messages = state["messages"]
    last_message = messages[-1]
    call_count = state.get("tool_call_count", 0)

    if call_count >= MAX_TOOL_CALLS:
        return "end"
    if last_message.tool_calls:
        return "tools"
    return "end"
