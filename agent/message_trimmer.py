from typing import List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage


def split_conversation_turns(messages: List[BaseMessage]) -> List[List[BaseMessage]]:
    """
    将消息列表按对话轮次分组，每一轮以 HumanMessage 为起点，到下一条 HumanMessage 之前结束
    自动保证工具调用成对：AIMessage(带tool_calls) + 对应ToolMessage 会被分到同一轮
    """
    turns = []
    current_turn = []

    for msg in messages:
        # 遇到新的用户消息，开启新一轮
        if isinstance(msg, HumanMessage) and current_turn:
            turns.append(current_turn)
            current_turn = []
        current_turn.append(msg)

    if current_turn:
        turns.append(current_turn)
    return turns


def trim_by_turns(messages: List[BaseMessage], max_turns: int = 5) -> List[BaseMessage]:
    """
    按最近对话轮数裁剪
    :param max_turns: 保留的最大用户提问轮数
    """
    if len(messages) == 0:
        return []

    turns = split_conversation_turns(messages)
    # 保留最后 max_turns 轮
    kept_turns = turns[-max_turns:]
    # 扁平化
    trimmed = [msg for turn in kept_turns for msg in turn]
    return trimmed


def estimate_tokens(msg: BaseMessage) -> int:
    """
    粗略估算单条消息的 Token 数
    规则：中文1字≈1.3token，英文1词≈1token，工具调用额外计数
    无需绝对精准，用于控制上限即可
    """
    content = str(msg.content)
    # 简单估算：字符数 × 0.8（混合中英文场景的保守值）
    char_count = len(content)
    tokens = int(char_count * 0.8)

    # 工具调用额外加token
    if isinstance(msg, AIMessage) and msg.tool_calls:
        tokens += 100  # 工具调用结构的额外开销
    return tokens


def trim_by_tokens(
        messages: List[BaseMessage],
        max_tokens: int = 3000,
        min_turns: int = 1
) -> List[BaseMessage]:
    """
    按 Token 上限裁剪，至少保留 min_turns 轮对话
    从后往前累加，直到接近 Token 上限
    """
    turns = split_conversation_turns(messages)
    kept_turns = []
    total_tokens = 0

    # 倒序遍历轮次
    for turn in reversed(turns):
        turn_tokens = sum(estimate_tokens(msg) for msg in turn)

        # 至少保留 min_turns 轮
        if len(kept_turns) < min_turns:
            kept_turns.insert(0, turn)
            total_tokens += turn_tokens
            continue

        # 超过上限则停止
        if total_tokens + turn_tokens > max_tokens:
            break

        kept_turns.insert(0, turn)
        total_tokens += turn_tokens

    trimmed = [msg for turn in kept_turns for msg in turn]
    return trimmed


def build_prompt_messages(
        system_prompt: str,
        history_messages: List[BaseMessage],
        max_turns: int = 20,
        max_tokens: int = 20000
) -> List[BaseMessage]:
    """
    构建最终传给大模型的消息列表
    1. 先按轮数粗裁
    2. 再按 Token 精裁
    3. 最前面拼接系统提示
    """
    # 第一步：按轮数裁剪
    trimmed = trim_by_turns(history_messages, max_turns=max_turns)

    # 第二步：按 Token 裁剪
    trimmed = trim_by_tokens(trimmed, max_tokens=max_tokens, min_turns=1)

    # 第三步：拼接系统提示
    return [SystemMessage(content=system_prompt)] + trimmed
