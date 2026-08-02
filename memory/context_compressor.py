"""
上下文压缩器 - 智能压缩对话历史
支持多种压缩策略：摘要压缩、关键信息提取、分层压缩
"""

from typing import List, Optional, Dict, Any
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from providers.llm import get_qwen_llm


class ContextCompressor:
    """
    上下文压缩器
    
    功能：
    1. 将长对话历史压缩为简洁的摘要
    2. 保留关键信息和上下文
    3. 支持增量压缩和全量压缩
    """
    
    # 压缩提示词模板
    COMPRESSION_PROMPT = """你是一个专业的对话摘要助手。你的任务是将对话历史压缩为简洁的摘要，保留关键信息。

压缩要求：
1. 保留用户的核心需求和意图
2. 保留重要的事实、数据、决策
3. 保留工具调用的关键结果
4. 删除冗余的寒暄、重复内容
5. 使用简洁的语言，控制在 {max_tokens} tokens 以内

对话历史：
{conversation}

请生成压缩后的摘要："""

    INCREMENTAL_PROMPT = """你是一个对话摘要助手。请将新的对话内容合并到现有摘要中。

现有摘要：
{existing_summary}

新的对话内容：
{new_conversation}

要求：
1. 保留现有摘要中的关键信息
2. 整合新对话中的重要内容
3. 删除冗余和重复信息
4. 保持摘要简洁，控制在 {max_tokens} tokens 以内

更新后的摘要："""

    def __init__(self, max_tokens: int = 1000):
        """
        初始化压缩器
        
        Args:
            max_tokens: 压缩后摘要的最大 token 数
        """
        self.max_tokens = max_tokens
        self.llm = get_qwen_llm()
    
    def compress_messages(
        self,
        messages: List[BaseMessage],
        strategy: str = "full"
    ) -> str:
        """
        压缩消息列表为摘要
        
        Args:
            messages: 要压缩的消息列表
            strategy: 压缩策略
                - "full": 全量压缩，将所有消息压缩为一个摘要
                - "incremental": 增量压缩（需要已有摘要）
        
        Returns:
            压缩后的摘要文本
        """
        if not messages:
            return ""
        
        # 过滤掉系统消息
        filtered_messages = [
            msg for msg in messages 
            if not isinstance(msg, SystemMessage)
        ]
        
        if not filtered_messages:
            return ""
        
        # 转换为文本格式
        conversation_text = self._messages_to_text(filtered_messages)
        
        # 使用 LLM 生成摘要
        prompt = ChatPromptTemplate.from_template(self.COMPRESSION_PROMPT)
        chain = prompt | self.llm
        
        response = chain.invoke({
            "conversation": conversation_text,
            "max_tokens": self.max_tokens
        })
        
        return response.content
    
    def incremental_compress(
        self,
        existing_summary: str,
        new_messages: List[BaseMessage]
    ) -> str:
        """
        增量压缩：将新消息合并到现有摘要中
        
        Args:
            existing_summary: 现有的摘要
            new_messages: 新的消息列表
        
        Returns:
            更新后的摘要
        """
        if not new_messages:
            return existing_summary
        
        if not existing_summary:
            return self.compress_messages(new_messages, strategy="full")
        
        # 转换新消息为文本
        new_conversation = self._messages_to_text(new_messages)
        
        # 使用 LLM 合并摘要
        prompt = ChatPromptTemplate.from_template(self.INCREMENTAL_PROMPT)
        chain = prompt | self.llm
        
        response = chain.invoke({
            "existing_summary": existing_summary,
            "new_conversation": new_conversation,
            "max_tokens": self.max_tokens
        })
        
        return response.content
    
    def compress_with_retention(
        self,
        messages: List[BaseMessage],
        retain_recent_turns: int = 2
    ) -> Dict[str, Any]:
        """
        压缩并保留最近几轮对话
        
        Args:
            messages: 消息列表
            retain_recent_turns: 保留的最近对话轮数
        
        Returns:
            包含压缩摘要和保留消息的字典
        """
        if not messages:
            return {"summary": "", "retained_messages": []}
        
        # 按轮次分组
        turns = self._split_into_turns(messages)
        
        if len(turns) <= retain_recent_turns:
            # 轮数不足，不需要压缩
            return {
                "summary": "",
                "retained_messages": messages
            }
        
        # 分离需要压缩的部分和保留的部分
        turns_to_compress = turns[:-retain_recent_turns]
        turns_to_retain = turns[-retain_recent_turns:]
        
        # 压缩旧对话
        old_messages = [msg for turn in turns_to_compress for msg in turn]
        summary = self.compress_messages(old_messages)
        
        # 保留最近的消息
        retained_messages = [msg for turn in turns_to_retain for msg in turn]
        
        return {
            "summary": summary,
            "retained_messages": retained_messages
        }
    
    def _messages_to_text(self, messages: List[BaseMessage]) -> str:
        """将消息列表转换为可读的文本格式"""
        lines = []
        for msg in messages:
            role = self._get_role_name(msg)
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            
            # 处理工具调用
            if isinstance(msg, AIMessage) and hasattr(msg, 'tool_calls') and msg.tool_calls:
                tool_info = [f"{tc['name']}({tc.get('args', {})})" for tc in msg.tool_calls]
                content += f" [工具调用: {', '.join(tool_info)}]"
            
            lines.append(f"{role}: {content}")
        
        return "\n".join(lines)
    
    def _get_role_name(self, message: BaseMessage) -> str:
        """获取消息角色的中文名称"""
        if isinstance(message, HumanMessage):
            return "用户"
        elif isinstance(message, AIMessage):
            return "助手"
        elif isinstance(message, SystemMessage):
            return "系统"
        else:
            return "其他"
    
    def _split_into_turns(self, messages: List[BaseMessage]) -> List[List[BaseMessage]]:
        """将消息按对话轮次分组"""
        turns = []
        current_turn = []
        
        for msg in messages:
            if isinstance(msg, HumanMessage) and current_turn:
                turns.append(current_turn)
                current_turn = []
            current_turn.append(msg)
        
        if current_turn:
            turns.append(current_turn)
        
        return turns
