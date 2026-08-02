"""
消息摘要器 - 为单条或多条消息生成摘要
支持不同类型的消息摘要生成
"""

from typing import List, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from providers.llm import get_qwen_llm


class MessageSummarizer:
    """
    消息摘要器
    
    功能：
    1. 为单条消息生成简洁摘要
    2. 为工具调用结果生成摘要
    3. 为长文本生成摘要
    """
    
    # 单条消息摘要提示词
    SINGLE_MESSAGE_PROMPT = """请为以下消息生成简洁的摘要，保留核心信息：

消息内容：
{message}

要求：
1. 摘要控制在 100 字以内
2. 保留关键信息和意图
3. 使用简洁的语言

摘要："""

    # 工具结果摘要提示词
    TOOL_RESULT_PROMPT = """请为以下工具调用结果生成简洁的摘要：

工具名称：{tool_name}
调用参数：{tool_args}
返回结果：{tool_result}

要求：
1. 摘要控制在 150 字以内
2. 保留关键数据和结论
3. 省略冗余的技术细节

摘要："""

    # 长文本摘要提示词
    LONG_TEXT_PROMPT = """请为以下长文本生成简洁的摘要：

文本内容：
{text}

要求：
1. 摘要控制在 {max_length} 字以内
2. 保留核心观点和关键信息
3. 使用结构化的表达方式

摘要："""

    def __init__(self):
        """初始化摘要器"""
        self.llm = get_qwen_llm()
    
    def summarize_message(self, message: BaseMessage) -> str:
        """
        为单条消息生成摘要
        
        Args:
            message: 要摘要的消息
        
        Returns:
            摘要文本
        """
        content = message.content if isinstance(message.content, str) else str(message.content)
        
        # 如果是工具消息，使用专门的提示词
        if isinstance(message, ToolMessage):
            return self.summarize_tool_result(
                tool_name=getattr(message, 'name', 'unknown'),
                tool_args="",
                tool_result=content
            )
        
        # 普通消息摘要
        prompt = ChatPromptTemplate.from_template(self.SINGLE_MESSAGE_PROMPT)
        chain = prompt | self.llm
        
        response = chain.invoke({"message": content})
        return response.content
    
    def summarize_tool_result(
        self,
        tool_name: str,
        tool_args: str,
        tool_result: str
    ) -> str:
        """
        为工具调用结果生成摘要
        
        Args:
            tool_name: 工具名称
            tool_args: 调用参数
            tool_result: 返回结果
        
        Returns:
            摘要文本
        """
        prompt = ChatPromptTemplate.from_template(self.TOOL_RESULT_PROMPT)
        chain = prompt | self.llm
        
        response = chain.invoke({
            "tool_name": tool_name,
            "tool_args": tool_args,
            "tool_result": tool_result
        })
        
        return response.content
    
    def summarize_long_text(
        self,
        text: str,
        max_length: int = 200
    ) -> str:
        """
        为长文本生成摘要
        
        Args:
            text: 要摘要的文本
            max_length: 摘要最大长度（字数）
        
        Returns:
            摘要文本
        """
        prompt = ChatPromptTemplate.from_template(self.LONG_TEXT_PROMPT)
        chain = prompt | self.llm
        
        response = chain.invoke({
            "text": text,
            "max_length": max_length
        })
        
        return response.content
    
    def summarize_messages_batch(
        self,
        messages: List[BaseMessage]
    ) -> List[str]:
        """
        批量为消息列表生成摘要
        
        Args:
            messages: 消息列表
        
        Returns:
            摘要列表
        """
        summaries = []
        for msg in messages:
            summary = self.summarize_message(msg)
            summaries.append(summary)
        
        return summaries
