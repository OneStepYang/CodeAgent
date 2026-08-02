"""
记忆管理器 - 统一管理 Agent 的记忆系统
整合上下文压缩、消息摘要等功能
"""

from typing import List, Optional, Dict, Any
from langchain_core.messages import BaseMessage, SystemMessage
from memory.context_compressor import ContextCompressor
from memory.message_summarizer import MessageSummarizer


class MemoryManager:
    """
    记忆管理器
    
    功能：
    1. 管理对话历史的压缩和存储
    2. 提供智能的上下文构建
    3. 支持多种记忆策略
    """
    
    def __init__(
        self,
        compression_threshold: int = 10,
        max_summary_tokens: int = 1000,
        retain_recent_turns: int = 3
    ):
        """
        初始化记忆管理器
        
        Args:
            compression_threshold: 触发压缩的消息轮数阈值
            max_summary_tokens: 摘要的最大 token 数
            retain_recent_turns: 保留的最近对话轮数
        """
        self.compression_threshold = compression_threshold
        self.retain_recent_turns = retain_recent_turns
        
        # 初始化压缩器和摘要器
        self.compressor = ContextCompressor(max_tokens=max_summary_tokens)
        self.summarizer = MessageSummarizer()
        
        # 存储压缩后的摘要
        self.summary: str = ""
        self.message_count: int = 0
    
    def process_messages(
        self,
        messages: List[BaseMessage],
        auto_compress: bool = True
    ) -> Dict[str, Any]:
        """
        处理消息列表，自动进行压缩和管理
        
        Args:
            messages: 消息列表
            auto_compress: 是否自动压缩
        
        Returns:
            处理结果，包含摘要和保留的消息
        """
        # 过滤系统消息
        filtered_messages = [
            msg for msg in messages 
            if not isinstance(msg, SystemMessage)
        ]
        
        if not filtered_messages:
            return {
                "summary": self.summary,
                "messages": [],
                "compressed": False
            }
        
        # 计算轮数
        turns = self._count_turns(filtered_messages)
        self.message_count = len(filtered_messages)
        
        # 判断是否需要压缩
        should_compress = auto_compress and turns > self.compression_threshold
        
        if should_compress:
            # 执行压缩
            result = self.compressor.compress_with_retention(
                filtered_messages,
                retain_recent_turns=self.retain_recent_turns
            )
            
            # 更新摘要
            if result["summary"]:
                if self.summary:
                    # 增量更新
                    self.summary = self.compressor.incremental_compress(
                        self.summary,
                        filtered_messages
                    )
                else:
                    self.summary = result["summary"]
            
            return {
                "summary": self.summary,
                "messages": result["retained_messages"],
                "compressed": True
            }
        else:
            # 不需要压缩，直接返回
            return {
                "summary": self.summary,
                "messages": filtered_messages,
                "compressed": False
            }
    
    def build_context(
        self,
        system_prompt: str,
        messages: List[BaseMessage]
    ) -> List[BaseMessage]:
        """
        构建最终的上下文消息列表
        
        Args:
            system_prompt: 系统提示词
            messages: 历史消息
        
        Returns:
            构建好的消息列表
        """
        # 处理消息
        result = self.process_messages(messages)
        
        # 构建最终消息列表
        final_messages = []
        
        # 添加系统提示
        final_messages.append(SystemMessage(content=system_prompt))
        
        # 如果有摘要，添加摘要消息
        if result["summary"]:
            summary_message = SystemMessage(
                content=f"【历史对话摘要】\n{result['summary']}\n\n【最近对话】"
            )
            final_messages.append(summary_message)
        
        # 添加保留的消息
        final_messages.extend(result["messages"])
        
        return final_messages
    
    def get_summary(self) -> str:
        """获取当前的摘要"""
        return self.summary
    
    def clear_summary(self):
        """清空摘要"""
        self.summary = ""
        self.message_count = 0
    
    def update_summary(self, new_summary: str):
        """手动更新摘要"""
        self.summary = new_summary
    
    def _count_turns(self, messages: List[BaseMessage]) -> int:
        """计算对话轮数"""
        from langchain_core.messages import HumanMessage
        return sum(1 for msg in messages if isinstance(msg, HumanMessage))
    
    def get_stats(self) -> Dict[str, Any]:
        """获取记忆系统的统计信息"""
        return {
            "message_count": self.message_count,
            "has_summary": bool(self.summary),
            "summary_length": len(self.summary),
            "compression_threshold": self.compression_threshold,
            "retain_recent_turns": self.retain_recent_turns
        }
