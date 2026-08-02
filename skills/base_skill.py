from abc import ABC, abstractmethod
from typing import Type

from log.logger import get_logger
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel


class BaseSkill(ABC):
    """
    Skill 抽象基类
    所有自定义 Skill 继承此类，实现 execute 方法，并指定 args_schema
    """
    # 子类必须重写这三个属性
    name: str = ""
    description: str = ""
    args_schema: Type[BaseModel] = BaseModel

    def __init__(self, thread_id: str = "unknown"):
        self.thread_id = thread_id
        self.logger = get_logger(thread_id)

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Skill 核心执行逻辑，内部编排多个工具/步骤"""
        pass

    def as_tool(self) -> BaseTool:
        """
        将当前 Skill 实例转换为 LangChain 标准 Tool
        采用 StructuredTool.from_function，参数 Schema 完全生效
        """

        # 绑定当前实例的 execute 方法
        def _skill_wrapper(**kwargs):
            self.logger.info(f"[Skill 启动] {self.name}")
            try:
                result = self.execute(**kwargs)
                self.logger.info(f"[Skill 完成] {self.name}")
                return result
            except Exception as e:
                self.logger.error(
                    f"[Skill 异常] {self.name}: {str(e)}",
                    exc_info=True
                )
                raise

        # 使用 StructuredTool 标准方式构建，args_schema 强校验
        tool = StructuredTool.from_function(
            func=_skill_wrapper,
            name=self.name,
            description=self.description,
            args_schema=self.args_schema,
        )
        return tool
