import os

from langchain_core.tools import tool
from pydantic import BaseModel, Field


# ========== 工具参数 Schema ==========

class ReadFileSchema(BaseModel):
    """读取文件内容"""
    file_path: str = Field(description="要读取的文件路径，支持相对路径和绝对路径")


class WriteFileSchema(BaseModel):
    """写入文件内容（覆盖式）"""
    file_path: str = Field(description="目标文件路径")
    content: str = Field(description="要写入的文件内容")


class AppendFileSchema(BaseModel):
    """追加内容到文件末尾"""
    file_path: str = Field(description="目标文件路径")
    content: str = Field(description="要追加的内容")


# ========== 工具实现 ==========

@tool("read_file", args_schema=ReadFileSchema)
def read_file(file_path: str) -> str:
    """
    读取指定文件的全部内容。
    当你需要查看文件内容、了解现有代码时使用此工具。
    """
    try:
        if not os.path.exists(file_path):
            return f"错误：文件不存在 - {file_path}"

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        lines = content.count("\n") + 1
        return f"文件: {file_path} ({lines} 行)\n\n{content}"

    except Exception as e:
        return f"读取文件失败: {str(e)}"


@tool("write_file", args_schema=WriteFileSchema)
def write_file(file_path: str, content: str) -> str:
    """
    创建新文件或覆盖已有文件，写入指定内容。
    当你需要创建新文件、完全重写文件时使用此工具。
    """
    try:
        # 确保目录存在
        dir_path = os.path.dirname(file_path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)

        return f"成功写入文件: {file_path} ({len(content)} 字符)"

    except Exception as e:
        return f"写入文件失败: {str(e)}"


@tool("append_file", args_schema=AppendFileSchema)
def append_file(file_path: str, content: str) -> str:
    """
    在文件末尾追加内容。
    当你需要在现有文件末尾添加代码或文本时使用此工具。
    """
    try:
        if not os.path.exists(file_path):
            return f"错误：文件不存在 - {file_path}"

        with open(file_path, "a", encoding="utf-8") as f:
            f.write(content)

        return f"成功追加内容到文件: {file_path}"

    except Exception as e:
        return f"追加内容失败: {str(e)}"


# 导出所有工具
file_tools = [read_file, write_file, append_file]
