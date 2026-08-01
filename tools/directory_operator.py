import os
import shutil

from langchain_core.tools import tool
from pydantic import BaseModel, Field


# ========== 工具参数 Schema ==========

class DeletePathSchema(BaseModel):
    """删除文件或目录"""
    path: str = Field(description="要删除的文件或目录路径")
    recursive: bool = Field(
        default=False,
        description="删除目录时是否递归删除所有内容（类似 rm -rf）。"
                    "为 False 时仅允许删除空目录，非空目录将返回错误提示"
    )


class RenamePathSchema(BaseModel):
    """重命名或移动文件 / 目录"""
    src: str = Field(description="原始路径（文件或目录）")
    dst: str = Field(description="新路径（文件或目录）。如果目标已存在将返回错误")


class CreateDirectorySchema(BaseModel):
    """创建目录"""
    dir_path: str = Field(description="要创建的目录路径")
    parents: bool = Field(
        default=True,
        description="是否自动创建所有不存在的父目录（类似 mkdir -p）"
    )


class ListDirSchema(BaseModel):
    """列出目录内容"""
    dir_path: str = Field(default=".", description="目录路径，默认为当前目录")


# ========== 工具实现 ==========

@tool("delete_path", args_schema=DeletePathSchema)
def delete_path(path: str, recursive: bool = False) -> str:
    """
    删除指定的文件或目录。
    删除文件时直接移除；删除目录时：
    - recursive=False（默认）：仅允许删除空目录，非空目录会报错
    - recursive=True：递归删除目录及其所有内容（慎用！）
    """
    try:
        if not os.path.exists(path):
            return f"错误：路径不存在 - {path}"

        if os.path.isfile(path) or os.path.islink(path):
            os.remove(path)
            return f"成功删除文件: {path}"

        if os.path.isdir(path):
            if recursive:
                shutil.rmtree(path)
                return f"成功递归删除目录及所有内容: {path}"
            else:
                # 仅允许删除空目录
                if os.listdir(path):
                    return (
                        f"错误：目录非空 - {path}\n"
                        f"如需删除非空目录，请将 recursive 参数设为 True"
                    )
                os.rmdir(path)
                return f"成功删除空目录: {path}"

        return f"错误：无法识别的路径类型 - {path}"

    except Exception as e:
        return f"删除失败: {str(e)}"


@tool("rename_path", args_schema=RenamePathSchema)
def rename_path(src: str, dst: str) -> str:
    """
    重命名或移动文件 / 目录。
    如果目标路径已存在，将返回错误以防止意外覆盖。
    也可用于将文件移动到其他目录（通过指定不同的目录路径）。
    """
    try:
        if not os.path.exists(src):
            return f"错误：源路径不存在 - {src}"

        if os.path.exists(dst):
            return f"错误：目标路径已存在 - {dst}，为避免意外覆盖，操作已取消"

        # 确保目标目录存在
        dst_dir = os.path.dirname(dst)
        if dst_dir and not os.path.exists(dst_dir):
            os.makedirs(dst_dir, exist_ok=True)

        os.rename(src, dst)

        path_type = "目录" if os.path.isdir(dst) else "文件"
        return f"成功重命名{path_type}: {src} -> {dst}"

    except Exception as e:
        return f"重命名失败: {str(e)}"


@tool("create_directory", args_schema=CreateDirectorySchema)
def create_directory(dir_path: str, parents: bool = True) -> str:
    """
    创建新目录。
    - parents=True（默认）：自动创建所有不存在的父目录（类似 mkdir -p）
    - parents=False：仅在父目录已存在时创建，否则返回错误
    """
    try:
        if os.path.exists(dir_path):
            if os.path.isdir(dir_path):
                return f"目录已存在，无需创建: {dir_path}"
            else:
                return f"错误：路径已存在且不是目录 - {dir_path}"

        if parents:
            os.makedirs(dir_path, exist_ok=True)
        else:
            os.mkdir(dir_path)

        return f"成功创建目录: {dir_path}"

    except FileNotFoundError:
        return (
            f"错误：父目录不存在 - {os.path.dirname(dir_path)}\n"
            f"如需自动创建父目录，请将 parents 参数设为 True"
        )
    except Exception as e:
        return f"创建目录失败: {str(e)}"


@tool("list_directory", args_schema=ListDirSchema)
def list_directory(dir_path: str = ".") -> str:
    """
    列出指定目录下的所有文件和子目录。
    当你需要了解项目结构、查找文件位置时使用此工具。
    """
    try:
        if not os.path.exists(dir_path):
            return f"错误：目录不存在 - {dir_path}"

        items = sorted(os.listdir(dir_path))
        result = [f"目录: {dir_path}", "=" * 40]

        for item in items:
            full_path = os.path.join(dir_path, item)
            if os.path.isdir(full_path):
                result.append(f"  [DIR]  {item}/")
            else:
                size = os.path.getsize(full_path)
                result.append(f"  [FILE] {item}  ({size} bytes)")

        return "\n".join(result)

    except Exception as e:
        return f"列出目录失败: {str(e)}"


# 导出所有工具
file_editor_tools = [
    delete_path,
    rename_path,
    create_directory
    , list_directory
]
