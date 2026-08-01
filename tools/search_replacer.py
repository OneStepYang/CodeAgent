"""
搜索替换工具模块

提供基于文本内容搜索并替换文件内容的能力，支持渐进式模糊匹配。
相比按行号操作，搜索替换对大模型更友好——不需要精确的行号，
只需提供要替换的原始文本和目标文本即可。

匹配策略（按优先级依次尝试）：
  Level 1 - 精确匹配：搜索文本与文件内容完全一致
  Level 2 - 忽略行尾空白：忽略每行末尾的空格、Tab、\\r 差异
  Level 3 - 忽略行首尾空白 + 跳过空行：忽略缩进差异和多余/缺少的空行
  Level 4 - 字符级子串匹配：搜索文本不是完整行时，作为子串进行匹配
"""

import os

from langchain_core.tools import tool
from pydantic import BaseModel, Field


# ========== 工具参数 Schema ==========

class SearchReplaceSchema(BaseModel):
    """搜索并替换文件中的文本内容"""
    file_path: str = Field(description="目标文件路径")
    search: str = Field(
        description="要搜索的原始文本。支持多行文本，工具会自动处理"
                    "空格、缩进和换行符的差异以确保匹配成功"
    )
    replace: str = Field(
        description="用于替换的新文本。如果要删除匹配内容，传入空字符串"
    )
    replace_all: bool = Field(
        default=False,
        description="是否替换所有匹配项。默认为 False，仅替换第一个匹配。"
                    "当存在多个匹配且 replace_all=False 时会返回错误提示"
    )


# ========== 内部匹配算法 ==========

def _normalize_lines(text, level):
    """
    按指定级别对文本行进行标准化处理。

    Args:
        text: 原始文本
        level: 标准化级别
            1 - 不做任何处理（精确匹配）
            2 - 去除每行行尾的空白字符
            3 - 去除每行行首和行尾的空白字符

    Returns:
        标准化后的行列表
    """
    lines = text.split('\n')
    if level == 1:
        return lines
    elif level == 2:
        return [line.rstrip() for line in lines]
    elif level == 3:
        return [line.strip() for line in lines]
    return lines


def _find_block_matches(content_lines, search_lines, level):
    """
    在内容行列表中查找搜索行列表的所有匹配位置。

    使用双指针滑动窗口算法：
    - Level 1/2：窗口大小固定为搜索行数，逐行滑动比较
    - Level 3：额外跳过内容中的空白行，实现跨空行匹配

    Args:
        content_lines: 文件内容的行列表
        search_lines: 搜索文本的行列表
        level: 匹配级别（1=精确, 2=忽略行尾空白, 3=忽略首尾空白+跳过空行）

    Returns:
        匹配起始行号的列表（0-based），无匹配时返回空列表
    """
    norm_content = _normalize_lines('\n'.join(content_lines), level)
    norm_search = _normalize_lines('\n'.join(search_lines), level)

    m = len(norm_search)
    n = len(norm_content)
    matches = []

    if m == 0 or n == 0 or m > n:
        return matches

    if level <= 2:
        # ---- 固定窗口滑动匹配 ----
        # 搜索行数和内容行数必须一一对应
        for i in range(n - m + 1):
            window = norm_content[i:i + m]
            if window == norm_search:
                matches.append(i)
    else:
        # ---- 灵活双指针匹配（Level 3）----
        # 跳过内容中的空白行，允许搜索文本和文件在空行数量上有差异
        i = 0  # 内容行指针
        while i < n:
            j = 0  # 搜索行指针
            k = i  # 内容行指针（用于本次匹配尝试）
            while j < m and k < n:
                # 如果搜索行非空，跳过内容中的空白行
                if norm_search[j] != '' and norm_content[k] == '':
                    k += 1
                    continue
                if norm_content[k] == norm_search[j]:
                    j += 1
                    k += 1
                else:
                    break
            if j == m:
                # 所有搜索行都匹配成功，记录匹配范围 [i, k)
                matches.append(i)
                i = k  # 跳到匹配结束位置，避免重叠匹配
            else:
                i += 1

    return matches


def _char_level_search(content, search, level):
    """
    字符级子串匹配，作为行级匹配失败时的兜底方案。

    当搜索文本不是完整的行（例如只是某行的一部分）时，
    行级匹配无法命中，此时使用字符级子串搜索。

    Args:
        content: 文件完整内容
        search: 搜索文本
        level: 标准化级别（2=忽略行尾空白, 3=忽略首尾空白）

    Returns:
        (match_start, match_end) 字符位置元组，未找到时返回 None
    """
    if level == 2:
        # 对每行去除行尾空白后重新拼接，再搜索
        normalized = '\n'.join(
            line.rstrip() for line in content.split('\n')
        )
        norm_search = '\n'.join(
            line.rstrip() for line in search.split('\n')
        )
    elif level == 3:
        normalized = '\n'.join(
            line.strip() for line in content.split('\n')
        )
        norm_search = '\n'.join(
            line.strip() for line in search.split('\n')
        )
    else:
        return None

    idx = normalized.find(norm_search)
    if idx == -1:
        return None

    # 将标准化文本中的位置映射回原始内容的位置
    # 构建映射表：normalized 中每个字符 → content 中的对应位置
    orig_lines = content.split('\n')
    norm_lines_list = normalized.split('\n')

    # 构建每行在原始内容中的起始位置
    orig_line_starts = []
    pos = 0
    for line in orig_lines:
        orig_line_starts.append(pos)
        pos += len(line) + 1  # +1 for '\n'

    # 找到 normalized 中 idx 位置对应的行号和列号
    norm_pos = 0
    target_line = -1
    for li, nline in enumerate(norm_lines_list):
        line_start = norm_pos
        line_end = norm_pos + len(nline)
        if line_start <= idx <= line_end:
            target_line = li
            break
        norm_pos += len(nline) + 1

    if target_line == -1:
        return None

    col_in_line = idx - (norm_pos if target_line > 0 else 0)
    if target_line > 0:
        # 重新计算 norm_pos 到 target_line 的起始
        np = 0
        for li in range(target_line):
            np += len(norm_lines_list[li]) + 1
        col_in_line = idx - np

    # 映射到原始内容中的位置
    orig_start = orig_line_starts[target_line] + col_in_line
    orig_end = orig_start + len(search)

    # 边界保护
    if orig_end > len(content):
        orig_end = len(content)

    return (orig_start, orig_end)


# ========== 工具实现 ==========

@tool("search_replace", args_schema=SearchReplaceSchema)
def search_replace(file_path: str, search: str, replace: str, replace_all: bool = False) -> str:
    """
    在文件中搜索指定文本并替换为新内容。
    支持渐进式模糊匹配，能自动处理以下差异：
    - 行尾多余的空格或 Tab
    - 不同的换行符（\\r\\n vs \\n）
    - 缩进（行首空格）差异
    - 多余或缺少的空行

    当搜索文本能匹配完整行时，替换会保持行结构完整；
    当搜索文本只是行的一部分时，会进行精确的子串替换。

    示例：
    - search_replace("app.py", "old_function()", "new_function()")
    - search_replace("config.yaml", "debug: false", "debug: true")
    """
    try:
        # ---- 1. 前置校验 ----
        if not os.path.exists(file_path):
            return f"错误：文件不存在 - {file_path}"

        if not search:
            return "错误：搜索文本不能为空"

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # 统一换行符：\r\n → \n
        content = content.replace('\r\n', '\n').replace('\r', '\n')
        search = search.replace('\r\n', '\n').replace('\r', '\n')

        content_lines = content.split('\n')
        search_lines = search.split('\n')

        # ---- 2. 行级匹配（Level 1 → 2 → 3）----
        match_positions = []
        matched_level = 0

        for level in [1, 2, 3]:
            match_positions = _find_block_matches(content_lines, search_lines, level)
            if match_positions:
                matched_level = level
                break

        # ---- 3. 字符级兜底匹配（Level 4）----
        char_match = None
        if not match_positions:
            for level in [1, 2, 3]:
                result = _char_level_search(content, search, level)
                if result is not None:
                    char_match = result
                    matched_level = 4
                    break

        # ---- 4. 匹配结果校验 ----
        if not match_positions and char_match is None:
            # 构建友好的错误提示，展示文件前几行帮助用户定位
            preview_lines = content_lines[:15]
            preview = '\n'.join(
                f"  {i + 1:>4} | {line}" for i, line in enumerate(preview_lines)
            )
            if len(content_lines) > 15:
                preview += f"\n  ... (共 {len(content_lines)} 行)"
            return (
                f"错误：在文件 {file_path} 中未找到匹配的文本\n"
                f"已尝试的匹配策略：\n"
                f"  1. 精确匹配\n"
                f"  2. 忽略行尾空白\n"
                f"  3. 忽略行首尾空白 + 跳过空行\n"
                f"  4. 字符级子串匹配\n"
                f"请检查搜索文本是否正确。\n\n"
                f"文件前 {min(15, len(content_lines))} 行预览：\n{preview}"
            )

        if not replace_all and len(match_positions) > 1:
            locations = ', '.join(
                f"第 {p + 1} 行" for p in match_positions[:5]
            )
            if len(match_positions) > 5:
                locations += f" ... 等共 {len(match_positions)} 处"
            return (
                f"错误：找到 {len(match_positions)} 处匹配（{locations}），"
                f"无法确定替换哪一处。\n"
                f"建议：提供更多上下文使搜索文本更精确，"
                f"或设置 replace_all=True 替换所有匹配项。"
            )

        # ---- 5. 执行替换 ----
        if match_positions:
            # ---- 行级替换 ----
            positions = match_positions if replace_all else [match_positions[0]]
            m = len(search_lines)

            # 从后往前替换，避免行号偏移影响后续替换
            for pos in sorted(positions, reverse=True):
                content_lines[pos:pos + m] = replace.split('\n')

            new_content = '\n'.join(content_lines)
            replaced_count = len(positions)

        else:
            # ---- 字符级替换 ----
            start, end = char_match
            original_matched = content[start:end]

            # 保持换行符一致性：
            # 如果原文匹配部分以 \n 结尾，但搜索文本不以 \n 结尾，
            # 则在替换文本末尾补上 \n
            actual_replace = replace
            if original_matched.endswith('\n') and not replace.endswith('\n'):
                actual_replace = replace + '\n'

            if replace_all:
                # 字符级 replace_all：逐个查找替换
                new_content = content
                replaced_count = 0
                search_start = 0
                while True:
                    idx = new_content.find(search, search_start)
                    if idx == -1:
                        break
                    new_content = new_content[:idx] + actual_replace + new_content[idx + len(search):]
                    search_start = idx + len(actual_replace)
                    replaced_count += 1
            else:
                new_content = content[:start] + actual_replace + content[end:]
                replaced_count = 1

        # ---- 6. 写回文件 ----
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(new_content)

        # ---- 7. 构建返回信息 ----
        level_desc = {
            1: "精确匹配",
            2: "忽略行尾空白",
            3: "忽略行首尾空白 + 跳过空行",
            4: "字符级子串匹配",
        }

        new_line_count = new_content.count('\n') + (1 if new_content else 0)
        return (
            f"成功替换文件内容: {file_path}\n"
            f"  匹配策略: {level_desc.get(matched_level, '未知')}\n"
            f"  替换次数: {replaced_count}\n"
            f"  文件当前行数: {new_line_count}"
        )

    except Exception as e:
        return f"搜索替换失败: {str(e)}"


# 导出工具列表
search_replace_tools = [search_replace]
