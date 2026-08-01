#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON提取与校验工具
从字符串中提取唯一的JSON数组并校验格式
"""

import json
import re
from typing import Tuple, Optional, Any


def extract_and_validate_json(text: str) -> Tuple[bool, Optional[str], Optional[Any]]:
    """
    从字符串中提取并校验JSON数组。

    规则：
    1. 字符串中有且仅有一个JSON数组，否则报错
    2. 校验JSON格式是否正确，不正确时指出具体哪个字段/值有问题

    Args:
        text: 包含JSON的字符串

    Returns:
        (是否通过, 错误信息, 解析后的JSON对象)
        - 通过时: (True, None, parsed_json)
        - 失败时: (False, 错误描述, None)
    """
    # ---- 第一步：提取所有 JSON 数组 ----
    json_arrays = _find_json_arrays(text)

    if len(json_arrays) == 0:
        return False, "未在文本中找到任何JSON数组", None

    if len(json_arrays) > 1:
        return False, f"文本中找到了 {len(json_arrays)} 个JSON数组，要求有且仅有1个", None

    # ---- 第二步：校验JSON格式 ----
    raw_json = json_arrays[0]
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as e:
        error_desc = _describe_json_error(raw_json, e)
        return False, error_desc, None

    # ---- 第三步：确认是数组类型 ----
    if not isinstance(parsed, list):
        return False, f"提取到的JSON不是数组类型，实际类型为: {type(parsed).__name__}", None

    return True, None, parsed


def _find_json_arrays(text: str) -> list:
    """
    从文本中找出所有顶层JSON数组的原始字符串。
    通过括号匹配的方式，正确处理嵌套结构。
    """
    results = []
    i = 0
    while i < len(text):
        if text[i] == '[':
            depth = 0
            start = i
            in_string = False
            escape_next = False
            while i < len(text):
                ch = text[i]
                if escape_next:
                    escape_next = False
                    i += 1
                    continue
                if ch == '\\' and in_string:
                    escape_next = True
                    i += 1
                    continue
                if ch == '"' and not escape_next:
                    in_string = not in_string
                elif not in_string:
                    if ch == '[':
                        depth += 1
                    elif ch == ']':
                        depth -= 1
                        if depth == 0:
                            results.append(text[start:i + 1])
                            break
                i += 1
        i += 1
    return results


def _describe_json_error(raw_json: str, error: json.JSONDecodeError) -> str:
    """
    将 JSONDecodeError 转换为易读的错误描述，指出具体哪个字段或值有问题。
    """
    msg = error.msg
    pos = error.pos
    lineno = error.lineno
    colno = error.colno

    # 获取出错位置附近的上下文
    lines = raw_json.split('\n')
    error_line = lines[lineno - 1] if lineno <= len(lines) else ""

    # 尝试定位是哪个字段/值出了问题
    detail = _locate_field_error(raw_json, pos, error_line, colno)

    result = f"JSON格式错误: {msg}"
    result += f" (第{lineno}行, 第{colno}列)"
    if detail:
        result += f"\n  → {detail}"
    return result


def _locate_field_error(raw_json: str, pos: int, error_line: str, colno: int) -> Optional[str]:
    """
    根据错误位置，尝试定位并描述是哪个字段或值出了问题。
    """
    # 取错误位置前后的文本片段用于分析
    start = max(0, pos - 80)
    end = min(len(raw_json), pos + 40)
    context = raw_json[start:end]

    # 尝试找到最近的 key: value 对
    # 向前查找最近的键名
    before = raw_json[:pos]
    key_match = None
    for m in re.finditer(r'"([^"]+)"\s*:', before):
        key_match = m

    if key_match:
        key_name = key_match.group(1)
        # 取出错位置后面的值片段
        after = raw_json[pos:pos + 60].strip()
        value_preview = after.split('\n')[0][:40]
        return f"字段 \"{key_name}\" 的值格式有误，问题出在: {value_preview}"

    # 如果找不到键名，给出出错位置附近的内容
    snippet = error_line.strip()
    if snippet:
        return f"问题出在: ...{context.strip()[-60:]}"

    return None
