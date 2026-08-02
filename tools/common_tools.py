"""
通用工具模块

提供常见的可调用工具：
- 获取当前时间/日期
- 数学计算
- 单位换算
- 生成 UUID
- 文本统计分析
- 网页内容抓取
"""

import math
import uuid
import re
from datetime import datetime, timezone, timedelta

from langchain_core.tools import tool
from pydantic import BaseModel, Field


# ========== 工具参数 Schema ==========

class GetCurrentTimeSchema(BaseModel):
    """获取当前时间和日期"""
    timezone_offset: int = Field(
        default=8,
        description="时区偏移量（小时），默认为 8（北京时间 UTC+8）。"
                    "例如：0 表示 UTC，-5 表示美东时间"
    )


class CalculatorSchema(BaseModel):
    """数学计算器，支持基本运算和常用数学函数"""
    expression: str = Field(
        description="数学表达式，例如：'2 + 3 * 4'、'sqrt(16)'、'sin(3.14)'、'pow(2, 10)'"
    )


class UnitConvertSchema(BaseModel):
    """单位换算工具"""
    value: float = Field(description="要转换的数值")
    from_unit: str = Field(
        description="源单位，支持的单位：km, m, cm, mm, mi, ft, in, kg, g, lb, oz, "
                    "celsius, fahrenheit, kelvin, l, ml, gal, cup"
    )
    to_unit: str = Field(description="目标单位，与源单位需属于同一类别")


class GenerateUUIDSchema(BaseModel):
    """生成 UUID"""
    version: int = Field(
        default=4,
        description="UUID 版本，支持 1 或 4，默认为 4（随机 UUID）"
    )
    count: int = Field(
        default=1,
        description="生成数量，默认为 1，最多 10 个"
    )


class TextStatsSchema(BaseModel):
    """文本统计分析"""
    text: str = Field(description="要分析的文本内容")


class FetchWebContentSchema(BaseModel):
    """抓取网页内容（纯文本）"""
    url: str = Field(description="要抓取的网页 URL")
    max_length: int = Field(
        default=3000,
        description="返回内容的最大字符数，默认 3000"
    )


# ========== 工具实现 ==========

@tool("get_current_time", args_schema=GetCurrentTimeSchema)
def get_current_time(timezone_offset: int = 8) -> str:
    """
    获取当前时间和日期。
    可指定时区偏移量，返回格式化的时间信息。
    """
    try:
        tz = timezone(timedelta(hours=timezone_offset))
        now = datetime.now(tz)

        weekdays = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
        weekday = weekdays[now.weekday()]

        sign = "+" if timezone_offset >= 0 else ""
        return (
            f"当前时间: {now.strftime('%Y-%m-%d %H:%M:%S')} ({weekday})\n"
            f"时区: UTC{sign}{timezone_offset}\n"
            f"时间戳: {int(now.timestamp())}"
        )
    except Exception as e:
        return f"获取时间失败: {str(e)}"


@tool("calculator", args_schema=CalculatorSchema)
def calculator(expression: str) -> str:
    """
    数学计算器，支持基本运算和常用数学函数。
    支持的运算符：+ - * / ** (幂) % (取余)
    支持的函数：sqrt, sin, cos, tan, log, log10, abs, ceil, floor, round, pow, pi, e
    """
    try:
        # 构建安全的计算环境
        safe_dict = {
            "sqrt": math.sqrt,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "log": math.log,
            "log10": math.log10,
            "abs": abs,
            "ceil": math.ceil,
            "floor": math.floor,
            "round": round,
            "pow": pow,
            "pi": math.pi,
            "e": math.e,
            "factorial": math.factorial,
        }

        # 禁止危险内容
        forbidden = ["import", "exec", "eval", "compile", "open", "__", "os", "sys"]
        for word in forbidden:
            if word in expression.lower():
                return f"错误：表达式中包含不允许的内容 '{word}'"

        result = eval(expression, {"__builtins__": {}}, safe_dict)

        # 格式化结果
        if isinstance(result, float):
            if result == int(result):
                result = int(result)
            else:
                result = round(result, 10)

        return f"计算结果: {expression} = {result}"

    except ZeroDivisionError:
        return "错误：除数不能为零"
    except SyntaxError:
        return f"错误：表达式语法不正确 - {expression}"
    except Exception as e:
        return f"计算失败: {str(e)}"


# 单位换算表：统一转换为基准单位的系数
_UNIT_CONVERSIONS = {
    # 长度 → 基准：米 (m)
    "length": {
        "km": 1000, "m": 1, "cm": 0.01, "mm": 0.001,
        "mi": 1609.344, "ft": 0.3048, "in": 0.0254,
    },
    # 重量 → 基准：千克 (kg)
    "weight": {
        "kg": 1, "g": 0.001, "lb": 0.453592, "oz": 0.0283495,
    },
    # 体积 → 基准：升 (l)
    "volume": {
        "l": 1, "ml": 0.001, "gal": 3.78541, "cup": 0.236588,
    },
}


@tool("unit_convert", args_schema=UnitConvertSchema)
def unit_convert(value: float, from_unit: str, to_unit: str) -> str:
    """
    单位换算工具。
    支持的单位类别：
    - 长度：km, m, cm, mm, mi, ft, in
    - 重量：kg, g, lb, oz
    - 体积：l, ml, gal, cup
    - 温度：celsius, fahrenheit, kelvin（特殊处理）
    """
    try:
        from_unit = from_unit.lower().strip()
        to_unit = to_unit.lower().strip()

        # 温度特殊处理
        temp_units = {"celsius", "fahrenheit", "kelvin"}
        if from_unit in temp_units or to_unit in temp_units:
            if from_unit not in temp_units or to_unit not in temp_units:
                return "错误：温度单位只能与温度单位之间转换"
            return _convert_temperature(value, from_unit, to_unit)

        # 查找单位所属类别
        from_category = None
        to_category = None
        for category, units in _UNIT_CONVERSIONS.items():
            if from_unit in units:
                from_category = category
            if to_unit in units:
                to_category = category

        if from_category is None:
            return f"错误：不支持的源单位 '{from_unit}'"
        if to_category is None:
            return f"错误：不支持的目标单位 '{to_unit}'"
        if from_category != to_category:
            return f"错误：'{from_unit}' 和 '{to_unit}' 属于不同类别，无法转换"

        # 转换：源 → 基准 → 目标
        units = _UNIT_CONVERSIONS[from_category]
        base_value = value * units[from_unit]
        result = base_value / units[to_unit]
        result = round(result, 6)

        return f"换算结果: {value} {from_unit} = {result} {to_unit}"

    except Exception as e:
        return f"单位换算失败: {str(e)}"


def _convert_temperature(value: float, from_unit: str, to_unit: str) -> str:
    """温度转换"""
    # 先转为摄氏度
    if from_unit == "celsius":
        celsius = value
    elif from_unit == "fahrenheit":
        celsius = (value - 32) * 5 / 9
    elif from_unit == "kelvin":
        celsius = value - 273.15
    else:
        return f"错误：不支持的温度单位 '{from_unit}'"

    # 从摄氏度转为目标单位
    if to_unit == "celsius":
        result = celsius
    elif to_unit == "fahrenheit":
        result = celsius * 9 / 5 + 32
    elif to_unit == "kelvin":
        result = celsius + 273.15
    else:
        return f"错误：不支持的温度单位 '{to_unit}'"

    result = round(result, 2)
    return f"换算结果: {value} {from_unit} = {result} {to_unit}"


@tool("generate_uuid", args_schema=GenerateUUIDSchema)
def generate_uuid(version: int = 4, count: int = 1) -> str:
    """
    生成 UUID（通用唯一标识符）。
    支持 UUID v1（基于时间）和 v4（随机），可批量生成。
    """
    try:
        if version not in (1, 4):
            return "错误：仅支持 UUID 版本 1 和 4"

        count = max(1, min(count, 10))
        results = []

        for _ in range(count):
            if version == 1:
                results.append(str(uuid.uuid1()))
            else:
                results.append(str(uuid.uuid4()))

        header = f"UUID v{version} (共 {count} 个):"
        return header + "\n" + "\n".join(f"  {u}" for u in results)

    except Exception as e:
        return f"生成 UUID 失败: {str(e)}"


@tool("text_stats", args_schema=TextStatsSchema)
def text_stats(text: str) -> str:
    """
    文本统计分析工具。
    统计字符数、单词数、行数、中文字符数、英文单词数等信息。
    """
    try:
        if not text:
            return "错误：文本不能为空"

        total_chars = len(text)
        lines = text.split("\n")
        line_count = len(lines)

        # 中文字符数
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))

        # 英文单词（按空格分割的纯英文词）
        english_words = len(re.findall(r'[a-zA-Z]+', text))

        # 数字个数
        numbers = len(re.findall(r'\d+', text))

        # 空格和标点
        spaces = text.count(' ') + text.count('\t')
        punctuation = len(re.findall(r'[^\w\s\u4e00-\u9fff]', text))

        return (
            f"文本统计:\n"
            f"  总字符数: {total_chars}\n"
            f"  总行数: {line_count}\n"
            f"  中文字符: {chinese_chars}\n"
            f"  英文单词: {english_words}\n"
            f"  数字片段: {numbers}\n"
            f"  空格/Tab: {spaces}\n"
            f"  标点符号: {punctuation}"
        )

    except Exception as e:
        return f"文本统计失败: {str(e)}"


@tool("fetch_web_content", args_schema=FetchWebContentSchema)
def fetch_web_content(url: str, max_length: int = 3000) -> str:
    """
    抓取网页的纯文本内容。
    适用于快速获取网页信息，返回清理后的文本内容。
    """
    try:
        import urllib.request
        from html.parser import HTMLParser

        class TextExtractor(HTMLParser):
            def __init__(self):
                super().__init__()
                self.text_parts = []
                self.skip_tags = {"script", "style", "head", "meta", "link"}
                self._skip = False

            def handle_starttag(self, tag, attrs):
                if tag in self.skip_tags:
                    self._skip = True

            def handle_endtag(self, tag):
                if tag in self.skip_tags:
                    self._skip = False

            def handle_data(self, data):
                if not self._skip:
                    stripped = data.strip()
                    if stripped:
                        self.text_parts.append(stripped)

        # 请求网页
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; ChatAgent/1.0)"}
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            html = response.read().decode("utf-8", errors="replace")

        # 提取纯文本
        parser = TextExtractor()
        parser.feed(html)
        text = "\n".join(parser.text_parts)

        # 清理多余空行
        text = re.sub(r'\n{3,}', '\n\n', text)

        if len(text) > max_length:
            text = text[:max_length] + f"\n\n... (内容已截断，共 {len(text)} 字符)"

        return f"网页内容 ({url}):\n\n{text}"

    except urllib.error.HTTPError as e:
        return f"HTTP 错误: {e.code} {e.reason} - {url}"
    except urllib.error.URLError as e:
        return f"网络错误: {str(e.reason)} - {url}"
    except Exception as e:
        return f"抓取网页失败: {str(e)}"


# 导出工具列表
chat_tools = [
    get_current_time,
    calculator,
    unit_convert,
    generate_uuid,
    text_stats,
    fetch_web_content,
]
