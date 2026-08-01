import logging
import time
import json
import os
from datetime import datetime
from typing import Any, Dict, List
from functools import wraps

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


# ========== 1. 基础日志配置 ==========
def setup_logger(name: str = "code_agent", log_file: str = "agent_run.log") -> logging.Logger:
    """初始化结构化日志，同时输出到控制台和本地文件"""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)
    log_format = "[%(asctime)s] [%(levelname)s] [%(thread_id)s] %(message)s"
    formatter = logging.Formatter(log_format, datefmt="%Y-%m-%d %H:%M:%S")

    # 控制台输出（INFO级别）
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # 文件输出（DEBUG级别，保留完整信息）
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


# 全局日志实例
_base_logger = setup_logger()


class AgentLogAdapter(logging.LoggerAdapter):
    """日志适配器：自动在每条日志中携带 thread_id"""

    def process(self, msg, kwargs):
        extra = kwargs.get("extra", {})
        extra["thread_id"] = self.extra.get("thread_id", "unknown")
        kwargs["extra"] = extra
        return msg, kwargs


def get_logger(thread_id: str = "unknown") -> AgentLogAdapter:
    """获取绑定了会话ID的日志实例"""
    return AgentLogAdapter(_base_logger, {"thread_id": thread_id})


# ========== 2. 节点日志装饰器 ==========
def log_node(node_name: str):
    """
    节点日志装饰器：自动记录节点输入、输出、耗时、异常
    用法：在节点函数上加 @log_node("节点名")
    """

    def decorator(func):
        @wraps(func)
        def wrapper(state: Dict[str, Any], *args, **kwargs):
            # 从config中提取thread_id
            thread_id = kwargs.get("config", {}).get("configurable", {}).get("thread_id", "unknown")
            logger = get_logger(thread_id)

            # 输入摘要（避免大段内容撑爆日志）
            input_summary = _summarize_state(state)
            logger.info(
                f"[节点开始] {node_name} | "
                f"输入摘要: {json.dumps(input_summary, ensure_ascii=False)}"
            )

            start_time = time.time()
            try:
                result = func(state, *args, **kwargs)
                duration = round(time.time() - start_time, 3)

                # 输出摘要
                output_summary = _summarize_state(result)
                logger.info(
                    f"[节点完成] {node_name} | "
                    f"耗时: {duration}s | "
                    f"输出摘要: {json.dumps(output_summary, ensure_ascii=False)}"
                )
                return result

            except Exception as e:
                duration = round(time.time() - start_time, 3)
                logger.error(
                    f"[节点异常] {node_name} | 耗时: {duration}s | 错误: {str(e)}",
                    exc_info=True
                )
                raise

        return wrapper

    return decorator


def _summarize_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    状态摘要生成：
    - 消息列表只保留条数 + 最后一条的类型和前100字符
    - 长字符串自动截断，避免日志过长
    """
    summary = {}
    for key, value in state.items():
        if key == "messages":
            msg_count = len(value)
            if msg_count > 0:
                last_msg = value[-1]
                content = str(last_msg.content)
                preview = content[:100] + "..." if len(content) > 100 else content
                summary[key] = {
                    "总消息数": msg_count,
                    "最后一条类型": last_msg.type,
                    "内容预览": preview,
                    "是否含工具调用": bool(getattr(last_msg, "tool_calls", []))
                }
            else:
                summary[key] = {"总消息数": 0}
        elif isinstance(value, str) and len(value) > 200:
            summary[key] = value[:200] + "..."
        else:
            summary[key] = value
    return summary


# ========== 3. 全局回调：LLM + 工具调用日志 ==========
class AgentCallbackHandler(BaseCallbackHandler):
    """
    LangChain 原生回调处理器
    全局拦截 LLM 调用、工具调用的全生命周期
    """

    def __init__(self, thread_id: str = "unknown"):
        self.thread_id = thread_id
        self.logger = get_logger(thread_id)
        self._llm_start = None
        self._tool_start = None

    # --- LLM 调用回调 ---
    def on_llm_start(self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any) -> None:
        self._llm_start = time.time()
        prompt_preview = prompts[0][:200] + "..." if len(prompts[0]) > 200 else prompts[0]
        self.logger.debug(f"[LLM请求开始] Prompt预览: {prompt_preview}")

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        duration = round(time.time() - self._llm_start, 3)
        generation = response.generations[0][0]
        content = generation.text
        preview = content[:200] + "..." if len(content) > 200 else content

        # Token 消耗统计（千问兼容模式会返回）
        token_usage = response.llm_output.get("token_usage", {}) if response.llm_output else {}
        self.logger.info(
            f"[LLM请求完成] 耗时: {duration}s | "
            f"Token: prompt={token_usage.get('prompt_tokens', 'N/A')}, "
            f"completion={token_usage.get('completion_tokens', 'N/A')}, "
            f"total={token_usage.get('total_tokens', 'N/A')} | "
            f"回复预览: {preview}"
        )

    def on_llm_error(self, error: Exception, **kwargs: Any) -> None:
        duration = round(time.time() - self._llm_start, 3)
        self.logger.error(f"[LLM请求异常] 耗时: {duration}s | 错误: {str(error)}", exc_info=True)

    # --- 工具调用回调 ---
    def on_tool_start(self, serialized: Dict[str, Any], input_str: str, **kwargs: Any) -> None:
        self._tool_start = time.time()
        tool_name = serialized.get("name", "unknown")
        self.logger.info(f"[工具调用开始] {tool_name} | 入参: {input_str[:200]}")

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        duration = round(time.time() - self._tool_start, 3)
        preview = output[:200] + "..." if len(output) > 200 else output
        self.logger.info(f"[工具调用完成] 耗时: {duration}s | 结果预览: {preview}")

    def on_tool_error(self, error: Exception, **kwargs: Any) -> None:
        duration = round(time.time() - self._tool_start, 3)
        self.logger.error(f"[工具调用异常] 耗时: {duration}s | 错误: {str(error)}", exc_info=True)


# ========== 4. 进阶：完整执行轨迹持久化 ==========
class TraceRecorder:
    """
    执行轨迹记录器：每轮对话的完整节点执行链路存为 JSONL 文件
    每条记录包含：节点名、步骤序号、耗时、输入状态、输出状态、错误信息
    """

    def __init__(self, trace_dir: str = "./traces"):
        self.trace_dir = trace_dir
        os.makedirs(trace_dir, exist_ok=True)
        self._step_counters: Dict[str, int] = {}  # 每个thread的步骤计数器

    def _get_next_step(self, thread_id: str) -> int:
        if thread_id not in self._step_counters:
            self._step_counters[thread_id] = 0
        self._step_counters[thread_id] += 1
        return self._step_counters[thread_id]

    def reset_thread(self, thread_id: str):
        """重置某个会话的步骤计数"""
        self._step_counters[thread_id] = 0

    def record_step(
            self,
            thread_id: str,
            node_name: str,
            input_state: dict,
            output_state: dict,
            duration: float,
            error: str = None
    ):
        step_index = self._get_next_step(thread_id)
        file_path = os.path.join(self.trace_dir, f"{thread_id}.jsonl")

        record = {
            "timestamp": datetime.now().isoformat(),
            "thread_id": thread_id,
            "step_index": step_index,
            "node_name": node_name,
            "duration_seconds": round(duration, 4),
            "input_state": self._sanitize_state(input_state),
            "output_state": self._sanitize_state(output_state),
            "error": error
        }

        with open(file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _sanitize_state(self, state: dict) -> dict:
        """状态序列化处理，避免不可序列化对象报错，同时截断长内容"""
        result = {}
        for k, v in state.items():
            if k == "messages":
                # 消息列表做摘要处理
                result[k] = [
                    {
                        "type": msg.type,
                        "content_preview": str(msg.content)[:200] + ("..." if len(str(msg.content)) > 200 else ""),
                        "has_tool_calls": bool(getattr(msg, "tool_calls", []))
                    }
                    for msg in v
                ]
            elif isinstance(v, (str, int, float, bool, list, dict)):
                result[k] = v
            else:
                result[k] = str(v)[:200]
        return result


# 全局单例
trace_recorder = TraceRecorder()
