"""
LLM Provider 模块
通过 OpenAI 兼容模式对接各大模型厂商，统一使用 LangChain ChatOpenAI 接口。
支持: 千问、OpenAI、DeepSeek、智谱、Moonshot(Kimi)、零一万物、百川、豆包、硅基流动、Ollama
"""

from langchain_openai import ChatOpenAI

from configs.config import (
    TEMPERATURE,
    # 千问
    QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL,
    # OpenAI
    OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL,
    # DeepSeek
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    # 智谱
    ZHIPU_API_KEY, ZHIPU_BASE_URL, ZHIPU_MODEL,
    # Moonshot
    MOONSHOT_API_KEY, MOONSHOT_BASE_URL, MOONSHOT_MODEL,
    # 零一万物
    YI_API_KEY, YI_BASE_URL, YI_MODEL,
    # 百川
    BAICHUAN_API_KEY, BAICHUAN_BASE_URL, BAICHUAN_MODEL,
    # 豆包
    DOUBAO_API_KEY, DOUBAO_BASE_URL, DOUBAO_MODEL,
    # 硅基流动
    SILICONFLOW_API_KEY, SILICONFLOW_BASE_URL, SILICONFLOW_MODEL,
    # Ollama
    OLLAMA_API_KEY, OLLAMA_BASE_URL, OLLAMA_MODEL,
)


def _create_llm(api_key: str, base_url: str, model: str, temperature: float = None, **kwargs) -> ChatOpenAI:
    """
    内部工厂方法：创建 ChatOpenAI 实例
    """
    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature if temperature is not None else TEMPERATURE,
        **kwargs,
    )


# ==================== 千问 (Qwen / DashScope) ====================
def get_qwen_llm(**kwargs) -> ChatOpenAI:
    """
    获取通义千问大模型实例
    文档: https://help.aliyun.com/zh/model-studio/developer-reference/use-qwen-by-calling-api
    """
    return _create_llm(QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL, **kwargs)


# ==================== OpenAI ====================
def get_openai_llm(**kwargs) -> ChatOpenAI:
    """
    获取 OpenAI GPT 系列模型实例
    文档: https://platform.openai.com/docs/api-reference
    """
    return _create_llm(OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL, **kwargs)


# ==================== DeepSeek ====================
def get_deepseek_llm(**kwargs) -> ChatOpenAI:
    """
    获取 DeepSeek 模型实例
    文档: https://platform.deepseek.com/api-docs
    """
    return _create_llm(DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, **kwargs)


# ==================== 智谱 (Zhipu / GLM) ====================
def get_zhipu_llm(**kwargs) -> ChatOpenAI:
    """
    获取智谱 GLM 模型实例
    文档: https://open.bigmodel.cn/dev/api
    """
    return _create_llm(ZHIPU_API_KEY, ZHIPU_BASE_URL, ZHIPU_MODEL, **kwargs)


# ==================== Moonshot (Kimi) ====================
def get_moonshot_llm(**kwargs) -> ChatOpenAI:
    """
    获取 Moonshot (Kimi) 模型实例
    文档: https://platform.moonshot.cn/docs/api/chat
    """
    return _create_llm(MOONSHOT_API_KEY, MOONSHOT_BASE_URL, MOONSHOT_MODEL, **kwargs)


# ==================== 零一万物 (Yi) ====================
def get_yi_llm(**kwargs) -> ChatOpenAI:
    """
    获取零一万物 Yi 模型实例
    文档: https://platform.lingyiwanwu.com/docs
    """
    return _create_llm(YI_API_KEY, YI_BASE_URL, YI_MODEL, **kwargs)


# ==================== 百川 (Baichuan) ====================
def get_baichuan_llm(**kwargs) -> ChatOpenAI:
    """
    获取百川大模型实例
    文档: https://platform.baichuan-ai.com/docs/api
    """
    return _create_llm(BAICHUAN_API_KEY, BAICHUAN_BASE_URL, BAICHUAN_MODEL, **kwargs)


# ==================== 字节豆包 (Doubao / Volcengine) ====================
def get_doubao_llm(**kwargs) -> ChatOpenAI:
    """
    获取字节豆包大模型实例
    文档: https://www.volcengine.com/docs/82379/1099475
    """
    return _create_llm(DOUBAO_API_KEY, DOUBAO_BASE_URL, DOUBAO_MODEL, **kwargs)


# ==================== 硅基流动 (SiliconFlow) ====================
def get_siliconflow_llm(**kwargs) -> ChatOpenAI:
    """
    获取硅基流动模型实例（聚合平台，支持多种开源模型）
    文档: https://docs.siliconflow.cn/api-reference
    """
    return _create_llm(SILICONFLOW_API_KEY, SILICONFLOW_BASE_URL, SILICONFLOW_MODEL, **kwargs)


# ==================== Ollama (本地部署) ====================
def get_ollama_llm(**kwargs) -> ChatOpenAI:
    """
    获取 Ollama 本地模型实例（通过 OpenAI 兼容接口）
    文档: https://github.com/ollama/ollama/blob/main/docs/openai.md
    """
    return _create_llm(OLLAMA_API_KEY, OLLAMA_BASE_URL, OLLAMA_MODEL, **kwargs)


# ==================== 通用工厂 ====================
# Provider 名称 -> 工厂函数映射
LLM_PROVIDERS = {
    "qwen": get_qwen_llm,
    "openai": get_openai_llm,
    "deepseek": get_deepseek_llm,
    "zhipu": get_zhipu_llm,
    "moonshot": get_moonshot_llm,
    "yi": get_yi_llm,
    "baichuan": get_baichuan_llm,
    "doubao": get_doubao_llm,
    "siliconflow": get_siliconflow_llm,
    "ollama": get_ollama_llm,
}


def get_llm(provider: str = "qwen", **kwargs) -> ChatOpenAI:
    """
    通用工厂函数：根据 provider 名称获取对应 LLM 实例

    Args:
        provider: 模型提供商名称，可选值:
                  qwen, openai, deepseek, zhipu, moonshot, yi, baichuan, doubao, siliconflow, ollama
        **kwargs: 传递给 ChatOpenAI 的额外参数（如 temperature, max_tokens 等）

    Returns:
        ChatOpenAI 实例

    Raises:
        ValueError: 不支持的 provider 名称
    """
    provider = provider.lower().strip()
    factory = LLM_PROVIDERS.get(provider)
    if factory is None:
        supported = ", ".join(LLM_PROVIDERS.keys())
        raise ValueError(f"不支持的 provider: '{provider}'，可选: {supported}")
    return factory(**kwargs)
