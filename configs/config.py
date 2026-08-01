import os
from dotenv import load_dotenv

load_dotenv()

# ==================== 通用配置 ====================
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
MAX_TOOL_CALLS = 10  # 最大工具调用次数，防止死循环

# ==================== 千问 (Qwen / DashScope) ====================
QWEN_API_KEY = os.getenv("DASHSCOPE_API_KEY", "sk-9e97e45209fa4ad18e1e082631431a9c")
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3.7-max")

# ==================== OpenAI ====================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")

# ==================== DeepSeek ====================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# ==================== 智谱 (Zhipu / GLM) ====================
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")
ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
ZHIPU_MODEL = os.getenv("ZHIPU_MODEL", "glm-4-plus")

# ==================== Moonshot (Kimi) ====================
MOONSHOT_API_KEY = os.getenv("MOONSHOT_API_KEY", "")
MOONSHOT_BASE_URL = "https://api.moonshot.cn/v1"
MOONSHOT_MODEL = os.getenv("MOONSHOT_MODEL", "moonshot-v1-128k")

# ==================== 零一万物 (Yi) ====================
YI_API_KEY = os.getenv("YI_API_KEY", "")
YI_BASE_URL = "https://api.lingyiwanwu.com/v1"
YI_MODEL = os.getenv("YI_MODEL", "yi-large")

# ==================== 百川 (Baichuan) ====================
BAICHUAN_API_KEY = os.getenv("BAICHUAN_API_KEY", "")
BAICHUAN_BASE_URL = "https://api.baichuan-ai.com/v1"
BAICHUAN_MODEL = os.getenv("BAICHUAN_MODEL", "Baichuan4")

# ==================== 字节豆包 (Doubao / Volcengine) ====================
DOUBAO_API_KEY = os.getenv("DOUBAO_API_KEY", "")
DOUBAO_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DOUBAO_MODEL = os.getenv("DOUBAO_MODEL", "doubao-pro-32k")

# ==================== 硅基流动 (SiliconFlow) ====================
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
SILICONFLOW_MODEL = os.getenv("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V3")

# ==================== Ollama (本地部署) ====================
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "ollama")  # Ollama 不需要真实 key
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
