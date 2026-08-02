# Memory 模块 - Agent 记忆系统

提供智能的上下文压缩、消息摘要和记忆管理能力，帮助 Agent 高效管理长对话历史。

## 核心组件

### 1. ContextCompressor - 上下文压缩器

智能压缩对话历史，保留关键信息。

**主要功能：**
- 全量压缩：将所有消息压缩为一个摘要
- 增量压缩：将新消息合并到现有摘要中
- 分层压缩：压缩旧对话，保留最近几轮

**使用示例：**

```python
from memory import ContextCompressor

# 初始化压缩器
compressor = ContextCompressor(max_tokens=1000)

# 全量压缩
summary = compressor.compress_messages(messages)

# 增量压缩
new_summary = compressor.incremental_compress(
    existing_summary="之前的摘要...",
    new_messages=new_messages
)

# 压缩并保留最近对话
result = compressor.compress_with_retention(
    messages=messages,
    retain_recent_turns=2
)
# result = {"summary": "...", "retained_messages": [...]}
```

### 2. MessageSummarizer - 消息摘要器

为单条或多条消息生成简洁摘要。

**主要功能：**
- 单条消息摘要
- 工具调用结果摘要
- 长文本摘要
- 批量摘要

**使用示例：**

```python
from memory import MessageSummarizer

summarizer = MessageSummarizer()

# 单条消息摘要
summary = summarizer.summarize_message(message)

# 工具结果摘要
summary = summarizer.summarize_tool_result(
    tool_name="search",
    tool_args="{'query': 'Python'}",
    tool_result="搜索结果..."
)

# 长文本摘要
summary = summarizer.summarize_long_text(
    text="很长的文本...",
    max_length=200
)

# 批量摘要
summaries = summarizer.summarize_messages_batch(messages)
```

### 3. MemoryManager - 记忆管理器

统一管理 Agent 的记忆系统，自动处理压缩和上下文构建。

**主要功能：**
- 自动压缩：超过阈值时自动压缩
- 智能上下文构建：整合摘要和最近对话
- 记忆状态管理：维护摘要和统计信息

**使用示例：**

```python
from memory import MemoryManager

# 初始化记忆管理器
memory_manager = MemoryManager(
    compression_threshold=10,  # 超过10轮触发压缩
    max_summary_tokens=1000,   # 摘要最大token数
    retain_recent_turns=3      # 保留最近3轮对话
)

# 处理消息（自动压缩）
result = memory_manager.process_messages(messages)
# result = {
#     "summary": "压缩后的摘要",
#     "messages": [保留的消息],
#     "compressed": True/False
# }

# 构建上下文（用于LLM调用）
context = memory_manager.build_context(
    system_prompt="你是一个助手...",
    messages=messages
)
# context = [SystemMessage, SummaryMessage, ...保留的消息]

# 获取统计信息
stats = memory_manager.get_stats()
# stats = {
#     "message_count": 15,
#     "has_summary": True,
#     "summary_length": 500,
#     ...
# }

# 手动管理摘要
summary = memory_manager.get_summary()
memory_manager.update_summary("新的摘要")
memory_manager.clear_summary()
```

## 集成到 Agent

### 在 LangGraph Agent 中使用

```python
from memory import MemoryManager
from langchain_core.messages import SystemMessage

# 初始化记忆管理器
memory_manager = MemoryManager(
    compression_threshold=10,
    retain_recent_turns=3
)

SYSTEM_PROMPT = "你是一个智能助手..."

def agent_node(state):
    """Agent 节点"""
    messages = state["messages"]
    
    # 使用记忆管理器构建上下文
    context = memory_manager.build_context(
        system_prompt=SYSTEM_PROMPT,
        messages=messages
    )
    
    # 调用 LLM
    response = llm.invoke(context)
    
    return {"messages": [response]}
```

### 在普通对话中使用

```python
from memory import MemoryManager

memory_manager = MemoryManager()

# 对话循环
while True:
    user_input = input("用户: ")
    messages.append(HumanMessage(content=user_input))
    
    # 构建上下文
    context = memory_manager.build_context(
        system_prompt="你是一个助手",
        messages=messages
    )
    
    # 调用 LLM
    response = llm.invoke(context)
    messages.append(response)
    
    print(f"助手: {response.content}")
```

## 压缩策略说明

### 1. 全量压缩 (Full Compression)
- 将所有对话历史压缩为一个摘要
- 适用于：对话历史很长，需要大幅压缩

### 2. 增量压缩 (Incremental Compression)
- 将新对话合并到现有摘要中
- 适用于：持续对话，逐步更新摘要

### 3. 分层压缩 (Layered Compression)
- 压缩旧对话，保留最近几轮完整对话
- 适用于：需要保留最近上下文细节

## 配置参数

### ContextCompressor
- `max_tokens`: 压缩后摘要的最大 token 数（默认 1000）

### MemoryManager
- `compression_threshold`: 触发压缩的消息轮数阈值（默认 10）
- `max_summary_tokens`: 摘要的最大 token 数（默认 1000）
- `retain_recent_turns`: 保留的最近对话轮数（默认 3）

## 注意事项

1. **Token 估算**：使用粗略估算（字符数 × 0.8），适用于中英文混合场景
2. **压缩质量**：依赖 LLM 的摘要能力，建议使用较强的模型
3. **性能考虑**：压缩会调用 LLM，频繁压缩可能影响性能
4. **信息丢失**：压缩会丢失部分细节，重要信息建议单独存储

## 依赖

- `langchain-core`: 消息类型和提示词模板
- `providers.llm`: LLM 提供者（项目内部模块）
