from codeagent.graph import code_agent
from chatagent.graph import chat_agent
from investagent.graph import invest_agent
from langchain_core.messages import HumanMessage
import uuid
from log.logger import AgentCallbackHandler, get_logger, trace_recorder


class CodeAgentSession:
    def __init__(self, thread_id: str = None):
        self.thread_id = thread_id or str(uuid.uuid4())
        self.config = {"configurable": {"thread_id": self.thread_id}}
        self.logger = get_logger(self.thread_id)
        self.logger.info("会话创建成功")
        trace_recorder.reset_thread(self.thread_id)

    def chat(self, user_input: str) -> str:
        """同步对话，自动处理人工确认中断"""
        self.logger.info(f"用户输入: {user_input}")
        callback = AgentCallbackHandler(self.thread_id)

        # 第一轮调用
        result = code_agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config={**self.config, "callbacks": [callback]},
        )

        # 循环处理中断（支持多轮确认）
        while True:
            current_state = code_agent.get_state(self.config)
            # 无后续节点 = 执行结束
            if not current_state.next:
                break

            # 检测到人工确认中断
            if "human_confirm" in current_state.next:
                pending = current_state.values.get("pending_tool_calls", [])
                self._handle_user_confirmation(pending, callback)
                # 确认后继续执行
                result = code_agent.invoke(
                    None,
                    config={**self.config, "callbacks": [callback]},
                )
            else:
                break

        final_reply = result["messages"][-1].content
        self.logger.info(f"最终回复: {final_reply[:200]}")
        return final_reply

    def _handle_user_confirmation(self, pending_tools: list, callback: AgentCallbackHandler):
        """处理用户确认交互：打印待执行操作，接收用户输入，更新状态"""
        print("\n" + "=" * 50)
        print("⚠️  待确认的文件操作：")
        for idx, tool in enumerate(pending_tools, 1):
            tool_name = tool["name"]
            args = tool["args"]
            print(f"\n  [{idx}] 操作类型：{tool_name}")
            for k, v in args.items():
                display_val = str(v)[:120] + ("..." if len(str(v)) > 120 else "")
                print(f"      {k}: {display_val}")
        print("=" * 50)

        # 循环获取有效输入
        while True:
            choice = input("\n是否执行以上操作？(y=同意, n=拒绝): ").strip().lower()
            if choice in ["y", "yes", "n", "no"]:
                break
            print("请输入 y 或 n")

        approved = choice in ["y", "yes"]
        self.logger.info(f"用户确认结果: {'同意' if approved else '拒绝'}")

        # 更新状态：写入用户确认结果
        code_agent.update_state(
            self.config,
            {"user_confirmation": approved}
        )

    def stream_chat(self, user_input: str):
        """流式对话（简化版，确认环节为阻塞交互）"""
        self.logger.info(f"用户输入(流式): {user_input}")
        callback = AgentCallbackHandler(self.thread_id)

        # 先执行到中断点或结束
        final_content = ""
        for event in code_agent.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config={**self.config, "callbacks": [callback]},
                stream_mode="values",
        ):
            last_msg = event["messages"][-1]
            if last_msg.type == "ai" and not last_msg.tool_calls:
                final_content = last_msg.content

        # 检查是否需要确认
        current_state = code_agent.get_state(self.config)
        if "human_confirm" in current_state.next:
            pending = current_state.values.get("pending_tool_calls", [])
            self._handle_user_confirmation(pending, callback)

            # 继续执行剩余流程
            for event in code_agent.stream(
                    None,
                    config={**self.config, "callbacks": [callback]},
                    stream_mode="values",
            ):
                last_msg = event["messages"][-1]
                if last_msg.type == "ai" and not last_msg.tool_calls:
                    final_content = last_msg.content

        yield final_content
        self.logger.info("流式回复结束")

    def get_history(self):
        state = code_agent.get_state(self.config)
        return state.values["messages"]

    def clear_history(self):
        from langchain_core.messages import RemoveMessage
        state = code_agent.get_state(self.config)
        messages = state.values["messages"]
        if not messages:
            return
        delete_messages = [RemoveMessage(id=msg.id) for msg in messages]
        code_agent.update_state(self.config, {"messages": delete_messages})
        trace_recorder.reset_thread(self.thread_id)
        self.logger.info("已清空会话历史")


class ChatAgentSession:
    def __init__(self, thread_id: str = None):
        self.thread_id = thread_id or str(uuid.uuid4())
        self.config = {"configurable": {"thread_id": self.thread_id}}
        self.logger = get_logger(self.thread_id)
        self.logger.info("Chat 会话创建成功")
        trace_recorder.reset_thread(self.thread_id)

    def chat(self, user_input: str) -> str:
        """同步对话（无中断，直接返回结果）"""
        self.logger.info(f"用户输入: {user_input}")
        callback = AgentCallbackHandler(self.thread_id)

        result = chat_agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config={**self.config, "callbacks": [callback]},
        )

        final_reply = result["messages"][-1].content
        self.logger.info(f"最终回复: {final_reply[:200]}")
        return final_reply

    def stream_chat(self, user_input: str):
        """流式对话"""
        self.logger.info(f"用户输入(流式): {user_input}")
        callback = AgentCallbackHandler(self.thread_id)

        final_content = ""
        for event in chat_agent.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config={**self.config, "callbacks": [callback]},
                stream_mode="values",
        ):
            last_msg = event["messages"][-1]
            if last_msg.type == "ai" and not last_msg.tool_calls:
                final_content = last_msg.content

        yield final_content
        self.logger.info("流式回复结束")

    def get_history(self):
        state = chat_agent.get_state(self.config)
        return state.values["messages"]

    def clear_history(self):
        from langchain_core.messages import RemoveMessage
        state = chat_agent.get_state(self.config)
        messages = state.values["messages"]
        if not messages:
            return
        delete_messages = [RemoveMessage(id=msg.id) for msg in messages]
        chat_agent.update_state(self.config, {"messages": delete_messages})
        trace_recorder.reset_thread(self.thread_id)
        self.logger.info("已清空会话历史")


class InvestAgentSession:
    def __init__(self, thread_id: str = None):
        self.thread_id = thread_id or str(uuid.uuid4())
        self.config = {"configurable": {"thread_id": self.thread_id}}
        self.logger = get_logger(self.thread_id)
        self.logger.info("Invest 会话创建成功")
        trace_recorder.reset_thread(self.thread_id)

    def chat(self, user_input: str) -> str:
        """同步对话（无中断，直接返回结果）"""
        self.logger.info(f"用户输入: {user_input}")
        callback = AgentCallbackHandler(self.thread_id)

        result = invest_agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config={**self.config, "callbacks": [callback]},
        )

        final_reply = result["messages"][-1].content
        self.logger.info(f"最终回复: {final_reply[:200]}")
        return final_reply

    def stream_chat(self, user_input: str):
        """流式对话"""
        self.logger.info(f"用户输入(流式): {user_input}")
        callback = AgentCallbackHandler(self.thread_id)

        final_content = ""
        for event in invest_agent.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config={**self.config, "callbacks": [callback]},
                stream_mode="values",
        ):
            last_msg = event["messages"][-1]
            if last_msg.type == "ai" and not last_msg.tool_calls:
                final_content = last_msg.content

        yield final_content
        self.logger.info("流式回复结束")

    def get_history(self):
        state = invest_agent.get_state(self.config)
        return state.values["messages"]

    def clear_history(self):
        from langchain_core.messages import RemoveMessage
        state = invest_agent.get_state(self.config)
        messages = state.values["messages"]
        if not messages:
            return
        delete_messages = [RemoveMessage(id=msg.id) for msg in messages]
        invest_agent.update_state(self.config, {"messages": delete_messages})
        trace_recorder.reset_thread(self.thread_id)
        self.logger.info("已清空会话历史")


def main():
    print("=" * 60)
    print("Agent 系统 - 基于 LangGraph")
    print("支持多轮对话、工具调用，输入 quit 退出")
    print("=" * 60)

    # 选择 Agent 类型
    print("\n请选择 Agent 类型：")
    print("  1. Code Agent   - 代码助手（文件读写、人工确认）")
    print("  2. Chat Agent   - 对话助手（简洁回答、通用工具）")
    print("  3. Invest Agent - 投资助手（行情分析、财经新闻）")

    while True:
        choice = input("\n请输入选项 (1/2/3，默认 1): ").strip()
        if choice in ["", "1"]:
            agent_type = "code"
            break
        elif choice == "2":
            agent_type = "chat"
            break
        elif choice == "3":
            agent_type = "invest"
            break
        print("请输入 1、2 或 3")

    if agent_type == "code":
        print("\n🚀 Code Agent 已启动")
        session = CodeAgentSession()
    elif agent_type == "chat":
        print("\n💬 Chat Agent 已启动")
        session = ChatAgentSession()
    else:
        print("\n📈 Invest Agent 已启动")
        session = InvestAgentSession()

    while True:
        try:
            user_input = input("\n>>> ").strip()
            if user_input.lower() in ["quit", "exit", "q"]:
                print("再见！")
                break
            if not user_input:
                continue

            print("\nAgent 思考中...\n")
            reply = session.chat(user_input)
            print("\n" + reply)

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n发生错误: {e}")


if __name__ == "__main__":
    main()
