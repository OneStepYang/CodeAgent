from skills.create_python_module import CreatePythonModuleSkill

# 所有可用 Skill 列表
ALL_SKILLS = [
    CreatePythonModuleSkill,
]

DANGEROUS_SKILLS = {"create_python_module"}


def get_skill_tools(thread_id: str = "unknown") -> list:
    """
    将所有 Skill 转换为 Tool 实例，绑定当前会话 thread_id
    用于注入到 Agent 的工具列表中
    """
    tools = []
    for skill_cls in ALL_SKILLS:
        skill_instance = skill_cls(thread_id=thread_id)
        tools.append(skill_instance.as_tool())
    return tools
