from skills.base_skill import BaseSkill
from tools.file_operator import write_file
from tools.directory_operator import list_directory
from pydantic import BaseModel, Field


class CreatePythonModuleArgs(BaseModel):
    module_name: str = Field(description="要创建的Python模块名称，例如：math_utils")
    description: str = Field(description="模块的功能描述，用于生成说明和注释")
    root_dir: str = Field(default=".", description="模块所在的根目录，默认为当前目录")


class CreatePythonModuleSkill(BaseSkill):
    name = "create_python_module"
    description = """创建一个完整的Python包模块，自动生成目录结构、__init__.py、核心代码文件和README说明。
    当用户需要新建一个功能模块、工具包时使用此技能，比手动逐个创建文件更规范高效。"""

    def execute(self, module_name: str, description: str, root_dir: str = ".") -> str:
        module_path = f"{root_dir}/{module_name}"
        results = []

        # 1. 创建 __init__.py
        init_content = f'"""{description}\n"""\n\n__version__ = "0.1.0"\n'
        init_result = write_file.func(
            file_path=f"{module_path}/__init__.py",
            content=init_content
        )
        results.append(init_result)

        # 2. 创建核心代码文件
        core_content = f'"""{description}核心实现\n"""\n\n\n# TODO: 在此实现核心功能\n'
        core_result = write_file.func(
            file_path=f"{module_path}/core.py",
            content=core_content
        )
        results.append(core_result)

        # 3. 创建 README
        readme_content = f"# {module_name}\n\n## 功能说明\n{description}\n\n## 文件结构\n- `__init__.py` 模块入口\n- `core.py` 核心实现\n"
        readme_result = write_file.func(
            file_path=f"{module_path}/README.md",
            content=readme_content
        )
        results.append(readme_result)

        # 4. 列出最终目录结构
        dir_result = list_directory.func(dir_path=module_path)
        results.append(f"\n最终目录结构：\n{dir_result}")

        return "\n".join(results)
