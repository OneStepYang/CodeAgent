from tools.directory_operator import file_editor_tools
from tools.file_operator import file_tools
from tools.search_replacer import search_replace_tools
from tools.common_tools import chat_tools
from tools.invest_tools import invest_tools

code_tools = file_tools + file_editor_tools + search_replace_tools

DANGEROUS_TOOLS = {"write_file", "append_file", "delete_path", "rename_path", "create_directory", "replace_lines",
                   "insert_lines", "delete_lines", "search_replace"}

__all__ = ["code_tools", "chat_tools", "invest_tools"]
